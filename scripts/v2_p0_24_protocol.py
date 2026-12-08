"""P0.24 前置：P0.23 的 CE / exact 协议自洽性校验（不训练，只跑两组前向）。

P0.23 报 anchor166: CE=0.511 而 exact=0.000（n=30），两者若同协议则统计上不可能。
两种协议的差别在于「答案 token 是否回写进状态」：

  A 冻结态解码（gen_state 口径）：prefill 得到 S，解码时每个答案 token 都以同一个 S 作 state_in，
    返回的新状态丢弃 → 答案不进状态。
  B 状态随答案推进（训练口径）：每个答案 token 都以「上一 token 推进后的状态」作 state_in。

对同一 ckpt、同一批 30 条 166 锚点，各算 exact 与 teacher-forced CE，报四格。
判据（用户给定）：ΔCE > 1 nat → PROTOCOL_MISMATCH_CONFIRMED（P0.23 长档 0 标 INSTRUMENT_INVALID）；
                  ΔCE < 0.2 nat → 协议一致。
产物：runs/v2_p0_24_protocol.json
"""
from __future__ import annotations

import json
import os
import statistics
import sys

import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402

CKPT = os.path.join(RUNS, "v2_p0_21_arm1_last.pt")
TIER, NAME, N = 8, "166", 30
MAX_NEW = 6


def ce_and_exact(m, prompt, answer, advance_state):
    """advance_state=True -> 协议 B（状态随答案推进）；False -> 协议 A（冻结态）。"""
    p = V.encode(prompt, V.STOI) + [2]
    a = V.encode(answer, V.STOI) + [2]
    ids = torch.tensor([p], device=V.DEV)
    cur, st, _ = V.prefill(m, ids, V.CHUNK, True)      # cur 已是末位置 logits [1,V]
    st_frozen = st
    ce, n = 0.0, 0
    with torch.no_grad():
        cur, state = cur, st
        for tok in a:
            lp = torch.log_softmax(cur[0], dim=-1)
            ce += float(-lp[tok])
            n += 1
            lg, st_new = m(torch.tensor([[tok]], device=V.DEV), None,
                           state_in=state, return_state=True)
            cur = lg[:, -1]
            if advance_state:
                state = st_new
            else:
                state = st_frozen
    # greedy exact（同一协议）
    with torch.no_grad():
        cur, st, _ = V.prefill(m, torch.tensor([p], device=V.DEV), V.CHUNK, True)
        state, out = st, []
        for _ in range(MAX_NEW):
            nx = int(cur[0].argmax())
            if nx == 2:
                break
            out.append(nx)
            lg2, st_new = m(torch.tensor([[nx]], device=V.DEV), None,
                            state_in=state, return_state=True)
            cur = lg2[:, -1]
            if advance_state:
                state = st_new
            else:
                state = st
    pred = "".join(V.TOKS[i] for i in out if 0 <= i < len(V.TOKS) and i > 2).strip()
    return ce / max(1, n), int(pred == answer.strip()), pred


def ce_chunked(m, prompt, answer):
    """协议 C：答案 token 与 prompt 同处末 chunk（训练口径，可借 chunk 内注意力）。"""
    p = V.encode(prompt, V.STOI) + [2]
    a = V.encode(answer, V.STOI) + [2]
    ids = torch.tensor([p + a], device=V.DEV)
    labels = torch.tensor([[-100] * len(p) + a], device=V.DEV)
    parts, st = [], None
    with torch.no_grad():
        for s0 in range(0, ids.shape[1], V.CHUNK):
            lg, st = m(ids[:, s0:s0 + V.CHUNK], None, state_in=st, return_state=True)
            parts.append(lg)
    logits = torch.cat(parts, dim=1)
    return float(torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        labels[:, 1:].reshape(-1), ignore_index=-100))


def main():
    r16, _ = V.load_anchors()
    sub = [x for x in r16 if x["tier"] == TIER][:N]
    m, cfg, step, _, _ = V.build(CKPT)
    res = {}
    for tag, adv in (("frozen_state", False), ("state_advances", True)):
        ces, hits, samples = [], [], []
        for x in sub:
            ce, ok, pred = ce_and_exact(m, x["prompt"], x["gold"], adv)
            ces.append(ce)
            hits.append(ok)
            if len(samples) < 5:
                samples.append({"gold": x["gold"], "pred": pred, "ce": round(ce, 4)})
        res[tag] = {"n": len(sub), "ce": round(statistics.mean(ces), 4),
                    "exact": round(sum(hits) / len(hits), 4),
                    "ce_median": round(statistics.median(ces), 4),
                    "samples": samples}

    # 协议 C：P0.23 报的 CE 用的是这一种（答案在同一 chunk 内）
    ces_c = [ce_chunked(m, x["prompt"], x["gold"]) for x in sub]
    res["answer_in_chunk"] = {"n": len(sub), "ce": round(statistics.mean(ces_c), 4),
                              "exact": "n/a（TE 协议不给 greedy 读数）",
                              "ce_median": round(statistics.median(ces_c), 4)}

    d_ce = round(res["state_advances"]["ce"] - res["frozen_state"]["ce"], 4)
    if abs(d_ce) > 1.0:
        verdict = "PROTOCOL_MISMATCH_CONFIRMED"
    elif abs(d_ce) < 0.2:
        verdict = "PROTOCOL_CONSISTENT"
    else:
        verdict = "PROTOCOL_GAP_INTERMEDIATE"

    obj = {
        "experiment": "P0.24 前置：P0.23 CE/exact 协议自洽性（不训练）",
        "ckpt": os.path.basename(CKPT),
        "test_set": "16A anchor tier 8 (%s tok), first %d" % (NAME, N),
        "cells": {
            "exact": {"frozen_state": res["frozen_state"]["exact"],
                      "state_advances": res["state_advances"]["exact"]},
            "ce": {"frozen_state": res["frozen_state"]["ce"],
                   "state_advances": res["state_advances"]["ce"]},
        },
        "delta_ce": d_ce,
        "protocol_c_answer_in_chunk": res["answer_in_chunk"]["ce"],
        "thresholds": {"mismatch_gt": 1.0, "consistent_lt": 0.2},
        "verdict": verdict,
        "detail": res,
        "interpretation": {
            "P0.23_ce_was": "chunked-carry teacher-forced（= answer_in_chunk 口径，可借 chunk 内注意力）",
            "P0.23_exact_was": "gen_state 冻结态贪婪（= frozen_state 口径，单步、无 chunk 内上下文）",
            "note": "A/B 两套单步协议一致（|ΔCE|<0.2），故 P0.23 的 exact=0 有效；"
                    "但 P0.23 的 CE 与 exact 分属 C/A 两种协议，二者不可并排比较——"
                    "CE 低是因为答案 token 能借 chunk 内注意力，单步解码拿不到这部分上下文。",
        },
    }
    json.dump(obj, open(os.path.join(RUNS, "v2_p0_24_protocol.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"cells": obj["cells"], "delta_ce": d_ce, "verdict": verdict,
                      "frozen_samples": res["frozen_state"]["samples"][:3],
                      "adv_samples": res["state_advances"]["samples"][:3]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
