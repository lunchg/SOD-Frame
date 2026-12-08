"""P0.25-B 评估：训练时读出与推理对齐（答案逐 token 单独成 chunk）后，单步 exact 是否抬起来。

判据（用户给定）：单步 exact（166）从 0/30 抬到 ≥3/30（10%）→ 通路打通；仍 0/30 → 瓶颈不在读出对齐。

对照组 = P0.25-A（同起点、同可训集、同 4000 步、唯一差别是没有 --answer-tokenwise）。

产物：runs/v2_p0_25b_tokenwise.json
"""
from __future__ import annotations

import json
import os
import statistics
import sys

import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V                        # noqa: E402
import v2_p0_24_eval as E24                      # noqa: E402

ARM = os.path.join(RUNS, "v2_p0_25b_tokenwise_last.pt")
CTRL = os.path.join(RUNS, "v2_p0_25a_norb_last.pt")
TIERS = ((8, "166"), (16, "299"), (28, "499"))
N = 30


def ce_chunked(m, prompt, answer):
    p = V.encode(prompt, V.STOI) + [2]
    a = V.encode(answer, V.STOI) + [2]
    ids = torch.tensor([p + a], device=V.DEV)
    lab = torch.tensor([[-100] * len(p) + a], device=V.DEV)
    parts, st = [], None
    with torch.no_grad():
        for s0 in range(0, ids.shape[1], V.CHUNK):
            lg, st = m(ids[:, s0:s0 + V.CHUNK], None, state_in=st, return_state=True)
            parts.append(lg)
    L = torch.cat(parts, dim=1)
    return float(torch.nn.functional.cross_entropy(
        L[:, :-1].reshape(-1, L.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100))


def ce_aligned(m, prompt, answer):
    """与训练同口径（答案逐 token、T=1、状态逐个传递）的 CE。"""
    p = V.encode(prompt, V.STOI) + [2]
    a = V.encode(answer, V.STOI) + [2]
    with torch.no_grad():
        cur, st, _ = V.prefill(m, torch.tensor([p], device=V.DEV), V.CHUNK, True)
        ce, n = 0.0, 0
        for tok in a:
            lp = torch.log_softmax(cur[0], dim=-1)
            ce += float(-lp[tok])
            n += 1
            lg, st = m(torch.tensor([[tok]], device=V.DEV), None,
                       state_in=st, return_state=True)
            cur = lg[:, -1]
    return ce / max(1, n)


def main():
    if not os.path.exists(ARM):
        raise SystemExit("缺 ckpt: %s" % ARM)
    out = {"experiment": "P0.25-B 训练/推理读出对齐（答案逐 token 成 chunk）",
           "arm": os.path.basename(ARM),
           "judgement": "单步 exact(166) ≥3/30 → 通路打通；0/30 → 瓶颈不在读出对齐",
           "controls": {}}

    rec = {}
    for tag, path in (("p0_25a_control(不对齐)", CTRL), ("p0_25b_aligned(对齐)", ARM)):
        if not os.path.exists(path):
            rec[tag] = {"status": "MISSING"}
            continue
        m, cfg, step, _, _ = V.build(path)
        r16, _ = V.load_anchors()
        per = {}
        for tier, name in TIERS:
            sub = [x for x in r16 if x["tier"] == tier][:N]
            preds = [V.gen_state(m, x["prompt"]) for x in sub]
            hits = [int(p == x["gold"]) for p, x in zip(preds, sub)]
            per[name] = {
                "n": len(sub), "exact": round(sum(hits) / len(hits), 4),
                "hits": sum(hits), "vectors": hits,
                "ce_protocol_C": round(statistics.mean(
                    [ce_chunked(m, x["prompt"], x["gold"]) for x in sub]), 3),
                "ce_aligned": round(statistics.mean(
                    [ce_aligned(m, x["prompt"], x["gold"]) for x in sub]), 3),
                "samples": [{"gold": x["gold"], "pred": p}
                            for x, p in list(zip(sub, preds))[:6]],
            }
        rows = [x for x in r16 if x["tier"] == 8][:N]
        rec[tag] = {"step": step, "step_axis": per,
                    "geometry": E24.write_geometry(m, rows)}
        del m

    a = rec.get("p0_25b_aligned(对齐)", {}).get("step_axis", {}).get("166", {})
    c = rec.get("p0_25a_control(不对齐)", {}).get("step_axis", {}).get("166", {})
    hits_b = a.get("hits", 0)
    verdict = ("READOUT_PATH_OPENED" if hits_b >= 3 else
               ("READOUT_PARTIAL" if hits_b >= 1 else "STILL_BLIND_BOTTLENECK_ELSEWHERE"))
    out["criteria"] = {
        "exact_166_aligned": {"hits": hits_b, "n": 30,
                              "threshold_hits": 3, "pass": bool(hits_b >= 3)},
        "exact_166_control": {"hits": c.get("hits", 0), "n": 30},
        "ce_gap_aligned_vs_control": round(a.get("ce_aligned", 0) - c.get("ce_aligned", 0), 3),
        "ce_C_aligned": a.get("ce_protocol_C"),
        "ce_C_control": c.get("ce_protocol_C"),
    }
    out["verdict"] = verdict
    out["results"] = rec
    out["boundaries"] = ["causal_write=True 未动（LEAK_FIXED 是硬结论）",
                         "只改训练时的 chunk 分组（答案 T=1 逐个传状态），不改推理、不改结构、不改 ckpt 格式",
                         "不碰 test、不放大（4000 步单 seed）"]
    json.dump(out, open(os.path.join(RUNS, "v2_p0_25b_tokenwise.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"verdict": verdict, "criteria": out["criteria"],
                      "geometry_b": rec.get("p0_25b_aligned(对齐)", {}).get("geometry")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
