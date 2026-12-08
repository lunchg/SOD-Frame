# -*- coding: utf-8 -*-
"""
P0.77 G0b 泄漏门（加强版）：G0b-1 双分支 × G0b-3 单/多 chunk

情形 × 分支：
  S1 单 chunk  affine+causal_write=on   → 必须 Δ = 精确 0
  S2 单 chunk  非 affine                → 必须 Δ ≫ 0（记录泄漏量基线）
  S3 多 chunk  affine+causal_write=on   → 必须 Δ = 精确 0（G0b-3，测 L3）
  S4 多 chunk  非 affine                → Δ ≫ 0
  另加矩阵海版本（S1m / S3m）

G0b-2：替换答案段用「等长、内容无关」随机向量（不截断）。
读出端：初始 s_R=0 且 wo_r 零初始化 → 必须先把读出接上，否则门测到的是 no-op（假 CAUSAL_OK）。

只读：不改 sod_layer.py、不训练。
用法： py -3.11 scripts/v2_p0_77_leak_gate.py
"""
from __future__ import annotations

import copy
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RUNS = os.path.join(os.path.dirname(HERE), "runs")

import sod_layer as SL              # noqa: E402
from sod_v1_config import get_config  # noqa: E402

D, SEED = 384, 0
CHUNK, T_LONG = 50, 120
T_SHORT, P_SHORT = 48, 32          # 单 chunk 情形：prompt 32 + 答案 16
A_START, A_END = 70, 90            # 多 chunk 情形：答案落在 chunk 2（[50,100)）内部


def mk_cell(affine: bool, causal: bool, matrix: bool = False):
    c = copy.deepcopy(get_config("0.25oc"))
    c.vocab_size, c.d_model = 108, D
    c.persist_state = affine
    c.affine_state = affine
    c.matrix_sea = matrix
    c.causal_write = causal
    if matrix:
        c.write_mode = "inst"
    torch.manual_seed(SEED)
    cell = SL.SeaCell(c).cuda()
    cell.eval()
    with torch.no_grad():
        cell.s_R.fill_(1.0)
        torch.nn.init.normal_(cell.wo_r.weight, std=0.02)
    return cell


def rd(a, b):
    return float((a - b).abs().mean() / (a.abs().mean() + 1e-12))


def single(cell, H, H2, split):
    with torch.no_grad():
        oA, oB = cell(H.clone()), cell(H2.clone())
    return {"delta_prompt_max": max(rd(oA[:, t], oB[:, t]) for t in range(split)),
            "delta_answer": rd(oA[:, split:], oB[:, split:])}


def multi(cell, H, H2):
    d, stA, stB = [], None, None
    n = H.shape[1]
    for s0 in range(0, n, CHUNK):
        s1 = min(s0 + CHUNK, n)
        with torch.no_grad():
            cell._persist_in = stA
            oA = cell(H[:, s0:s1].clone()); stA = getattr(cell, "_persist_out", None)
            cell._persist_in = stB
            oB = cell(H2[:, s0:s1].clone()); stB = getattr(cell, "_persist_out", None)
        d += [rd(oA[:, t], oB[:, t]) for t in range(s1 - s0)]
    pre = [x for t, x in enumerate(d) if t < A_START]
    return {"delta_before_answer_max": max(pre),
            "delta_inside_answer": sum(x for t, x in enumerate(d) if A_START <= t < A_END)
                                   / (A_END - A_START),
            "delta_after_answer_max": max(x for t, x in enumerate(d) if t >= A_END)}


def main() -> int:
    g = torch.Generator().manual_seed(SEED)
    Hs = torch.randn(1, T_SHORT, D, generator=g).cuda()
    Hs2 = Hs.clone(); Hs2[0, P_SHORT:, :] = torch.randn(T_SHORT - P_SHORT, D, generator=g).cuda()
    Hl = torch.randn(1, T_LONG, D, generator=g).cuda()
    Hl2 = Hl.clone(); Hl2[0, A_START:A_END, :] = torch.randn(A_END - A_START, D, generator=g).cuda()

    res, rows = {}, []

    def add(tag, kind, metric, expect_zero, extra=None):
        ok = (metric == 0.0) if expect_zero else (metric > 1e-9)
        r = {"case": tag, "kind": kind, "metric": metric,
             "expect": "精确0" if expect_zero else "≫0",
             "verdict": "PASS" if ok else "FAIL"}
        if extra:
            r.update(extra)
        res[tag] = r
        rows.append(r)

    c = mk_cell(True, True, False)
    add("S1_single_affine_vec", "single", single(c, Hs, Hs2, P_SHORT)["delta_prompt_max"], True)
    c = mk_cell(False, False, False)
    add("S2_single_nonaffine", "single", single(c, Hs, Hs2, P_SHORT)["delta_prompt_max"], False)
    c = mk_cell(True, True, True)
    add("S1m_single_affine_matrix", "single", single(c, Hs, Hs2, P_SHORT)["delta_prompt_max"], True)

    c = mk_cell(True, True, False)
    m = multi(c, Hl, Hl2)
    add("S3_multi_affine_vec", "multi", m["delta_before_answer_max"], True,
        {"inside_answer": m["delta_inside_answer"], "after_answer": m["delta_after_answer_max"]})
    c = mk_cell(False, False, False)
    m = multi(c, Hl, Hl2)
    add("S4_multi_nonaffine", "multi", m["delta_before_answer_max"], False,
        {"inside_answer": m["delta_inside_answer"], "after_answer": m["delta_after_answer_max"]})
    c = mk_cell(True, True, True)
    m = multi(c, Hl, Hl2)
    add("S3m_multi_affine_matrix", "multi", m["delta_before_answer_max"], True,
        {"inside_answer": m["delta_inside_answer"], "after_answer": m["delta_after_answer_max"]})

    out = {"experiment": "P0.77 G0b 泄漏门（加强版）",
           "script": "scripts/v2_p0_77_leak_gate.py",
           "setup": {"d_model": D, "seed": SEED, "chunk": CHUNK,
                     "single": {"T": T_SHORT, "prompt": P_SHORT},
                     "multi": {"T": T_LONG, "answer": [A_START, A_END]},
                     "replacement": "等长随机向量（G0b-2）",
                     "readout": "s_R=1, wo_r~N(0,0.02)（初始为 no-op，必须先接上）"},
           "criterion": {"affine": "Δ 必须精确 0", "nonaffine": "Δ ≫ 0 即泄漏"},
           "results": res,
           "all_affine_pass": all(r["verdict"] == "PASS" for r in rows if "affine" in r["case"]),
           "all_nonaffine_leak": all(r["verdict"] == "PASS" for r in rows if "nonaffine" in r["case"])}

    p = os.path.join(RUNS, "v2_p0_77_leak_gate.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"{'case':28s} {'kind':7s} {'Δ':>12s} {'expect':>6s}  verdict")
    for r in rows:
        print(f"{r['case']:28s} {r['kind']:7s} {r['metric']:12.3e} {r['expect']:>6s}  {r['verdict']}")
    print(f"\naffine 全过 = {out['all_affine_pass']} | 非affine 全泄漏 = {out['all_nonaffine_leak']}")
    print(f"[out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
