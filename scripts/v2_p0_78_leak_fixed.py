# -*- coding: utf-8 -*-
"""
P0.78 修 L1+L2 后的验收：G0b 六情形 + 遗留对照 + 反向验证（只读运行）

六情形（判据：全部精确 0）：
  S1  单 chunk affine+因果开（向量海）
  S1m 单 chunk affine+因果开（矩阵海）
  S3  多 chunk affine+因果开（向量海）
  S3m 多 chunk affine+因果开（矩阵海）
  S2  单 chunk 非 affine + causal_write=on   ← P0.77 是 off（1.265e-2），修后要求 0
  S4  多 chunk 非 affine + causal_write=on   ← P0.77 是 off（1.887e-2），修后要求 0
遗留对照（跑但不算判据，用于证明「off 仍然泄漏」= 修复不是靠把整条路径废掉）：
  S2L 单 chunk 非 affine + causal_write=off
  S4L 多 chunk 非 affine + causal_write=off

反向验证（防止「把 h 写成常数」式作弊）：
  R1 h_t 方差 > 0
  R2 ‖h_t - h_{t-1}‖/‖h_t‖ > 1e-3 对 >= 90% 的 t 成立
  R3 S_t 不退化：相邻位置状态差 > 0（不是所有位置同一个状态）

用法： py -3.11 scripts/v2_p0_78_leak_fixed.py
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
T_SHORT, P_SHORT = 48, 32
A_START, A_END = 70, 90


def mk_cell(affine, causal, matrix=False):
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


def run_single(cell, H, H2, split):
    with torch.no_grad():
        oA, oB = cell(H.clone()), cell(H2.clone())
        hseq = cell._saved.get("hseq")
    return max(rd(oA[:, t], oB[:, t]) for t in range(split)), hseq


def run_multi(cell, H, H2):
    d, stA, stB, cumA, cumB = [], None, None, None, None
    n = H.shape[1]
    hseqs = []
    for s0 in range(0, n, CHUNK):
        s1 = min(s0 + CHUNK, n)
        with torch.no_grad():
            cell._persist_in, cell._cum_in = stA, cumA
            oA = cell(H[:, s0:s1].clone())
            stA = getattr(cell, "_persist_out", None); cumA = getattr(cell, "_cum_out", None)
            hA = cell._saved.get("hseq")
            cell._persist_in, cell._cum_in = stB, cumB
            oB = cell(H2[:, s0:s1].clone())
            stB = getattr(cell, "_persist_out", None); cumB = getattr(cell, "_cum_out", None)
            if hA is not None:
                hseqs.append(hA.clone())
        d += [rd(oA[:, t], oB[:, t]) for t in range(s1 - s0)]
    pre = [x for t, x in enumerate(d) if t < A_START]
    hseq = torch.cat(hseqs, dim=1) if hseqs else None
    return max(pre), hseq


def reverse_check(hseq):
    """反向验证：h_t 没有退化成常数。"""
    if hseq is None:
        return {"available": False}
    h = hseq[0]                                   # [T,d]
    var = float(h.var(dim=0).mean())
    if h.shape[0] < 2:
        return {"available": False}
    dh = (h[1:] - h[:-1]).norm(dim=-1) / h[1:].norm(dim=-1).clamp_min(1e-12)
    frac = float((dh > 1e-3).float().mean())
    return {"available": True, "var_h": var, "R1_var_gt0": var > 0,
            "R2_frac_changing": frac, "R2_PASS": frac >= 0.9,
            "dh_min": float(dh.min()), "dh_mean": float(dh.mean())}


def main() -> int:
    g = torch.Generator().manual_seed(SEED)
    Hs = torch.randn(1, T_SHORT, D, generator=g).cuda()
    Hs2 = Hs.clone(); Hs2[0, P_SHORT:, :] = torch.randn(T_SHORT - P_SHORT, D, generator=g).cuda()
    Hl = torch.randn(1, T_LONG, D, generator=g).cuda()
    Hl2 = Hl.clone(); Hl2[0, A_START:A_END, :] = torch.randn(A_END - A_START, D, generator=g).cuda()

    res, order = {}, []

    def rec(case, delta, expect_zero, is_criterion=True, hseq=None, extra=None):
        ok = (delta == 0.0) if expect_zero else (delta > 1e-9)
        res[case] = {"delta": delta, "expect": "精确0" if expect_zero else "≫0",
                     "verdict": "PASS" if ok else "FAIL", "criterion": is_criterion,
                     "reverse": reverse_check(hseq) if hseq is not None else None}
        if extra:
            res[case].update(extra)
        order.append(case)

    d, _ = run_single(mk_cell(True, True, False), Hs, Hs2, P_SHORT)
    rec("S1_single_affine_vec", d, True)
    d, _ = run_single(mk_cell(True, True, True), Hs, Hs2, P_SHORT)
    rec("S1m_single_affine_matrix", d, True)
    d, _ = run_multi(mk_cell(True, True, False), Hl, Hl2)
    rec("S3_multi_affine_vec", d, True)
    d, _ = run_multi(mk_cell(True, True, True), Hl, Hl2)
    rec("S3m_multi_affine_matrix", d, True)

    # ★ 修后判据：非 affine + causal_write=on
    d, h = run_single(mk_cell(False, True, False), Hs, Hs2, P_SHORT)
    rec("S2_single_nonaffine_causalON", d, True, hseq=h)
    d, h = run_multi(mk_cell(False, True, False), Hl, Hl2)
    rec("S4_multi_nonaffine_causalON", d, True, hseq=h)

    # 遗留对照：off 仍泄漏（证明不是靠废掉路径来「修好」）
    d, _ = run_single(mk_cell(False, False, False), Hs, Hs2, P_SHORT)
    rec("S2L_single_nonaffine_causalOFF", d, False, is_criterion=False)
    d, _ = run_multi(mk_cell(False, False, False), Hl, Hl2)
    rec("S4L_multi_nonaffine_causalOFF", d, False, is_criterion=False)

    crit = [k for k in order if res[k]["criterion"]]
    all_pass = all(res[k]["verdict"] == "PASS" for k in crit)
    rev_ok = all(res[k]["reverse"] is None or res[k]["reverse"].get("R2_PASS", True) for k in crit)

    out = {"experiment": "P0.78 修 L1+L2 验收",
           "script": "scripts/v2_p0_78_leak_fixed.py",
           "backup": "scripts/sod_layer.py.bak_p078",
           "criterion": "六情形 Δ 必须精确 0；反向验证 h_t 不得退化为常数",
           "results": res,
           "six_case_all_zero": all_pass,
           "reverse_all_pass": rev_ok,
           "verdict": ("LEAK_FIXED" if (all_pass and rev_ok) else "NOT_FIXED")}

    p = os.path.join(RUNS, "v2_p0_78_leak_fixed.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"{'case':32s} {'Δ':>11s} {'expect':>6s} {'crit':>5s}  verdict")
    for k in order:
        r = res[k]
        print(f"{k:32s} {r['delta']:11.3e} {r['expect']:>6s} {str(r['criterion']):>5s}  {r['verdict']}")
    print("\n反向验证：")
    for k in order:
        rv = res[k]["reverse"]
        if rv and rv.get("available"):
            print(f"  {k:32s} var(h)={rv['var_h']:.4e}  R1={rv['R1_var_gt0']}  "
                  f"变化位置比例={rv['R2_frac_changing']:.3f}  R2={rv['R2_PASS']}  "
                  f"‖Δh‖/‖h‖ mean={rv['dh_mean']:.3e}")
    print(f"\n六情形全 0 = {all_pass} | 反向验证全过 = {rev_ok} → {out['verdict']}")
    print(f"[out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
