# -*- coding: utf-8 -*-
"""
P0.77 L1/L2/L3 泄漏点逐处排查（只读）

L1  sod_layer.py L309-312 / L665  hbar = H.mean(dim=1)       整段均值含答案
L2  L580  causal_write 只在 if affine: 分支                   非 affine 完全忽略因果
L3  L632  Mt += decay × S_prev[:, None]                      上一 chunk 末态进入当前 chunk

判法：
  L1/L2  静态定位（行号）+ 动态：非 affine 下替换答案，prompt 段输出应变化
         L2 还要证明「开旗标无效」：causal_write=on/off 在非 affine 下 Δ 相同
  L3     动态（多 chunk，chunk=50，T=120，答案落在 chunk 2 内部）：
         用 persist_state 逐 chunk 喂，比较「答案正确 vs 答案替换」两条序列中，
         **同一 chunk 内、答案位置之前**的 S_t 是否完全相同。不同 → L3 成立。

只读：不改 sod_layer.py、不训练。
用法： py -3.11 scripts/v2_p0_77_leak_audit.py
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "runs")
SOD = os.path.join(HERE, "sod_layer.py")

import sod_layer as SL              # noqa: E402
from sod_v1_config import get_config  # noqa: E402

D, SEED = 384, 0
CHUNK, T_TOTAL = 50, 120
ANS_START, ANS_END = 70, 90        # 落在 chunk 2（[50,100)）内部


def static_audit():
    src = open(SOD, encoding="utf-8").read().splitlines()
    out = {"L1_hbar_lines": [], "L2_causal_write_lines": [], "L3_sprev_lines": []}
    for i, ln in enumerate(src, 1):
        s = ln.strip()
        if "H.mean(dim=1)" in s:
            out["L1_hbar_lines"].append({"line": i, "code": s})
        if "causal_write" in s:
            out["L2_causal_write_lines"].append({"line": i, "code": s[:110]})
        if "S_prev[:, None]" in s or "S_prev" in s and "decay" in s:
            out["L3_sprev_lines"].append({"line": i, "code": s[:110]})
    # L2 关键：`if self.causal_write:` 所在行号 vs `if affine:` 所在行号
    l2_branch = next((i for i, ln in enumerate(src, 1) if "if self.causal_write:" in ln), None)
    affine_open = next((i for i, ln in enumerate(src, 1)
                        if re.search(r"if\s+affine\s*:", ln)), None)
    out["L2_branch_line"] = l2_branch
    out["L2_affine_open_line"] = affine_open
    out["L2_verdict"] = ("NESTED_IN_AFFINE" if (l2_branch and affine_open and l2_branch > affine_open)
                         else "TOP_LEVEL")
    return out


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
    with torch.no_grad():                    # 读出端初始是双重断开的（s_R=0、wo_r 零初始化）
        cell.s_R.fill_(1.0)
        torch.nn.init.normal_(cell.wo_r.weight, std=0.02)
    return cell


def rel_delta(a, b):
    return float((a - b).abs().mean() / (a.abs().mean() + 1e-12))


def run_single_chunk(cell, H, H2, prompt_end):
    with torch.no_grad():
        oA, oB = cell(H.clone()), cell(H2.clone())
    return {"delta_prompt_max": max(rel_delta(oA[:, t], oB[:, t]) for t in range(prompt_end)),
            "delta_answer": rel_delta(oA[:, prompt_end:], oB[:, prompt_end:])}


def run_multi_chunk(cell, H, H2):
    """逐 chunk 喂；返回每个位置的 Δ，并区分「答案之前 / 答案之内 / 答案之后」。"""
    deltas = []
    stA = stB = None
    n = H.shape[1]
    for s0 in range(0, n, CHUNK):
        s1 = min(s0 + CHUNK, n)
        with torch.no_grad():
            cell._persist_in = stA
            oA = cell(H[:, s0:s1].clone())
            stA = cell._persist_out
            cell._persist_in = stB
            oB = cell(H2[:, s0:s1].clone())
            stB = cell._persist_out
        for t in range(s1 - s0):
            deltas.append(rel_delta(oA[:, t], oB[:, t]))
    pre = [d for t, d in enumerate(deltas) if t < ANS_START]
    mid = [d for t, d in enumerate(deltas) if ANS_START <= t < ANS_END]
    post = [d for t, d in enumerate(deltas) if t >= ANS_END]
    return {"delta_before_answer_max": max(pre), "delta_inside_answer_mean": sum(mid) / len(mid),
            "delta_after_answer_max": max(post), "per_pos": [round(d, 8) for d in deltas]}


def main() -> int:
    stat = static_audit()

    g = torch.Generator().manual_seed(SEED)
    H = torch.randn(1, T_TOTAL, D, generator=g).cuda()
    H2 = H.clone()
    H2[0, ANS_START:ANS_END, :] = torch.randn(ANS_END - ANS_START, D, generator=g).cuda()

    Hs = H[:, :48].clone()                       # 单 chunk 用短序列
    Hs2 = Hs.clone()
    Hs2[0, 32:, :] = torch.randn(16, D, generator=g).cuda()

    res = {"static": stat}

    # ---- L1 + L2：非 affine 下的泄漏，以及「causal_write 旗标无效」 ----
    c_off = mk_cell(affine=False, causal=False)
    c_on = mk_cell(affine=False, causal=True)
    r_off = run_single_chunk(c_off, Hs, Hs2, 32)
    r_on = run_single_chunk(c_on, Hs, Hs2, 32)
    res["L1_L2_nonaffine"] = {
        "causal_off": r_off, "causal_on": r_on,
        "flag_changes_nothing": abs(r_off["delta_prompt_max"] - r_on["delta_prompt_max"]) < 1e-12,
        "L1_LEAK": r_off["delta_prompt_max"] > 1e-9,
        "L2_FLAG_INEFFECTIVE": abs(r_off["delta_prompt_max"] - r_on["delta_prompt_max"]) < 1e-12,
    }

    # ---- L3：多 chunk（affine + causal_write，正确答案 vs 错误答案）----
    l3 = {}
    for name, mat in [("vector", False), ("matrix", True)]:
        cell = mk_cell(affine=True, causal=True, matrix=mat)
        r = run_multi_chunk(cell, H, H2)
        r["L3_LEAK"] = r["delta_before_answer_max"] > 1e-9
        l3[name] = r
    res["L3_multichunk"] = l3

    # ---- 汇总 ----
    res["verdict"] = {
        "L1_present": res["L1_L2_nonaffine"]["L1_LEAK"],
        "L2_present": res["L1_L2_nonaffine"]["L2_FLAG_INEFFECTIVE"]
                      and stat["L2_verdict"] == "NESTED_IN_AFFINE",
        "L3_present": any(v["L3_LEAK"] for v in l3.values()),
    }
    res["verdict"]["leak_count"] = sum(int(v) for k, v in res["verdict"].items() if k.startswith("L"))

    p = os.path.join(RUNS, "v2_p0_77_leak_audit.json")
    json.dump(res, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("=== 静态 ===")
    print(f"  L1  H.mean(dim=1) 行号: {[x['line'] for x in stat['L1_hbar_lines']]}")
    print(f"  L2  causal_write 分支 L{stat['L2_branch_line']} 在 affine 开括号 L{stat['L2_affine_open_line']} 之后 → {stat['L2_verdict']}")
    print(f"  L3  S_prev 行号: {[x['line'] for x in stat['L3_sprev_lines']]}")
    print("=== 动态 ===")
    r = res["L1_L2_nonaffine"]
    print(f"  L1/L2 非affine: causal_off Δ={r['causal_off']['delta_prompt_max']:.3e}  "
          f"causal_on Δ={r['causal_on']['delta_prompt_max']:.3e}  "
          f"旗标无效={r['L2_FLAG_INEFFECTIVE']}")
    for name, v in l3.items():
        print(f"  L3 {name:7s}: 答案前 Δmax={v['delta_before_answer_max']:.3e}  "
              f"答案内 Δ={v['delta_inside_answer_mean']:.3e}  "
              f"答案后 Δmax={v['delta_after_answer_max']:.3e}  LEAK={v['L3_LEAK']}")
    print(f"=== 结论：泄漏点 {res['verdict']['leak_count']} 处 → {res['verdict']}")
    print(f"[out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
