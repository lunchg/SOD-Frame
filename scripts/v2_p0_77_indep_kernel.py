# -*- coding: utf-8 -*-
"""
P0.77 G0c 独立核 + 主模型数值比对（只读）

A. 独立核（不 import SODModel，只用 torch）：
     rank(M) == min(T, ds)
     cos(V_hat[:,0], v[0]) > 0.99
     M 不等于 v_last ⊗ k_last
B. 主模型比对（关键）：把 sod_layer 里 L618-640 的 Mt 用同一公式重算一遍，
   与模型 _saved["S_out"] 逐元素比，相对差应 < 1e-5。
   → 把「主模型写得对不对」从事后诊断变成一次数值相等检查。

只读：不改 sod_layer.py、不训练。
用法： py -3.11 scripts/v2_p0_77_indep_kernel.py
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

OUT = {}


def kernel(T=16, ds=64, a=0.5, seed=0):
    torch.manual_seed(seed)
    V = torch.randn(T, ds); K = torch.randn(T, ds)
    w = torch.tensor([a ** (T - 1 - t) for t in range(T)])      # 因果权重
    M = (V * w[:, None]).T @ K                                 # = Σ w_t v_t k_tᵀ
    G = K @ K.T
    Vhat = (M @ K.T) @ torch.linalg.pinv(G)                    # [ds, T]：第 j 列 = 第 j 项
    rank = int(torch.linalg.matrix_rank(M))
    cos0 = float(torch.nn.functional.cosine_similarity(Vhat[:, 0], V[0], dim=0))
    sv = torch.linalg.svdvals(M); p = sv / sv.sum()
    return {
        "T": T, "ds": ds, "a": a,
        "rank": rank, "rank_expected": min(T, ds),
        "cos_recover_item0": round(cos0, 6),
        "gap_vs_last_outer": round(float((M - torch.outer(V[-1], K[-1])).norm() / M.norm()), 4),
        "eff_rank": round(float(torch.exp(-(p * p.log()).sum())), 2),
        "PASS_rank": rank == min(T, ds),
        "PASS_cos": cos0 > 0.99,
        "PASS_not_last_only": not torch.allclose(M, torch.outer(V[-1], K[-1])),
    }


def main_model_compare(T=48, d=384, seed=0, tol=1e-5):
    c = copy.deepcopy(get_config("0.25oc"))
    c.vocab_size, c.d_model = 108, d
    c.persist_state = True
    c.affine_state = True
    c.matrix_sea = True
    c.causal_write = True
    c.write_mode = "inst"
    torch.manual_seed(seed)
    cell = SL.SeaCell(c).cuda()
    cell.eval()

    g = torch.Generator().manual_seed(seed)
    H = torch.randn(1, T, d, generator=g).cuda()
    with torch.no_grad():
        cell(H.clone())
        S_model = cell._saved["S_out"]                 # 末位状态 [1, n, ds, ds]
    hseq_model = cell._saved.get("hseq")

    # ---- 按 L583-627 的公式独立重算（不调用模型内部函数，除权重）----
    with torch.no_grad():
        B, Tn, _ = H.shape
        n_slot = int(cell.a_of().numel())
        ds = cell.W_w.out_features
        den = torch.arange(1, Tn + 1, device=H.device, dtype=H.dtype).view(1, Tn, 1)
        hseq = torch.cumsum(H, dim=1) / den                 # [B,T,d] 已见 token 均值
        wm = getattr(cell, "write_mode", "mean")
        if wm == "inst":
            hseq = H
        elif wm == "diff":
            hm = torch.cat([torch.zeros_like(H[:, :1]), H[:, :-1]], dim=1)
            hseq = H - hm
        v = cell.W_w(hseq)
        k = cell.W_k(hseq)
        role = cell.R.to(v.dtype).view(1, 1, n_slot, -1)
        vi = v.unsqueeze(2) * role
        Vout = (vi.unsqueeze(-1) * k.unsqueeze(2).unsqueeze(-2)).reshape(B, Tn, n_slot, ds * ds)
        av = cell.a_of().reshape(-1)
        idx = torch.arange(Tn, device=H.device, dtype=H.dtype)
        dts = (idx[:, None] - idx[None, :]).clamp(min=0)
        caus = (idx[:, None] >= idx[None, :]).to(H.dtype)
        Wd = (av.view(1, 1, n_slot) ** dts.unsqueeze(-1)) * caus.unsqueeze(-1)
        Mt = torch.einsum("stn,btne->bsne", Wd, Vout)       # [B,T,n,ds*ds]
        M_ref = Mt[:, -1].reshape(B, n_slot, ds, ds)

    sm, mr = S_model.reshape(B, n_slot, ds, ds), M_ref
    rel = float((sm - mr).norm() / (mr.norm() + 1e-12))
    return {"T": Tn, "d": d, "ds": ds, "n_slot": n_slot, "write_mode": wm,
            "rel_diff": rel, "tol": tol, "PASS": rel < tol,
            "model_norm": round(float(sm.norm()), 3), "ref_norm": round(float(mr.norm()), 3)}


def main() -> int:
    OUT["A_indep_kernel"] = kernel()
    OUT["B_main_model_compare"] = main_model_compare()
    OUT["experiment"] = "P0.77 G0c 独立核 + 主模型数值比对"
    OUT["script"] = "scripts/v2_p0_77_indep_kernel.py"

    k = OUT["A_indep_kernel"]
    print("=== A 独立核 ===")
    print(f"  rank(M) = {k['rank']} (要求 {k['rank_expected']}) {'PASS' if k['PASS_rank'] else 'FAIL'}")
    print(f"  cos(Vhat[:,0], v0) = {k['cos_recover_item0']} (>0.99) {'PASS' if k['PASS_cos'] else 'FAIL'}")
    print(f"  gap vs v_last⊗k_last = {k['gap_vs_last_outer']} {'PASS' if k['PASS_not_last_only'] else 'FAIL'}")
    print(f"  eff_rank = {k['eff_rank']}  (a=0.5 下名义 16 维被压到这么多)")
    b = OUT["B_main_model_compare"]
    print("=== B 主模型比对（L618-640 的 Mt vs 独立重算）===")
    print(f"  rel_diff = {b['rel_diff']:.3e}  (要求 < {b['tol']:g})  {'PASS' if b['PASS'] else 'FAIL'}")
    print(f"  模型范数 {b['model_norm']}  参考范数 {b['ref_norm']}  write_mode={b['write_mode']}")

    p = os.path.join(RUNS, "v2_p0_77_indep_kernel.json")
    json.dump(OUT, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
