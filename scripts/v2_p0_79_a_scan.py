# -*- coding: utf-8 -*-
"""
P0.79 Step 1：a 扫描（零训练）—— a 是「任务最优点」还是「容量瓶颈」？

背景：
  P0.77 实测 a=0.5 时 rank(M)=16 而 eff_rank(M)=3.92~4.18（衰减核吃掉约 3/4 名义容量）；
  P0.23 实测训练把 a 推到 0.5 就不动、两个方向都更差。
要回答：把 a 推向 1，eff_rank 会不会跳回 min(T,ds)、精确检索会不会跟着上去？

做法（合成，单秩空间，随机键）：
  M = Σ_t a^(T-1-t) · v_t k_tᵀ,  V̂ = (M Kᵀ) G⁻¹
  测：rank(M) / eff_rank(M) / exact%（余弦>0.99 且 argmax 对）/ κ(G)

只读、零训练、不写 ckpt。
用法： py -3.11 scripts/v2_p0_79_a_scan.py
"""
from __future__ import annotations

import json
import os
import torch

RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")

A_LIST = [0.3, 0.5, 0.7, 0.85, 0.95, 0.99, 1.0]
T_LIST = [16, 32, 64]
DS = 64
SEED = 0


def run(T, ds, a, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    V = torch.randn(T, ds, generator=g); V = V / V.norm(dim=1, keepdim=True)
    K = torch.randn(T, ds, generator=g); K = K / K.norm(dim=1, keepdim=True)
    w = torch.tensor([a ** (T - 1 - t) for t in range(T)])
    M = (V * w[:, None]).T @ K                       # Σ w_t v_t k_tᵀ
    G = K @ K.T
    Vhat = (M @ K.T) @ torch.linalg.pinv(G)          # [ds,T]
    vn = V / V.norm(dim=1, keepdim=True)
    hn = Vhat.T / Vhat.T.norm(dim=1, keepdim=True).clamp_min(1e-12)
    C = hn @ vn.T
    ok = (C.argmax(1) == torch.arange(T)) & (C[torch.arange(T), torch.arange(T)] > 0.99)
    sv = torch.linalg.svdvals(M); p = sv[sv > 0] / sv[sv > 0].sum()
    er = float(torch.exp(-(p * p.log()).sum()))
    return {
        "T": T, "a": a,
        "rank": int(torch.linalg.matrix_rank(M)), "rank_cap": min(T, ds),
        "eff_rank": round(er, 2),
        "kappa_G": float(torch.linalg.cond(G)),
        "exact_n": int(ok.sum()), "exact_pct": round(float(ok.float().mean()) * 100, 1),
        "w_min_over_max": round(float(w.min() / w.max()), 6),
    }


def main() -> int:
    rows = []
    print(f"{'T':>3s} {'a':>5s} {'rank':>5s} {'cap':>4s} {'eff_rank':>9s} {'kappaG':>11s} {'exact%':>7s}")
    for T in T_LIST:
        for a in A_LIST:
            r = run(T, DS, a)
            rows.append(r)
            print(f"{T:3d} {a:5.2f} {r['rank']:5d} {r['rank_cap']:4d} {r['eff_rank']:9.2f} "
                  f"{r['kappa_G']:11.3e} {r['exact_pct']:6.1f}%")

    # 汇总：每个 T 下 eff_rank 首次达到 rank_cap 的 90% 的 a
    thresh = {}
    for T in T_LIST:
        sub = [r for r in rows if r["T"] == T]
        hit = [r["a"] for r in sub if r["eff_rank"] >= 0.9 * r["rank_cap"]]
        thresh[str(T)] = hit[0] if hit else None

    out = {"experiment": "P0.79 Step1 a 扫描（零训练）",
           "script": "scripts/v2_p0_79_a_scan.py",
           "setup": {"ds": DS, "a": A_LIST, "T": T_LIST, "seed": SEED, "keys": "random",
                     "slots": 1, "note": "单秩空间，隔离 a 的影响"},
           "a_where_effrank_ge_90pct_cap": thresh,
           "rows": rows}
    p = os.path.join(RUNS, "v2_p0_79_a_scan.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\neff_rank 达到 90% 名义容量的 a 阈值：{thresh}")
    print(f"[out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
