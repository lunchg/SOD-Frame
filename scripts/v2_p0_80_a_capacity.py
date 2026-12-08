# -*- coding: utf-8 -*-
"""
P0.80-A 容量侧补档：a 增大能否把 T* = min(T,ds) 这个断崖右移？（零训练）

补测 a ∈ {0.5, 0.95, 0.99} 在 T ∈ {128, 256}（超 ds=64）。
判据：
  T=128/256 时 a=0.99 仍 100%  → a 能突破秩界（重大，与 P0.75 冲突）
  T=128/256 时 a=0.99 仍崩      → a 只是「用满 ds」，不突破 min(T,ds)（符合 P0.75）

用法： py -3.11 scripts/v2_p0_80_a_capacity.py
"""
from __future__ import annotations
import json, os, torch

RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")
DS, SEED = 64, 0
T_LIST = [16, 32, 64, 96, 128, 256]
A_LIST = [0.5, 0.95, 0.99]


def run(T, ds, a, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    V = torch.randn(T, ds, generator=g); V = V / V.norm(dim=1, keepdim=True)
    K = torch.randn(T, ds, generator=g); K = K / K.norm(dim=1, keepdim=True)
    w = torch.tensor([a ** (T - 1 - t) for t in range(T)])
    M = (V * w[:, None]).T @ K
    G = K @ K.T
    Vhat = (M @ K.T) @ torch.linalg.pinv(G)
    vn = V / V.norm(dim=1, keepdim=True)
    hn = Vhat.T / Vhat.T.norm(dim=1, keepdim=True).clamp_min(1e-12)
    C = hn @ vn.T
    ok = (C.argmax(1) == torch.arange(T)) & (C[torch.arange(T), torch.arange(T)] > 0.99)
    sv = torch.linalg.svdvals(M); p = sv[sv > 0] / sv[sv > 0].sum()
    return {"T": T, "a": a, "rank_cap": min(T, ds),
            "rank": int(torch.linalg.matrix_rank(M)),
            "eff_rank": round(float(torch.exp(-(p * p.log()).sum())), 2),
            "kappa_G": float(torch.linalg.cond(G)),
            "exact_pct": round(float(ok.float().mean()) * 100, 1),
            "top1_pct": round(float((C.argmax(1) == torch.arange(T)).float().mean()) * 100, 1)}


def main():
    rows = []
    print(f"{'T':>4s} {'a':>5s} {'cap':>4s} {'rank':>5s} {'eff_rank':>9s} {'exact%':>7s} {'top1%':>7s}")
    for T in T_LIST:
        for a in A_LIST:
            r = run(T, DS, a); rows.append(r)
            print(f"{T:4d} {a:5.2f} {r['rank_cap']:4d} {r['rank']:5d} {r['eff_rank']:9.2f} "
                  f"{r['exact_pct']:6.1f}% {r['top1_pct']:6.1f}%")
    verdict = {}
    for T in (128, 256):
        sub = {r["a"]: r for r in rows if r["T"] == T}
        verdict[str(T)] = {"a=0.99_exact": sub[0.99]["exact_pct"],
                           "breaks_rank_bound": sub[0.99]["exact_pct"] > 50}
    out = {"experiment": "P0.80-A a 能否突破 min(T,ds)", "script": "scripts/v2_p0_80_a_capacity.py",
           "setup": {"ds": DS, "T": T_LIST, "a": A_LIST, "seed": SEED, "keys": "random", "slots": 1},
           "verdict": verdict, "rows": rows}
    p = os.path.join(RUNS, "v2_p0_80_a_capacity.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n超 ds 判读：{verdict}")
    print(f"[out] {p}")


if __name__ == "__main__":
    main()
