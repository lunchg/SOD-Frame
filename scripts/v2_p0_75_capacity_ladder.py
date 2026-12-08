# -*- coding: utf-8 -*-
"""
P0.75  容量阶梯探针：N = eff_rank(M) 的实测阶梯（零训练）

目的（回答「N 在实际里该怎么增长」）：
  把 N 的三个候选口径同表量出来，看它们各自在什么条件下相等、在什么条件下分叉：
    ① 名义上限  min(T, d_state)
    ② 结构量    eff_rank(M) = exp(熵(σ_i/Σσ))
    ③ 可用量    实测「精确检索成功的项数」（余弦 > 0.99 且 argmax 对）

写入与读出完全照仓库口径（P0.27 闭式 Gram 解，非迭代）：
    M      = Σ_t v_t k_tᵀ          = Vᵀ K            [ds, ds]
    G      = K Kᵀ                                     [T, T]
    V̂ᵀ     = (M Kᵀ) G⁻¹            （一次线性求解解出全部 T 项 → 便宜 330×）
  两组键对照：
    random     = 归一化高斯键（≈ 真实 h 的 W_k 键，P0.39 量到 κ(G)=3.2e6）
    hadamard   = ±1 正交码（P0.39 量到 κ(G)=1.000）
  内容相关性 ρ：v_t = normalize(ρ·c + sqrt(1-ρ²)·u_t)，c 为全体共享方向。

度量：
    eff_rank  —— 归一化奇异值的指数熵
    kappa_G   —— G 的条件数（干涉度）
    exact_n   —— 余弦>0.99 且 argmax 正确的项数（这就是「可用 N」）
    top1_pos  —— 位置命中率（区分「精确区」与「模糊索引区」）

零训练、不改任何已有文件；只写 runs/v2_p0_75_capacity_ladder.json。
用法： py -3.11 scripts/v2_p0_75_capacity_ladder.py
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch

RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")


def eff_rank(M: torch.Tensor) -> float:
    """exp(熵(归一化奇异值))：只看形状，不看尺度。"""
    s = torch.linalg.svdvals(M.float())
    s = s[s > 0]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    return float(torch.exp(-(p * p.log()).sum()))


def make_items(T: int, ds: int, rho: float, g: torch.Generator) -> torch.Tensor:
    """T 个 ds 维单位向量，两两相关度受 ρ 控制（ρ 越高越像）。"""
    c = torch.randn(ds, generator=g)
    c = c / c.norm()
    u = torch.randn(T, ds, generator=g)
    u = u / u.norm(dim=1, keepdim=True)
    v = rho * c.unsqueeze(0) + math.sqrt(max(0.0, 1 - rho ** 2)) * u
    return v / v.norm(dim=1, keepdim=True)


def make_keys(T: int, ds: int, kind: str, g: torch.Generator) -> torch.Tensor:
    if kind == "hadamard":
        # 用 Walsh 序列生成 ±1 正交行（T 必须 <= ds 才正交；T>ds 时循环复用会退化，正是要测的）
        H = torch.tensor([[1.0]])
        while H.shape[0] < ds:
            H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
        K = H[:ds]
        if T <= ds:
            return K[:T].clone()
        return K[torch.arange(T) % ds].clone()          # 超出秩时取模（别名，可被量到）
    K = torch.randn(T, ds, generator=g)
    return K / K.norm(dim=1, keepdim=True)


def run_cell(T: int, ds: int, rho: float, key: str, slots: int, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    V = make_items(T, ds, rho, g)                       # [T, ds]
    K = make_keys(T, ds, key, g)                        # [T, ds]

    # ---- 写入：按槽挂 Rademacher 角色表（与 sod_layer 的 role_binding 同构）----
    roles = torch.randint(0, 2, (slots, ds), generator=g).float() * 2 - 1
    Ms, recovered = [], []
    for i in range(slots):
        Vi = V * roles[i].unsqueeze(0)                  # [T,ds] 槽 i 的内容
        M = Vi.T @ K                                    # [ds,ds]
        Ms.append(M)
        # ---- 闭式 Gram 读出（P0.27）----
        G = K @ K.T                                     # [T,T]
        # T>ds 时 G 必然奇异（秩 ≤ ds）；用 pinv 而不是 solve，否则直接崩。
        Ginv = torch.linalg.pinv(G)
        Vh = (M @ K.T) @ Ginv                           # [ds,T]
        recovered.append(Vh.T)                          # [T,ds] 槽 i 的还原值

    # 槽合并：每项取「所有槽里最好的那个还原」(内容 = R_i ⊙ v_t，故先乘回角色)
    Vh_best = torch.stack([recovered[i] * roles[i].unsqueeze(0) for i in range(slots)], 0).max(0).values
    # 归一化后与真值比余弦
    vn = V / V.norm(dim=1, keepdim=True)
    hn = Vh_best / Vh_best.norm(dim=1, keepdim=True).clamp_min(1e-12)
    C = hn @ vn.T                                        # [T,T] 还原项 x 真值项
    argm = C.argmax(dim=1)
    cos_self = C[torch.arange(T), torch.arange(T)]
    ok = (argm == torch.arange(T)) & (cos_self > 0.99)

    # 位置命中（模糊区指标）：top-1 的还原项与真值的最大余弦 > 0.5 即算「大致找到」
    top1_pos = float((argm == torch.arange(T)).float().mean())

    # 干涉度与结构秩（对全部槽拼起来量）
    G = K @ K.T
    kappa = float(torch.linalg.cond(G))
    er = sum(eff_rank(M) for M in Ms)
    er_stack = eff_rank(torch.cat([M.reshape(-1) for M in Ms]).unsqueeze(0)) if slots > 1 else eff_rank(Ms[0])

    return {
        "T": T, "ds": ds, "rho": rho, "key": key, "slots": slots,
        "nominal_min_T_d": min(T, ds),
        "eff_rank_sum_slots": round(er, 2),
        "eff_rank_stacked": round(er_stack, 2),
        "kappa_G": round(kappa, 1),
        "exact_n": int(ok.sum()),
        "exact_rate": round(float(ok.float().mean()), 4),
        "top1_pos": round(top1_pos, 4),
        "cos_self_mean": round(float(cos_self.mean()), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="64,128,256")
    ap.add_argument("--T", default="16,32,64,96,128,256,512")
    ap.add_argument("--rho", default="0.0,0.6,0.9")
    ap.add_argument("--keys", default="random,hadamard")
    ap.add_argument("--slots", default="1")
    ap.add_argument("--out", default="v2_p0_75_capacity_ladder.json")
    args = ap.parse_args()

    ds_l = [int(x) for x in args.ds.split(",")]
    T_l = [int(x) for x in args.T.split(",")]
    rho_l = [float(x) for x in args.rho.split(",")]
    key_l = [x.strip() for x in args.keys.split(",")]
    slot_l = [int(x) for x in args.slots.split(",")]

    rows = []
    print(f"{'key':9s} {'rho':>4s} {'ds':>4s} {'slots':>5s} | "
          f"{'T':>4s} {'min(T,d)':>8s} {'eff_rank':>9s} {'kappaG':>10s} {'exact_n':>7s} {'exact%':>7s} {'top1':>6s}")
    for key in key_l:
        for rho in rho_l:
            for ds in ds_l:
                for slots in slot_l:
                    # 只跑 T 轴：ds 固定，扫 T
                    for T in T_l:
                        r = run_cell(T, ds, rho, key, slots)
                        rows.append(r)
                        print(f"{key:9s} {rho:4.1f} {ds:4d} {slots:5d} | "
                              f"{T:4d} {r['nominal_min_T_d']:8d} {r['eff_rank_sum_slots']:9.2f} "
                              f"{r['kappa_G']:10.1f} {r['exact_n']:7d} "
                              f"{r['exact_rate']*100:6.1f}% {r['top1_pos']*100:5.1f}%")

    out = {"experiment": "P0.75 容量阶梯（N = eff_rank(M) 的实测）",
           "script": "scripts/v2_p0_75_capacity_ladder.py",
           "definitions": {
               "N": "eff_rank(M) = exp(熵(归一化奇异值))；不是参数量/字节数/槽数",
               "hard_bound": "rank(M) <= min(T, d_state)",
               "exact_n": "余弦>0.99 且 argmax 正确的项数 = 可用 N",
               "top1_pos": "位置命中率，用于区分精确区与模糊索引区",
           },
           "config": {"ds": ds_l, "T": T_l, "rho": rho_l, "keys": key_l, "slots": slot_l},
           "rows": rows}
    p = os.path.join(RUNS, args.out)
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n[out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
