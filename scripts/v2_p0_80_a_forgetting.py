# -*- coding: utf-8 -*-
"""
P0.80-B 遗忘侧：a 变大是否「保住早期项」但「增加地址碰撞」？（零训练）

场景：顺序写入 T_stream 项（a = 0.5 / 0.95 / 0.99），在流末尾查询**早期项**。
测：
  ① 早期检索率 early_retr —— 前 n_early 项里，argmax 正确且余弦>0.99 的比例
     （口径 = P0.41 的 r0：最早那一项能不能取回）
  ② 地址碰撞率 collision —— 早期项被**更晚的项**顶掉的比例（argmax 指向 j' > j）
  ③ 覆盖率 coverage  —— 早期项与「任一更晚项」余弦>0.99 的比例（被覆盖，不论 argmax）

判据解读（用户写死）：
  早期↑ 覆盖↑ → 冲突（容量与遗忘不可兼得，需显式淘汰）
  早期↑ 覆盖不变 → a 是纯收益
  早期不变 → a 只在 T ≤ ds 内有效

同时跑 T_stream=64（在容量内）与 T_stream=200（远超 ds）两组做对照。

用法： py -3.11 scripts/v2_p0_80_a_forgetting.py
"""
from __future__ import annotations
import json, os, torch

RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")
DS, SEED = 64, 0
A_LIST = [0.5, 0.95, 0.99]
T_STREAM = [64, 200]
N_EARLY = 8          # 「早期项」= 流里最早的 8 项


def run(T_stream, ds, a, n_early=N_EARLY, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    V = torch.randn(T_stream, ds, generator=g); V = V / V.norm(dim=1, keepdim=True)
    K = torch.randn(T_stream, ds, generator=g); K = K / K.norm(dim=1, keepdim=True)
    # 顺序写入：M_t = a·M_{t-1} + v_t k_tᵀ
    M = torch.zeros(ds, ds)
    for t in range(T_stream):
        M = a * M + torch.outer(V[t], K[t])
    G = K @ K.T
    Vhat = (M @ K.T) @ torch.linalg.pinv(G)
    vn = V / V.norm(dim=1, keepdim=True)
    hn = Vhat.T / Vhat.T.norm(dim=1, keepdim=True).clamp_min(1e-12)
    C = hn @ vn.T                                        # [还原项, 真值项]

    early = torch.arange(n_early)
    cos_self = C[early, early]
    argm = C[early].argmax(dim=1)
    early_ok = (argm == early) & (cos_self > 0.99)
    collision = (argm > early)                            # 被更晚的项顶掉
    # 覆盖：早期项与任一更晚项的余弦 > 0.99（信息被后写入者覆盖）
    cov = []
    for j in early:
        later = C[j, j + 1:] if j + 1 < T_stream else torch.zeros(1)
        cov.append(bool((later > 0.99).any()))
    return {
        "T_stream": T_stream, "a": a, "n_early": n_early,
        "early_retr": round(float(early_ok.float().mean()) * 100, 1),
        "collision": round(float(collision.float().mean()) * 100, 1),
        "coverage": round(sum(cov) / len(cov) * 100, 1),
        "cos_self_early_mean": round(float(cos_self.mean()), 4),
        "r0_oldest": round(float(cos_self[0]), 4),
    }


def main():
    rows = []
    print(f"{'T_stream':>8s} {'a':>5s} {'早期检索%':>9s} {'碰撞%':>7s} {'覆盖%':>7s} {'最早项cos':>9s}")
    for T in T_STREAM:
        for a in A_LIST:
            r = run(T, DS, a); rows.append(r)
            print(f"{T:8d} {a:5.2f} {r['early_retr']:8.1f}% {r['collision']:6.1f}% "
                  f"{r['coverage']:6.1f}% {r['r0_oldest']:9.4f}")

    interp = {}
    for T in T_STREAM:
        sub = [r for r in rows if r["T_stream"] == T]
        base, hi = sub[0], sub[-1]
        d_early = hi["early_retr"] - base["early_retr"]
        d_cov = hi["coverage"] - base["coverage"]
        if d_early <= 0:
            v = "a 只在 T<=ds 内有效（早期检索没提升）"
        elif d_cov > 0:
            v = "冲突：容量与遗忘不可兼得（早期↑ 覆盖↑）"
        else:
            v = "a 是纯收益（早期↑ 覆盖不变）"
        interp[str(T)] = {"d_early_pp": round(d_early, 1), "d_cov_pp": round(d_cov, 1), "verdict": v}

    out = {"experiment": "P0.80-B a 的遗忘/碰撞权衡", "script": "scripts/v2_p0_80_a_forgetting.py",
           "setup": {"ds": DS, "a": A_LIST, "T_stream": T_STREAM, "n_early": N_EARLY, "seed": SEED},
           "metric_notes": {
               "early_retr": "前 n_early 项中 argmax 正确且余弦>0.99 的比例（口径≈P0.41 的 r0，推广到前 8 项）",
               "collision": "早期项 argmax 指向更晚项的比例（地址碰撞）",
               "coverage": "早期项与任一更晚项余弦>0.99 的比例（信息被覆盖，不论 argmax）",
           },
           "interpretation": interp, "rows": rows}
    p = os.path.join(RUNS, "v2_p0_80_a_forgetting.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n判读：{json.dumps(interp, ensure_ascii=False)}")
    print(f"[out] {p}")


if __name__ == "__main__":
    main()
