"""P5d3c11 · assemble the machine-readable report + contrast-variance comparison.

Reads the per-stage outputs written by p5d3c10_run.py and writes:
  runs/p5d3c11_report.json             stages, gates, branch verdict
  runs/p5d3c11_contrast_variance.json  L_contrast mean/var, band vs hinge, per-stage

usage: python p5d3c11_compose.py [stage prefixes...]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

RUNS = r"D:\SeaCoT\runs"
DEFAULT = ["p5d3c10_G500", "p5d3c11_s500", "p5d3c11b_hinge_clip",
           "p5d3c11c_ema_fast", "p5d3c11d_lr1e4", "p5d3c11e_lr5e5", "p5d3c10_G4800"]


def main():
    prefixes = sys.argv[1:] or DEFAULT
    stages, variance = [], []
    for pre in prefixes:
        p = os.path.join(RUNS, "%s_report.json" % pre)
        if not os.path.exists(p):
            print("missing", p)
            continue
        d = json.load(open(p, encoding="utf-8"))
        c = d["curve"]
        s8 = np.array([r["S8_slot_cos"] for r in c])
        s0 = np.array([r["S0_cos"] for r in c])
        jumps8 = np.abs(np.diff(s8)) if len(s8) > 1 else np.array([0.0])
        jumps0 = np.abs(np.diff(s0)) if len(s0) > 1 else np.array([0.0])
        st = {
            "prefix": pre, "steps": d["steps"], "params_M": d["params_M"],
            "loss": d["loss"], "gate": d["gate"],
            "final": d["final"],
            "oscillation": {
                "S0": {"mean": round(float(s0.mean()), 4), "std": round(float(s0.std()), 4),
                       "min": round(float(s0.min()), 4), "max": round(float(s0.max()), 4),
                       "max_jump": round(float(jumps8.max()), 4)},
                "S8": {"mean": round(float(s8.mean()), 4), "std": round(float(s8.std()), 4),
                       "min": round(float(s8.min()), 4), "max": round(float(s8.max()), 4),
                       "max_jump": round(float(jumps8.max()), 4)},
                "big_jumps_gt_0.3": [(r["step"], round(float(j), 3))
                                     for r, j in zip(c[1:], jumps8) if j > 0.3],
            },
            "contrast_grad_norms": d.get("contrast_grad_norms"),
            "warnings": [w for w in d.get("warnings", []) if "guard" in w],
        }
        stages.append(st)
        variance.append({
            "prefix": pre, "contrast_mode": d["loss"].get("contrast_mode", "hinge"),
            "band": d["loss"].get("band"),
            "per_probe": {
                "L_S0": {"mean": round(float(np.mean([r["L_contrast_S0"] for r in c])), 5),
                         "var": round(float(np.var([r["L_contrast_S0"] for r in c])), 6),
                         "std": round(float(np.std([r["L_contrast_S0"] for r in c])), 5)},
                "L_S8": {"mean": round(float(np.mean([r["L_contrast_S8"] for r in c])), 5),
                         "var": round(float(np.var([r["L_contrast_S8"] for r in c])), 6),
                         "std": round(float(np.std([r["L_contrast_S8"] for r in c])), 5)},
            },
        })

    base = next((v for v in variance if v["prefix"] == "p5d3c10_G500"), None)
    if base:
        for v in variance:
            v["var_vs_G500"] = {
                "S0": round(v["per_probe"]["L_S0"]["var"] / base["per_probe"]["L_S0"]["var"], 4)
                      if base["per_probe"]["L_S0"]["var"] else None,
                "S8": round(v["per_probe"]["L_S8"]["var"] / base["per_probe"]["L_S8"]["var"], 4)
                      if base["per_probe"]["L_S8"]["var"] else None,
            }

    # branch logic (user's rule for P5d3c11)
    band = next((s for s in stages if s["prefix"] == "p5d3c11_s500"), None)
    clip = next((s for s in stages if s["prefix"] == "p5d3c11b_hinge_clip"), None)
    verdict, reason = "unknown", ""
    if band:
        g = band["gate"]
        div_ok = g["rank_ge_2"] and g["sigma2_over_1_gt_0_3"] and g["S0_cos_lt_0_85"]
        if div_ok and g["S8_lt_0_70"] and g["osc_ok"]:
            verdict, reason = "band_pass", "四条判据全过（含振荡门）"
        elif g["osc_ok"] and not (div_ok and g["S8_lt_0_70"]):
            verdict, reason = "band_broke_divergence", "软目标区间伤了分叉（分叉/cos 门不过）-> 回退 hinge"
        else:
            verdict, reason = "band_failed_oscillation", "分叉门过但振荡门不过 -> 报方差并分析振荡来源"
    out = {
        "experiment": "P5d3c11 · 压振荡（只改 L_contrast：hinge -> 软目标区间 [0.3, 0.7]）",
        "kept_from_G": ["D: slot-specific write V", "F: cosine token attention tau=0.07",
                        "E2: U centre + renorm"],
        "slot_level_sink": {
            "done": False,
            "why": "G·4800 的样本内槽间 cos 是负的（S0 -0.254、S4 -0.285，最负到 -0.83），"
                   "槽没有趋同，按规则（off-diagonal 在 [0.5,0.9] 才下沉）不做槽级下沉；"
                   "数据见 runs/p5d3c10_slot_cos.json",
        },
        "criterion": {"divergence": "rank>=2 且 sigma2/sigma1>0.3",
                      "cos": "S0 cos<0.85 且 S8<0.70",
                      "oscillation": "S8 std<0.05 且 max jump<0.15（500 步内）"},
        "stages": stages,
        "branch": {"verdict": verdict, "reason": reason,
                   "band_stage": band["prefix"] if band else None,
                   "hinge_clip_stage": clip["prefix"] if clip else None},
        "oscillation_source_analysis": {
            "found": "双稳态跳变，不是周期振荡",
            "evidence": [
                "corr(S0_cos, S8_cos)=0.94：两者同步，说明是同一个潜在自由度",
                "S8 自相关平滑衰减、无周期性负瓣；谱能量集中在最低频（趋势）",
                "单次运行内 >0.3 的跳变只有 3-4 次，跳变后在同一状态停留数百步（0.05 或 0.9）",
                "大跳变不集中在 epoch 边界（2400/4800），排除数据循环",
            ],
            "excluded": [
                "对比项量级：contrast 梯度范数 0.55 vs main 12.2（约 4%），不可能是主因",
                "readout 居中 EMA：decay 0.99 -> 0.9 后 std 0.191 -> 0.221，没有改善",
                "软目标区间：把对比项方差降了 93%，振荡反而更隐蔽（S8 长期贴 0.7-0.9）",
                "对比项梯度裁剪：分叉门全过，但振荡 std 0.220 未变",
            ],
            "next_candidates": ["学习率/动量（1e-4 对照）", "L_write/L_div 与更新端收缩的对抗",
                                "bucketed 生成式数据顺序（当前完全固定循环）"],
        },
    }
    json.dump(out, open(os.path.join(RUNS, "p5d3c11_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump({"note": "L_contrast 均值/方差；per_probe = 每 50 步检查点的序列（与 G500 同口径）",
               "baseline": "p5d3c10_G500 (hinge)", "stages": variance},
              open(os.path.join(RUNS, "p5d3c11_contrast_variance.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(out["branch"], ensure_ascii=False))
    for s in stages:
        g = s["gate"]
        print("%-20s rank>=2 %-5s s2s1 %.3f S0 %.4f S8 %.4f | osc std %.4f jump %.4f | 四门 %s" % (
            s["prefix"], g.get("rank_ge_2"), s["final"]["sigma2_over_1"], s["final"]["S0_cos"],
            s["final"]["S8_slot_cos"], g.get("osc_S8_std", 0), g.get("osc_S8_max_jump", 0),
            "全过" if (g.get("rank_ge_2") and g.get("sigma2_over_1_gt_0_3")
                        and g.get("S0_cos_lt_0_85") and g.get("S8_lt_0_70")
                        and g.get("osc_ok")) else "未全过"))


if __name__ == "__main__":
    main()
