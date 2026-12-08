"""V2.0 · 1.0OC-lite 500 步四条判据（只读现有结果，不重跑）。

用户 2026-11-30 定稿的四条判据（先 500 步验证，不直接跑 4800）：
  1) 显存峰值 < 3.5 GB
  2) CE 在降（500 步时 < 2.0）
  3) S8 std < 0.05（用末 20% 窗口，与 0.5OC 口径一致）
  4) swap > 5/10

四条全过 -> 跑满 4800；不全过 -> 停下诊断，不盲目续训。

另外按修正后的 probe 判据（相对置换基线 +0.15）记录 probe。

写 runs/v2_10oc_500.json。
"""
from __future__ import annotations

import json
import os
import statistics

R = r"D:\SeaCoT\runs"


def main():
    rep = json.load(open(os.path.join(R, "v2_10oc_500_report.json"), encoding="utf-8"))
    raw = json.load(open(os.path.join(R, "v2_10oc_500_raw.json"), encoding="utf-8"))
    perm = json.load(open(os.path.join(R, "v2_10oc_500_perm.json"), encoding="utf-8"))

    last = rep["final"]
    curve = rep["curve"]
    s8 = [c["S8_slot_cos"] for c in curve]
    ce = [c["ce_probe"] for c in curve]
    win_n = max(1, int(round(len(s8) * 0.20)))
    win = s8[-win_n:]

    mem = rep["peak_mem_GB"]
    ce_final = last["ce_probe"]
    ce_min = min(ce)
    s8_win_std = round(float(statistics.pstdev(win)), 4)
    s8_full_std = round(float(statistics.pstdev(s8)), 4)
    swap_changed = raw["swap_changed"]

    crit = {
        "1_vram_lt_3_5GB": {"value": mem, "unit": "GB", "threshold": 3.5,
                            "pass": bool(mem < 3.5)},
        "2_ce_lt_2_0_at_500": {"value": ce_final, "threshold": 2.0,
                               "ce_min_in_curve": round(ce_min, 4),
                               "ce_first": curve[0]["ce_probe"],
                               "trend_decreasing": bool(ce_final < curve[0]["ce_probe"]),
                               "pass": bool(ce_final < 2.0),
                               "margin": round(2.0 - ce_final, 4)},
        "3_s8_std_lt_0_05": {"value": s8_win_std, "threshold": 0.05,
                             "window_frac": 0.20, "window_n_points": win_n,
                             "full_curve_std": s8_full_std,
                             "pass": bool(s8_win_std < 0.05)},
        "4_swap_gt_5of10": {"value": "%d/10" % swap_changed, "threshold": ">5/10",
                            "counts": raw["state_swap"]["counts"],
                            "pass": bool(swap_changed > 5)},
    }
    n_pass = sum(1 for k in crit if crit[k]["pass"])
    all_pass = n_pass == 4

    probe_ok_main = bool(perm["gain_vs_shuffled"] >= 0.15)
    probe_ok_aux = bool(perm["gap_vs_majority"] >= -0.10)

    if all_pass:
        verdict = "4/4 全过 -> 跑满 4800 步"
        next_step = "跑满 4800（LR 2e-5，配置不变）"
    else:
        failed = [k for k in crit if not crit[k]["pass"]]
        verdict = "%d/4 过 -> 停下诊断，不盲目续训" % n_pass
        next_step = ("未过项：%s。500 步未达判据，按用户规格停止续训并诊断"
                     % "、".join(failed))

    out = {
        "experiment": "V2.0 · 1.0OC-lite 500 步验证（只放大宽度，层数保持 8）",
        "user_ruling": {
            "config": "d_model 768 / 8 层 / d_state 128 / slots 8（层数不放大）",
            "lr": "直接用 2e-5 起步，不试 3e-5/5e-5",
            "budget": "先 500 步验证，不直接跑 4800",
            "criteria": "四条全过才跑满；不全过停下诊断",
            "ce_role": "CE 只作不暴涨参考，不作硬门（但 500 步 <2.0 仍是四条判据之一）",
        },
        "config": {
            "preset": "1.0oc_lite", "d_model": 768, "n_layers": 8, "n_heads": 12,
            "d_state": 128, "slots": 8, "K": 4, "write_hidden": 256,
            "lr": 2e-5, "attn_temp": 0.07, "rope_theta": 0,
            "params_M": rep["params_M"], "peak_mem_GB": mem,
            "width_only": "d_model 512->768, d_state 96->128, slots 6->8, "
                          "write_hidden 170->256；层数 8 不变",
            "same_as_0_5oc": ["词表 108", "训练数据", "C1 语义修正版", "C2",
                              "L_state λ=0.2", "L_contrast", "F cosine tau=0.07", "E2"],
        },
        "criteria_4": crit,
        "criteria_passed": n_pass,
        "all_pass": all_pass,
        "verdict": verdict,
        "next_step": next_step,
        "probe": {
            "acc_101": perm["real_acc"],
            "balanced": perm["real_balanced"],
            "shuffled_baseline": perm["shuffled_mean"],
            "shuffled_std": perm["shuffled_std"],
            "majority_baseline": perm["majority_only"],
            "gain_vs_shuffled": perm["gain_vs_shuffled"],
            "gap_vs_majority": perm["gap_vs_majority"],
            "main_criterion_ge_shuffled_plus_0_15": probe_ok_main,
            "aux_criterion_ge_majority_minus_0_10": probe_ok_aux,
            "note": ("置换基线只有 %.3f（0.5OC 4800 是 0.330、0.25OC 是 0.445），"
                     "说明 500 步时模型的预测分布高度退化，置换基线本身失真；"
                     "+0.350 的『相对增益』因此偏乐观，不宜单独采信"
                     % perm["shuffled_mean"]),
        },
        "state_health": {
            "rank": last["rank_mean"], "sigma2_over_1": last["sigma2_over_1"],
            "S0_cos": last["S0_cos"], "S8_slot_cos": last["S8_slot_cos"],
            "note": "rank 8.0（slots=8 满秩）、σ₂/σ₁ 0.780 健康",
        },
        "ce_curve": {"first": curve[0]["ce_probe"], "last": ce_final,
                     "min": round(ce_min, 4)},
        "diagnosis_if_stop": {
            "which_failed": [k for k in crit if not crit[k]["pass"]],
            "observations": [
                "CE 末点 %.4f，只超阈值 %.4f（曲线 min 到过 %.4f），属边缘未过"
                % (ce_final, ce_final - 2.0, ce_min),
                "swap %d/10，与 0.25OC 500 步的 3/10 相同，未体现容量收益" % swap_changed,
                ("S8 末20%%窗口 std %.4f < 0.05（过），全曲线 std %.4f；"
                 "说明末段已稳、早段有较大摆动" % (s8_win_std, s8_full_std)),
                "置换基线 0.080 异常低，probe 相对判据不可靠",
            ],
        },
        "curve": curve,
        "artifacts": {"report": "runs/v2_10oc_500_report.json",
                      "ckpt_last": "runs/v2_10oc_500_last.pt",
                      "ckpt_named": "runs/ckpt_v2_10oc_500.pt",
                      "perm": "runs/v2_10oc_500_perm.json"},
    }
    json.dump(out, open(os.path.join(R, "v2_10oc_500.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print(json.dumps({"criteria_4": crit, "criteria_passed": n_pass,
                      "all_pass": all_pass, "verdict": verdict,
                      "next_step": next_step}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
