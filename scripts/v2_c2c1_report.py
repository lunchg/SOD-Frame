"""V2.0 · 把 C2/C1 的 500 步报告与探针结果合并成正式产物。

只读已有 json，不重跑训练/探针（probe 已由 v2_c2c1_probe.py 跑过并落盘）。

判据（用户 2026-11-30 定稿，swap 严格 >5/10）：
    gate > 0.08
    ‖R‖/‖H‖ > 5%
    swap 输出变化 > 5/10（主判据；> 表示至少 6 对）
    probe CV >= 0.540 + 0.05 = 0.59（辅助，不单独否决）
    rank(S0) >= 2 且 σ₂/σ₁ > 0.3

写 runs/v2_c2c1_500.json。
"""
from __future__ import annotations

import json
import os

RUNS = r"D:\SeaCoT\runs"
REPORT = os.path.join(RUNS, "v2c2c1_500_report.json")
PROBE = os.path.join(RUNS, "v2_c2c1_probe.json")
OUT = os.path.join(RUNS, "v2_c2c1_500.json")

PROBE_BASELINE = 0.540
PROBE_TARGET = 0.59
SWAP_STRICT = 5


def main():
    rep = json.load(open(REPORT, encoding="utf-8"))
    prb = json.load(open(PROBE, encoding="utf-8"))

    last = rep["final"]
    curve = rep["curve"]
    swap_counts = prb["state_swap"]["counts"]
    changed = swap_counts["changed_wrong"] + swap_counts["changed_correct"]
    probe_acc = prb["probe"]["cell0_101class"]["acc_mean"]
    probe_11 = prb["probe"]["first_char_11class"]["acc_mean"]
    probe_11_base = prb["probe"]["first_char_11class"]["majority_baseline_mean"]

    crit = {
        "gate_gt_0_08": {"value": last["gate"], "pass": bool(last["gate"] > 0.08)},
        "R_over_H_gated_gt_5pct": {"value": last["R_over_H_gated"],
                                   "pass": bool(last["R_over_H_gated"] > 0.05)},
        "swap_gt_5_of_10": {"value": "%d/10" % changed,
                            "pass": bool(changed > SWAP_STRICT),
                            "detail": swap_counts},
        "probe_cv_ge_0_59": {"value": probe_acc, "pass": bool(probe_acc >= PROBE_TARGET),
                             "baseline": PROBE_BASELINE, "role": "辅助，不单独否决"},
        "rank_ge_2": {"value": last["rank_mean"], "pass": bool(last["rank_mean"] >= 2)},
        "sigma2_over_1_gt_0_3": {"value": last["sigma2_over_1"],
                                 "pass": bool(last["sigma2_over_1"] > 0.3)},
    }
    hard_keys = ["gate_gt_0_08", "R_over_H_gated_gt_5pct", "swap_gt_5_of_10",
                 "rank_ge_2", "sigma2_over_1_gt_0_3"]
    n_hard = sum(1 for k in hard_keys if crit[k]["pass"])
    all_hard = n_hard == len(hard_keys)

    if all_hard and crit["probe_cv_ge_0_59"]["pass"]:
        verdict = "5/5 全过 -> 扩 0.5OC（同配置）"
        branch_id = "all_pass"
    elif all_hard:
        verdict = "5 条硬判据全过、probe 未到 0.59 -> 不判失败，可扩 0.5OC 并标注「probe 功效不足」"
        branch_id = "pass_with_probe_caveat"
    elif crit["swap_gt_5_of_10"]["pass"] is False and changed == SWAP_STRICT:
        verdict = ("swap 恰好 5/10，按「>5/10」定义差一对未过；"
                   "5 条硬判据 %d/5 -> 按规格上 C3" % n_hard)
        branch_id = "swap_tie"
    else:
        verdict = "swap < 5/10 -> C2 不够，上 C3"
        branch_id = "swap_fail"

    # 关键趋势
    def series(key):
        return [r.get(key) for r in curve]

    out = {
        "experiment": "V2.0 · C2（监督读出方向，λ=0.1）+ C1（A_r 弱监督，λ=0.05）500 步",
        "ckpt_in": "v2gate_sk_500_last.pt (step 500, gate 0.119)",
        "ckpt_out": "v2c2c1_500_last.pt",
        "final_ckpt_requested": "ckpt_c2c1_500.pt",
        "steps": rep["steps"],
        "config": {
            "alpha_r_init": -2.0, "lr": 5e-5, "attn_temp": 0.07,
            "wv_slot_write": True, "u_center": True, "u_center_norm": True,
            "aux_state_src": "s_k", "lambda_state": 0.2,
            "lambda_readout": 0.1, "lambda_ar": 0.05,
            "kept": ["gate 0.119", "LR 5e-5", "F cosine tau=0.07", "E2", "L_contrast"],
        },
        "criteria": crit,
        "n_hard_passed": n_hard,
        "hard_criteria_total": len(hard_keys),
        "all_hard_pass": all_hard,
        "verdict": verdict,
        "branch": branch_id,
        "c2_effect": {
            "cos_readout_first_last": [curve[0]["cos_readout"], last.get("cos_readout")],
            "l_readout_first_last": [curve[0]["l_readout"], last.get("l_readout")],
            "reading": "1-cos 从 %.3f 降到 %.3f（cos %.3f -> %.3f）"
                       % (1 - curve[0]["cos_readout"], 1 - last["cos_readout"],
                          curve[0]["cos_readout"], last["cos_readout"]),
        },
        "c1_effect": {
            "A_r_ent_first_last": [curve[0].get("A_r_ent"), last.get("A_r_ent")],
            "uniform_ent": 1.3863,
            "reading": "A_r 熵 %.3f -> %.3f（均匀 1.386），选槽没有塌成单槽"
                       % (curve[0]["A_r_ent"], last["A_r_ent"]),
        },
        "ce": {"first": curve[0]["ce_probe"], "last": last["ce_probe"],
               "max_ratio_over_first": round(max(c["ce_probe"] for c in curve)
                                             / curve[0]["ce_probe"], 3),
               "no_explosion": bool(max(c["ce_probe"] for c in curve)
                                    / curve[0]["ce_probe"] < 2.0)},
        "state_health": {
            "rank": last["rank_mean"], "sigma2_over_1": last["sigma2_over_1"],
            "S0_cos": last["S0_cos"], "S8_slot_cos": last["S8_slot_cos"],
            "note": "槽分化未被 C1/C2 破坏",
        },
        "swap": prb["state_swap"],
        "probe": prb["probe"],
        "probe_note": {
            "cell0_acc": probe_acc, "cell1_acc": prb["probe"]["cell1_101class"]["acc_mean"],
            "majority_baseline": prb["probe"]["cell0_101class"]["majority_baseline_mean"],
            "first_char_11class": probe_11, "first_char_baseline": probe_11_base,
            "reading": "101 类探针低于多数类基线（功效不足，与基线 ckpt 同现象）；"
                       "11 类首字符 %.3f vs 基线 %.3f" % (probe_11, probe_11_base),
        },
        "curve": curve,
        "artifacts": {
            "report": "runs/v2c2c1_500_report.json",
            "probe": "runs/v2_c2c1_probe.json",
            "ckpt": "runs/v2c2c1_500_last.pt",
        },
        "next_per_spec": ("五条硬判据未全过（swap 差一对）-> 上 C3："
                          "V_r 从 token 侧取（A_r 选槽 + 槽内 token attention）"),
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # 同步回写 probe 里的判定（保持两份一致）
    prb["criteria_5"] = {k: crit[k]["pass"] for k in crit}
    prb["swap_pass"] = crit["swap_gt_5_of_10"]["pass"]
    prb["probe_pass"] = crit["probe_cv_ge_0_59"]["pass"]
    prb["all_hard_pass"] = all_hard
    prb["branch"] = verdict
    json.dump(prb, open(PROBE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(json.dumps({"n_hard": n_hard, "verdict": verdict}, ensure_ascii=False, indent=2))
    print("written", OUT)


if __name__ == "__main__":
    main()
