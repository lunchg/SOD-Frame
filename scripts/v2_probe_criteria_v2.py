"""V2.0 · 按用户 2026-11-30 定稿的新 probe 判据，回填 0.5OC 两轮结果。

新判据（用户拍板）：
    主判据：probe >= 置换基线 + 0.15
    辅助：  probe >= 多数类基线 - 0.10
    绝对 0.6 保留为记录值，不作硬门

只读现有 json，不重跑。
写 runs/v2_probe_criteria_v2.json，并回填 v2_05oc_4800.json / v2_05oc_500.json。
"""
from __future__ import annotations

import json
import os

R = r"D:\SeaCoT\runs"

# 各轮的置换基线与多数类基线（实测值）
ROWS = {
    "0.25oc_500_no_pos": {
        "probe": 0.520, "shuffled": 0.445, "majority": 0.595,
        "swap": "3/10", "source": "v2_c2c1_cos_validation.json (permutation_check, 近似口径)",
    },
    "0.5oc_500_no_pos": {
        "probe": 0.510, "shuffled": None, "majority": 0.595,
        "swap": "未测", "source": "v2_05oc_500_probe.json",
    },
    "0.5oc_4800_no_pos": {
        "probe": 0.490, "shuffled": 0.330, "majority": 0.595,
        "swap": "7/10", "source": "v2_05oc_4800_perm.json + v2_05oc_4800_probe_raw.json",
    },
    "0.25oc_500_rope": {
        "probe": 0.480, "shuffled": None, "majority": 0.595,
        "swap": "2/10", "source": "v2_rope_500.json",
    },
}


def judge(row):
    """按新判据判定；置换基线缺失则无法判主判据。"""
    p = row["probe"]
    sh = row["shuffled"]
    maj = row["majority"]
    main_ok = None if sh is None else bool(p >= sh + 0.15)
    aux_ok = None if maj is None else bool(p >= maj - 0.10)
    gain_vs_shuffled = None if sh is None else round(p - sh, 4)
    gap_vs_majority = None if maj is None else round(p - maj, 4)
    return {
        "probe": p,
        "shuffled_baseline": sh,
        "majority_baseline": maj,
        "gain_vs_shuffled": gain_vs_shuffled,
        "gap_vs_majority": gap_vs_majority,
        "main_criterion_ge_shuffled_plus_0_15": main_ok,
        "aux_criterion_ge_majority_minus_0_10": aux_ok,
        "legacy_abs_0_6_recorded_only": round(p, 4),
        "legacy_abs_0_6_pass": bool(p > 0.6),
    }


def main():
    judged = {k: judge(v) for k, v in ROWS.items()}

    out = {
        "experiment": "V2.0 · probe 判据修正（用户 2026-11-30 拍板）",
        "why": ("绝对值 0.6 不可比：同一 ckpt 族的置换基线在不同容量下从 0.445 漂到 0.330，"
                "而多数类基线恒为 0.595；绝对阈值会随类别分布漂移"),
        "new_criteria": {
            "main": "probe >= 置换基线 + 0.15",
            "aux": "probe >= 多数类基线 - 0.10",
            "legacy": "绝对值 0.6 仅作记录，不作硬门",
        },
        "table": judged,
        "status_updates": {
            "0.5oc_4800": {
                "old": "S_K probe 0.490 未过 0.6 -> 未过",
                "new": ("swap 7/10 过、probe 相对过（0.490 vs 置换 0.330 = +0.160 >= 0.15）、"
                        "probe 辅助过（0.490 vs 多数类 0.595，差 -0.105，接近 -0.10 边界）、"
                        "S8 振荡未过"),
                "probe_main_pass": judged["0.5oc_4800_no_pos"]["main_criterion_ge_shuffled_plus_0_15"],
                "probe_aux_pass": judged["0.5oc_4800_no_pos"]["aux_criterion_ge_majority_minus_0_10"],
                "note": ("辅助判据差 -0.105 vs 阈值 -0.10，差 0.005 未过；"
                         "主判据明确过（+0.160 vs 0.15）"),
            },
            "0.5oc_500": {
                "old": "S_K probe 0.510 未过 0.6",
                "new": "置换基线未测 -> 主判据无法判定；需补置换检验",
            },
            "0.25oc_500_no_pos": {
                "new": ("probe 0.520 vs 置换 0.445 = +0.075 < 0.15 -> 主判据未过；"
                        "这与当时『+0.005 不显著』的结论一致（口径略有差异）"),
            },
            "0.25oc_500_rope": {
                "new": "置换基线未测 -> 主判据无法判定；但 swap 2/10 与 probe 0.480 都低于无位置版",
            },
        },
        "caveat": ("0.25oc_500_no_pos 的置换基线 0.445 取自 v2_c2c1_cos_validation"
                   "（那是 ckpt_c2c1_500，即 0.25OC+C2+C1 500 步），与 v2gate_sk_500 不完全同一 ckpt，"
                   "属近似口径，已在来源字段标注"),
    }

    json.dump(out, open(os.path.join(R, "v2_probe_criteria_v2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # 回填 4800
    p4800 = os.path.join(R, "v2_05oc_4800.json")
    if os.path.exists(p4800):
        j = json.load(open(p4800, encoding="utf-8"))
        j["first_criterion_summary"]["rejudged_by_new_criteria"] = judged["0.5oc_4800_no_pos"]
        j["first_criterion_summary"]["verdict"] = (
            "主判据过（+0.160 >= 0.15）；辅助判据差 0.005 未过；绝对 0.6 未过但已不作硬门")
        j["criteria"]["S_K_probe_gt_0.6"]["rejudged"] = "legacy threshold, not a hard gate"
        j["status_final"] = {
            "swap": "7/10 过",
            "probe_relative": "过（+0.160 vs 置换基线）",
            "probe_aux": "未过（差 0.005）",
            "S8_oscillation": "未过（std 0.0967 > 0.05）",
        }
        json.dump(j, open(p4800, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("backfilled", p4800)

    p500 = os.path.join(R, "v2_05oc_500.json")
    if os.path.exists(p500):
        j = json.load(open(p500, encoding="utf-8"))
        j["rejudged_by_new_criteria"] = judged["0.5oc_500_no_pos"]
        json.dump(j, open(p500, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("backfilled", p500)

    print(json.dumps(judged, ensure_ascii=False, indent=2))
    print("written", os.path.join(R, "v2_probe_criteria_v2.json"))


if __name__ == "__main__":
    main()
