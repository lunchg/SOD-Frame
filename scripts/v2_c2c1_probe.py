"""V2.0 · C2/C1 500 步后的探针 + swap（五条判据里的两条）。

与 v2_gate_fix_probe.py 同口径（同 200 dev、同 101 类、同 5 折、同 10 对 swap），
另外补一条写进 v2_c2c1_500.json 的判定：

    swap 输出变化 > 5/10        <- 主判据
    probe CV >= 0.540 + 0.05    <- 辅助判据（基线 G4800 实测 0.540；不单独否决）

usage: python v2_c2c1_probe.py [ckpt]
"""
from __future__ import annotations

import json
import os
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_capability_diag3 as D          # noqa: E402

CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RUNS, "v2c2c1_500_last.pt")
OUT = os.path.join(RUNS, "v2_c2c1_probe.json")
REPORT = os.path.join(RUNS, "v2c2c1_500_report.json")
RUN_JSON = os.path.join(RUNS, "v2_c2c1_500.json")

PROBE_BASELINE = 0.540        # 基线 G4800 同口径实测
PROBE_TARGET = PROBE_BASELINE + 0.05
SWAP_STRICT = 5               # 用户定义：swap > 5/10 才算过（即至少 6 对改变）


def main():
    if not os.path.exists(CKPT):
        raise SystemExit("missing checkpoint: %s" % CKPT)
    eng = D.Engine(CKPT)
    train_rows = D.load(os.path.join(RUNS, "simple_train.jsonl")) + \
        D.load(os.path.join(DATA, "train.jsonl"))
    dev = D.load(os.path.join(RUNS, "simple_dev.jsonl"))

    print("== probe (200 dev, same protocol as diag3)")
    probe = D.check_probe(eng, dev, train_rows)
    print("   101-class acc %.3f±%.3f (baseline %.3f) | 11-class first-char %.3f"
          % (probe["cell0"]["acc_mean"], probe["cell0"]["acc_std"],
             probe["cell0"]["majority_baseline_mean"],
             probe["first_char_11class"]["acc_mean"]), flush=True)

    print("== state swap (10 pairs)")
    swap = D.check_swap(eng, dev)
    changed = swap["counts"]["changed_wrong"] + swap["counts"]["changed_correct"]
    print("   ", swap["counts"], flush=True)

    acc = probe["cell0"]["acc_mean"]
    cond_probe = bool(acc >= PROBE_TARGET)
    cond_swap = bool(changed > SWAP_STRICT)          # 用户定义：>5/10

    # 五条判据汇总：训练侧三条从 run 报告读，这里补后两条
    run_report = {}
    if os.path.exists(REPORT):
        run_report = json.load(open(REPORT, encoding="utf-8"))
    c5 = dict(run_report.get("criteria_5") or {})
    c5["swap_gt_5of10"] = cond_swap
    c5["probe_cv_ge_0_59"] = cond_probe
    c5["swap_changed"] = "%d/10" % changed
    c5["probe_cv"] = round(acc, 4)
    c5["probe_target"] = PROBE_TARGET
    c5["probe_majority_baseline"] = probe["cell0"]["majority_baseline_mean"]
    c5["first_char_11class"] = round(probe["first_char_11class"]["acc_mean"], 4)
    c5["first_char_11class_baseline"] = round(
        probe["first_char_11class"]["majority_baseline_mean"], 4)

    hard = ["gate_gt", "R_over_H_gated_gt", "swap_gt_5of10",
            "rank_ge_2", "sigma2_over_1_gt_0_3"]
    all_hard = all(bool(c5.get(k)) for k in hard)
    swap_pass = bool(c5["swap_gt_5of10"])
    if all_hard and cond_probe:
        branch = "五条全过 -> 扩 0.5OC（同配置）"
    elif all_hard and not cond_probe:
        branch = ("swap 过、probe 未到 %.2f -> 不判失败，可扩 0.5OC 但标注「probe 功效不足」"
                  % PROBE_TARGET)
    elif changed == SWAP_STRICT:
        branch = ("swap 恰好 %d/10（用户定义是 >5/10，差一对）-> 边缘未过；"
                  "按规格应上 C3，但建议先看 gate/读出是否还有余量" % changed)
    else:
        branch = "swap < 5/10 -> C2 不够，上 C3（V_r 从 token 侧取，槽内 token attention）"

    out = {
        "experiment": "V2.0 · C2/C1 500 步后探针（swap 为主判据）",
        "ckpt": os.path.basename(CKPT), "train_step": eng.step,
        "protocol": {"dev_samples": probe["n_dev"], "classes": probe["n_classes"],
                     "folds": probe["folds"], "swap_pairs": swap["n_pairs"],
                     "note": "与 diag3 / v2_gate_fix_probe 完全同口径"},
        "probe": {"cell0_101class": probe["cell0"],
                  "cell1_101class": probe["cell1"],
                  "first_char_11class": probe["first_char_11class"],
                  "class_distribution": probe["class_distribution"]},
        "state_swap": swap,
        "criteria_5": c5,
        "thresholds": {"probe_cv": PROBE_TARGET, "probe_baseline": PROBE_BASELINE,
                       "swap": ">5/10（至少 6 对改变）"},
        "swap_pass": swap_pass,
        "probe_pass": cond_probe,
        "all_hard_pass": all_hard,
        "can_expand_0_5OC": bool(all_hard),
        "probe_caveat": (None if cond_probe else
                         "probe 在 200x101 上功效不足（基线自身也只有 %.3f），"
                         "按用户规格不单独否决" % PROBE_BASELINE),
        "branch": branch,
        "comparison_vs_baseline_G4800": {
            "gate_fix_sk_probe_acc": 0.520,
            "baseline_G4800_probe_acc": PROBE_BASELINE,
            "baseline_swap_changed": "0/10",
        },
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # 回填 run 报告里的两条
    if run_report:
        run_report["criteria_5"] = c5
        run_report["swap_pass"] = swap_pass
        run_report["probe_pass"] = cond_probe
        run_report["all_criteria_pass"] = bool(all_hard and cond_probe)
        run_report["branch"] = branch
        json.dump(run_report, open(RUN_JSON, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print("backfilled -> %s" % RUN_JSON)

    print(json.dumps({"swap_pass": swap_pass, "probe_pass": cond_probe,
                      "all_hard_pass": all_hard, "branch": branch},
                     ensure_ascii=False, indent=2))
    print("written", OUT)


if __name__ == "__main__":
    main()
