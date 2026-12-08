"""V2.0 · gate 修复后的复测：线性探针 + state-swap（只在三条判据全过时才需要跑）。

复用 v2_capability_diag3.py 的 Engine / check_probe / check_swap，保证与修复前的口径完全一致
（同样 200 条 dev、同样 top-100+other 101 类、同样 5 折分层、同样 10 对 swap）。

写 runs/v2_gate_fix_probe.json：探针 CV 准确率（101 类 + 11 类首字符）、swap 三分类、
与修复前（runs/v2_model_capability_diag3.json）的对比，以及"能否扩 0.5OC"的判定。

usage: python v2_gate_fix_probe.py [ckpt]
"""
from __future__ import annotations

import json
import os
import sys

RUNS = r"D:\SeaCoT\runs"
DATA = r"D:\SeaCoT\data"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_capability_diag3 as D          # noqa: E402

CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RUNS, "ckpt_gate_fix_500.pt")
OUT = os.path.join(RUNS, "v2_gate_fix_probe.json")
PREV = os.path.join(RUNS, "v2_model_capability_diag3.json")


def main():
    if not os.path.exists(CKPT):
        raise SystemExit("missing checkpoint: %s" % CKPT)
    eng = D.Engine(CKPT)
    train_rows = D.load(os.path.join(RUNS, "simple_train.jsonl")) + \
        D.load(os.path.join(DATA, "train.jsonl"))
    dev = D.load(os.path.join(RUNS, "simple_dev.jsonl"))

    print("== probe (200 dev, same protocol as diag3)")
    probe = D.check_probe(eng, dev, train_rows)
    print("   101-class acc %.3f±%.3f (baseline %.3f) | 11-class first-char acc %.3f"
          % (probe["cell0"]["acc_mean"], probe["cell0"]["acc_std"],
             probe["cell0"]["majority_baseline_mean"], probe["first_char_11class"]["acc_mean"]))
    print("== state swap (10 pairs)")
    swap = D.check_swap(eng, dev)
    print("   ", swap["counts"])

    prev = json.load(open(PREV, encoding="utf-8")) if os.path.exists(PREV) else {}
    prev_probe = (prev.get("check2_linear_probe", {}).get("cell0", {})
                  if prev else {})
    prev_swap = prev.get("check3_state_swap", {}) if prev else {}

    acc = probe["cell0"]["acc_mean"]
    base = probe["cell0"]["majority_baseline_mean"]
    changed = swap["output_changed_share"]
    cond_probe = acc > 0.6
    cond_swap = changed > 0.0
    can_expand = bool(cond_probe and cond_swap)

    out = {
        "experiment": "gate 修复后的复测（ckpt_gate_fix_500.pt）",
        "ckpt": os.path.basename(CKPT), "train_step": eng.step,
        "protocol": {"dev_samples": probe["n_dev"], "classes": probe["n_classes"],
                     "folds": probe["folds"], "swap_pairs": swap["n_pairs"],
                     "note": "与修复前 diag3 完全相同的口径，可直接对比"},
        "probe": {
            "cell0_101class": probe["cell0"],
            "cell1_101class": probe["cell1"],
            "first_char_11class": probe["first_char_11class"],
            "class_distribution": probe["class_distribution"],
        },
        "state_swap": swap,
        "comparison_vs_prefix": {
            "before": {"probe_acc": prev_probe.get("acc_mean"),
                       "probe_balanced": prev_probe.get("balanced_acc_mean"),
                       "probe_baseline": prev_probe.get("majority_baseline_mean"),
                       "swap": prev_swap.get("counts")},
            "after": {"probe_acc": acc,
                      "probe_balanced": probe["cell0"]["balanced_acc_mean"],
                      "probe_baseline": base,
                      "swap": swap["counts"]},
            "probe_acc_delta": (round(acc - prev_probe["acc_mean"], 4)
                                if prev_probe.get("acc_mean") is not None else None),
        },
        "criteria": {"probe_cv_acc_gt_0_6": cond_probe,
                     "swap_output_changes": cond_swap,
                     "note": "两条都成立才扩 0.5OC"},
        "can_expand_0_5OC": can_expand,
        "one_line_conclusion": (
            "gate 打开后 S_K 的线性可读性 acc %.3f（基线 %.3f，修复前 %.3f），"
            "state-swap 输出改变 %d/%d（修复前 0/%d）→ %s"
            % (acc, base, prev_probe.get("acc_mean") if prev_probe else -1,
               swap["counts"]["changed_wrong"] + swap["counts"]["changed_correct"],
               swap["n_pairs"], prev_swap.get("n_pairs", swap["n_pairs"]),
               "可以扩 0.5OC" if can_expand else "暂不扩 0.5OC（见 criteria）")),
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"can_expand_0_5OC": can_expand,
                      "criteria": out["criteria"],
                      "one_line": out["one_line_conclusion"]}, ensure_ascii=False, indent=2))
    print("written", OUT)


if __name__ == "__main__":
    main()
