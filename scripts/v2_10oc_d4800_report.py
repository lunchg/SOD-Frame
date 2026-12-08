"""V2.0 · 1.0OC-lite + 4800 条数据的第二步裁决（只读现有结果）。

用户 2026-11-30 定的判据（解法 2：扩数据，不扩步数、不降容量）：
    swap > 5/10          （过终止线）
    train CE < 0.9       （接近 0.5OC 的 0.715 量级）
    val-train 差 < 0.15  （没有过拟合）

分支：
    swap >= 7/10 -> 1.0OC-lite 成功，进完整版（12 层）
    swap 5-7/10  -> 过判据但低于 0.5OC，记录「数据扩增有效但不足」，考虑扩到 9600
    swap <= 5/10 -> 数据扩增不是解药，问题在读出结构，回 0.5OC 做读出消融

写 runs/v2_10oc_4800_d4800.json。
usage: python v2_10oc_d4800_report.py
"""
from __future__ import annotations

import json
import os
import statistics

R = r"D:\SeaCoT\runs"
REP = os.path.join(R, "v2_10oc_4800_d4800_report.json")
RAW = os.path.join(R, "v2_10oc_4800_d4800_probe_raw.json")
CE = os.path.join(R, "v2_10oc_4800_d4800_ce.json")
OUT = os.path.join(R, "v2_10oc_4800_d4800.json")

# 对照：同配置但 2400 条数据
BASE_2400 = {
    "data": 2400, "swap": 4, "ce": 1.209, "train_ce": 1.3522,
    "val_ce": 1.3540, "val_minus_train": 0.0018,
    "probe": 0.555, "params_M": 60.95,
}
# 对照：0.5OC 4800 步（LR 2e-5，2400 条）
BASE_05 = {
    "data": 2400, "swap": 7, "ce": 0.633, "train_ce": 0.7153,
    "val_ce": 0.8629, "val_minus_train": 0.1477,
    "probe": 0.490, "params_M": 27.06,
}


def segments(curve, key, n_seg=8):
    vals = [c[key] for c in curve]
    steps = [c["step"] for c in curve]
    size = max(1, len(vals) // n_seg)
    out = []
    for i in range(0, len(vals), size):
        v, s = vals[i:i + size], steps[i:i + size]
        if len(v) < 2:
            continue
        out.append({"steps": [s[0], s[-1]], "min": round(min(v), 4),
                    "mean": round(statistics.fmean(v), 4),
                    "std": round(statistics.pstdev(v), 4)})
    return out


def main():
    rep = json.load(open(REP, encoding="utf-8"))
    curve = rep["curve"]
    last = rep["final"]

    if not os.path.exists(RAW):
        raise SystemExit("missing %s (probe/swap 还没跑)" % RAW)
    raw = json.load(open(RAW, encoding="utf-8"))

    ce_extra = json.load(open(CE, encoding="utf-8")) if os.path.exists(CE) else None

    swap = raw["swap_changed"]
    train_ce = (ce_extra or {}).get("train_ce")
    val_ce = (ce_extra or {}).get("val_ce")
    gap = (round(val_ce - train_ce, 4)
           if (train_ce is not None and val_ce is not None) else None)

    crit = {
        "swap_gt_5of10": {"value": "%d/10" % swap, "threshold": ">5/10",
                          "pass": bool(swap > 5)},
        "train_ce_lt_0_9": {"value": train_ce, "threshold": 0.9,
                            "pass": (None if train_ce is None else bool(train_ce < 0.9))},
        "val_minus_train_lt_0_15": {"value": gap, "threshold": 0.15,
                                    "pass": (None if gap is None else bool(gap < 0.15))},
    }
    known = [v for v in crit.values() if v["pass"] is not None]
    n_pass = sum(1 for v in known if v["pass"])
    all_pass = bool(len(known) == 3 and n_pass == 3)

    if swap >= 7:
        branch = "SUCCESS"
        verdict = ("swap %d/10 >= 7/10 -> 1.0OC-lite 成功，可进完整版（12 层）" % swap)
        next_step = "进 1.0OC 完整版：d_model 768 / 12 层 / d_state 128 / slots 8"
    elif swap > 5:
        branch = "PARTIAL"
        verdict = ("swap %d/10，过 >5/10 判据但低于 0.5OC 的 7/10 -> "
                   "记录「数据扩增有效但不足」，考虑扩到 9600 条" % swap)
        next_step = "扩数据到 9600 条再验（或先诊断为何仍低于 0.5OC）"
    else:
        branch = "FAIL"
        verdict = ("swap %d/10 <= 5/10 -> 数据扩增不是解药，问题在读出结构，"
                   "回 0.5OC 做读出消融" % swap)
        next_step = "解法 3（降容量到 640/8/96/6）或 V2.0 读出重设计"

    out = {
        "experiment": "V2.0 · 1.0OC-lite + 4800 条数据重训 4800 步（解法 2：扩数据）",
        "hypothesis": ("1.0OC-lite 的 swap 4/10 是欠拟合（train CE 1.352 = 0.5OC 的 1.89 倍、"
                       "val-train 0.0018、样本/参数比 0.039）。扩数据到 4800 应提升 train 拟合度，"
                       "若 swap 随之上升则证明是数据瓶颈而非结构瓶颈"),
        "config": {
            "preset": "1.0oc_lite", "d_model": 768, "n_layers": 8, "n_heads": 12,
            "d_state": 128, "slots": 8, "K": 4, "write_hidden": 256,
            "lr": 2e-5, "attn_temp": 0.07, "rope_theta": 0,
            "train_file": "simple_train_4800.jsonl", "data_n": 4800,
            "params_M": rep["params_M"], "peak_mem_GB": rep["peak_mem_GB"],
            "only_variable_vs_2400_run": "数据量 2400 -> 4800（步数、容量、其他超参全部不变）",
        },
        "criteria": crit,
        "criteria_passed": n_pass,
        "all_pass": all_pass,
        "outcome": branch,
        "verdict": verdict,
        "next_step": next_step,
        "comparison": {
            "1.0oc_2400data_4800steps": BASE_2400,
            "1.0oc_4800data_4800steps": {
                "data": 4800, "swap": swap, "ce": last["ce_probe"],
                "train_ce": train_ce, "val_ce": val_ce, "val_minus_train": gap,
                "probe": (raw.get("probe") or {}).get("cell0", {}).get("acc_mean"),
                "params_M": rep["params_M"],
            },
            "0.5oc_2400data_4800steps": BASE_05,
            "delta_swap_vs_2400": swap - BASE_2400["swap"],
            "delta_swap_vs_0_5oc": swap - BASE_05["swap"],
            "delta_train_ce_vs_2400": (None if train_ce is None
                                       else round(train_ce - BASE_2400["train_ce"], 4)),
        },
        "state_health": {
            "rank": last["rank_mean"], "sigma2_over_1": last["sigma2_over_1"],
            "S0_cos": last["S0_cos"], "S8_slot_cos": last["S8_slot_cos"],
        },
        "ce_segments": segments(curve, "ce_probe"),
        "epochs": {"data": 4800, "steps": rep["steps"], "epochs": round(rep["steps"] / 4800, 3)},
        "curve": curve,
        "artifacts": {"report": "runs/v2_10oc_4800_d4800_report.json",
                      "ckpt": "runs/ckpt_v2_10oc_4800_d4800.pt",
                      "data": "runs/simple_train_4800.jsonl",
                      "data_check": "runs/v2_data_scale_check.json"},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(json.dumps({"criteria": crit, "criteria_passed": n_pass,
                      "outcome": branch, "verdict": verdict,
                      "next_step": next_step}, ensure_ascii=False, indent=2))
    print()
    print("CE 分段:", json.dumps(out["ce_segments"], ensure_ascii=False))


if __name__ == "__main__":
    main()
