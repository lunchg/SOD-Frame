"""V2.0 · 1.0OC-lite + 4800 条 + 9600 步（2 epoch 对齐）的裁决。

用户 2026-12-01 定的判据：
    swap >= 7/10（对齐 0.5OC）
    val CE < 1.0 且末段均值 < 前段均值（仍在降）
    val-train 差 < 0.15

分支：
    swap >= 7/10 -> 1.0OC-lite 成功，进完整版（12 层）
    swap 6/10 不变 -> 不是训练充分度问题，是结构问题，看槽浪费诊断结果
    swap < 6/10 -> 容量放大有害，回 0.5OC

【本轮额外做的诚实校验】
swap 9/10 表面上大胜，但 must 检查原文输出质量：
9600 步模型 100 条 dev 的 exact-match = 0/100、30 条空输出。
若 swap 靠「输出变乱」换来，这个 9/10 不可采信。

写 runs/v2_10oc_d9600.json。
usage: python v2_10oc_d9600_report.py
"""
from __future__ import annotations

import json
import os
import statistics

R = r"D:\SeaCoT\runs"
REP = os.path.join(R, "v2_10oc_d9600_report.json")
RAW = os.path.join(R, "v2_10oc_d9600_probe_raw.json")
CE = os.path.join(R, "v2_10oc_d9600_ce.json")
QUAL = os.path.join(R, "v2_quality_check.json")
OUT = os.path.join(R, "v2_10oc_d9600.json")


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
    raw = json.load(open(RAW, encoding="utf-8"))
    ce = json.load(open(CE, encoding="utf-8"))
    qual = json.load(open(QUAL, encoding="utf-8")) if os.path.exists(QUAL) else None

    curve, last = rep["curve"], rep["final"]
    swap = raw["swap_changed"]
    val_ce = ce["val_ce"]
    train_ce = ce["train_ce"]
    gap = ce["val_minus_train"]

    # val CE 趋势：末段均值 vs 前段均值（用户要求「仍在降」）
    seg = segments(curve, "ce_probe")
    if len(seg) >= 2:
        first_mean = seg[0]["mean"]
        last_mean = seg[-1]["mean"]
        prev_mean = seg[-2]["mean"]
        declining = bool(last_mean < first_mean)
        last_vs_prev = bool(last_mean < prev_mean)
    else:
        first_mean = last_mean = prev_mean = None
        declining = last_vs_prev = None

    crit = {
        "swap_ge_7of10": {"value": "%d/10" % swap, "threshold": ">=7/10",
                          "pass": bool(swap >= 7)},
        "val_ce_lt_1_0": {"value": val_ce, "threshold": 1.0,
                          "pass": bool(val_ce < 1.0)},
        "val_ce_still_declining": {
            "value": {"first_seg_mean": first_mean, "prev_seg_mean": prev_mean,
                      "last_seg_mean": last_mean},
            "declining_vs_first": declining, "declining_vs_prev": last_vs_prev,
            "pass": bool(declining)},
        "val_minus_train_lt_0_15": {"value": gap, "threshold": 0.15,
                                    "pass": bool(gap < 0.15)},
    }
    n_pass = sum(1 for v in crit.values() if v["pass"])
    crit_all = n_pass == len(crit)

    # ---- 诚实校验：输出质量
    quality = None
    fatal_quality = False
    if qual:
        q10 = (qual.get("cks") or {}).get("10oc_d9600", {})
        quality = {
            "exact_match": q10.get("exact_match"),
            "exact_match_rate": q10.get("exact_match_rate"),
            "empty_outputs": q10.get("empty"),
            "degenerate": q10.get("degenerate"),
            "n": q10.get("n"),
            "by_template": q10.get("by_template"),
            "peers": {k: {"exact_match": v.get("exact_match"),
                          "n": v.get("n"),
                          "empty": v.get("empty")}
                      for k, v in (qual.get("cks") or {}).items() if k != "10oc_d9600"},
            "caveat": ("swap 依赖「换状态后输出改变」，若模型输出本身就是退化串，"
                       "swap 会虚高。必须与 exact-match 一起看"),
        }
        fatal_quality = bool((q10.get("exact_match") or 0) == 0)

    if crit_all and not fatal_quality:
        outcome = "SUCCESS"
        verdict = ("swap %d/10 >= 7/10、val CE %.4f <1.0 且在降、val-train %+.4f <0.15 "
                   "-> 1.0OC-lite 成功，可进完整版（12 层）"
                   % (swap, val_ce, gap))
        next_step = "进 1.0OC 完整版：d_model 768 / 12 层 / d_state 128 / slots 8"
    elif crit_all and fatal_quality:
        outcome = "INVALID_SWAP"
        verdict = ("四条判据字面全过（swap %d/10、val CE %.4f、val-train %+.4f），"
                   "但 exact-match = %s/%s、空输出 %s/%s、退化串 %s -> "
                   "swap 由「输出本来就乱」抬高，%d/10 不可采信，判【无效】而非成功"
                   % (swap, val_ce, gap,
                      quality["exact_match"], quality["n"],
                      quality["empty_outputs"], quality["n"],
                      quality.get("degenerate"), swap))
        next_step = ("输出质量是更根本的判据：exact-match 0%% 意味着模型根本没在解题，"
                     "此时 swap 只反映「输出不稳定」。应先查为什么 9600 步后输出退化"
                     "（30%% 空 + 26%% 单字符重复），而不是继续用 swap 判容量")
    elif swap == 6:
        outcome = "STRUCTURAL"
        verdict = "swap 6/10 不变 -> 不是训练充分度问题，是结构问题（看槽浪费诊断结果）"
        next_step = "结构诊断（注意：槽浪费诊断的三条归因缺陷已确认，不能直接采信）"
    else:
        outcome = "REGRESS"
        verdict = "swap %d/10 < 6/10 -> 容量放大有害，回 0.5OC 作为最优基线" % swap
        next_step = "回 0.5OC"

    out = {
        "experiment": "V2.0 · 1.0OC-lite + 4800 条 + 9600 步（2 epoch 对齐 0.5OC 的 2 epoch）",
        "why_2_epoch": ("0.5OC 是 2400 条 x 4800 步 = 2 epoch；1.0OC-lite 用 4800 条时"
                        "4800 步只有 1 epoch，不公平。对齐到 9600 步 = 2 epoch"),
        "config": {
            "preset": "1.0oc_lite", "d_model": 768, "n_layers": 8, "n_heads": 12,
            "d_state": 128, "slots": 8, "K": 4, "write_hidden": 256,
            "lr": 2e-5, "attn_temp": 0.07, "rope_theta": 0,
            "train_file": "simple_train_4800.jsonl", "data_n": 4800,
            "steps": rep["steps"], "epochs": round(rep["steps"] / 4800, 3),
            "params_M": rep["params_M"], "peak_mem_GB": rep["peak_mem_GB"],
        },
        "criteria": crit,
        "criteria_passed": n_pass,
        "criteria_all_pass": crit_all,
        "output_quality_check": quality,
        "quality_is_fatal": fatal_quality,
        "outcome": outcome,
        "verdict": verdict,
        "next_step": next_step,
        "swap_detail": raw["state_swap"],
        "ce": {"train_ce": train_ce, "val_ce": val_ce, "val_minus_train": gap,
               "curve_segments": seg},
        "state_health": {
            "rank": last["rank_mean"], "sigma2_over_1": last["sigma2_over_1"],
            "S0_cos": last["S0_cos"], "S8_slot_cos": last["S8_slot_cos"],
        },
        "cross_config": {
            "0.5oc_2400data_4800steps_2ep": {
                "swap": 7, "val_ce": 0.8629, "ce": 0.633},
            "1.0oc_2400data_4800steps_2ep": {
                "swap": 4, "train_ce": 1.3522, "ce": 1.209},
            "1.0oc_4800data_4800steps_1ep": {
                "swap": 6, "val_ce": 0.9755, "ce": 1.004},
            "1.0oc_4800data_9600steps_2ep": {
                "swap": swap, "val_ce": val_ce, "ce": last["ce_probe"],
                "exact_match": (quality or {}).get("exact_match")},
        },
        "curve": curve,
        "artifacts": {"report": "runs/v2_10oc_d9600_report.json",
                      "ckpt": "runs/ckpt_v2_10oc_d9600.pt",
                      "quality": "runs/v2_quality_check.json"},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(json.dumps({"criteria": crit, "criteria_passed": n_pass,
                      "outcome": outcome, "verdict": verdict,
                      "next_step": next_step}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
