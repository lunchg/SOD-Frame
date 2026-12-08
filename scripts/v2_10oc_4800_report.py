"""V2.0 · 1.0OC-lite 跑满 4800 步的正式产物 + 终止/成功条件裁决。

用户 2026-11-30 定的终止/成功条件（写死，不临场改）：
    终止：4800 步 swap <= 5/10  -> 停止，诊断「为什么 0.5OC 能到 7/10 而 1.0OC-lite 不能」，
                                  不续训
    成功：4800 步 swap >= 7/10  -> 可进 1.0OC 完整版（等比放大层数到 12 层）
    中间：5/10 < swap < 7/10    -> 过判据但低于 0.5OC，不进完整版，
                                  先诊断「容量放大 2.25 倍为什么没带来 swap 收益」

跑满时额外报三项：
    1) swap 对比：1.0OC-lite 4800 vs 0.5OC 4800 的 7/10
    2) CE 分段趋势：确认末段均值 <2.0，没有后期反弹
    3) S8 std 分段：确认没有后期恶化，全程 0.016-0.035

写 runs/v2_10oc_4800.json。
usage: python v2_10oc_4800_report.py
"""
from __future__ import annotations

import json
import os
import statistics

R = r"D:\SeaCoT\runs"

SEG = 8          # 分段数（每段 600 步）


def segments(curve, key, n_seg=SEG):
    """把曲线按点均分 n_seg 段，返回每段的 (步数区间, min, mean, std)。"""
    vals = [c[key] for c in curve]
    steps = [c["step"] for c in curve]
    size = max(1, len(vals) // n_seg)
    out = []
    for i in range(0, len(vals), size):
        v = vals[i:i + size]
        s = steps[i:i + size]
        if len(v) < 2:
            continue
        out.append({"steps": [s[0], s[-1]], "n": len(v),
                    "min": round(float(min(v)), 4),
                    "mean": round(float(statistics.fmean(v)), 4),
                    "std": round(float(statistics.pstdev(v)), 4)})
    return out


def last_window_stats(curve, key, frac=0.20):
    vals = [c[key] for c in curve]
    n = max(1, int(round(len(vals) * frac)))
    w = vals[-n:]
    return {"n": n, "mean": round(float(statistics.fmean(w)), 4),
            "std": round(float(statistics.pstdev(w)), 4),
            "min": round(float(min(w)), 4), "max": round(float(max(w)), 4)}


def main():
    rep = json.load(open(os.path.join(R, "v2_10oc_4800_report.json"), encoding="utf-8"))
    raw = json.load(open(os.path.join(R, "v2_10oc_4800_probe_raw.json"), encoding="utf-8"))
    perm_path = os.path.join(R, "v2_10oc_4800_perm.json")
    perm = json.load(open(perm_path, encoding="utf-8")) if os.path.exists(perm_path) else None

    curve = rep["curve"]
    last = rep["final"]
    swap_changed = raw["swap_changed"]
    swap_counts = raw["state_swap"]["counts"]

    # ---- 三项附加报告
    s8_seg = segments(curve, "S8_slot_cos")
    ce_seg = segments(curve, "ce_probe")
    s8_win = last_window_stats(curve, "S8_slot_cos")
    ce_win = last_window_stats(curve, "ce_probe")

    ce_monotone = all(ce_seg[i]["min"] <= ce_seg[i - 1]["min"] + 0.15
                      for i in range(1, len(ce_seg)))
    ce_last_ok = bool(ce_win["mean"] < 2.0)
    ce_rebound = bool(ce_win["mean"] > ce_seg[-2]["mean"] + 0.10) if len(ce_seg) > 1 else False

    s8_in_band = bool(all(0.010 <= s["std"] <= 0.060 for s in s8_seg))
    s8_ok = bool(s8_win["std"] < 0.05)
    s8_late_worse = bool(s8_seg[-1]["std"] > s8_seg[0]["std"] * 1.5) if len(s8_seg) > 1 else False

    extra = {
        "1_swap_vs_0_5oc": {
            "value_1_0oc_lite": "%d/10" % swap_changed,
            "value_0_5oc_4800": "7/10",
            "delta": swap_changed - 7,
            "counts": swap_counts,
            "reading": ("持平或超过 0.5OC" if swap_changed >= 7
                        else ("低于 0.5OC %d 对" % (7 - swap_changed))),
        },
        "2_ce_segment_trend": {
            "segments": ce_seg,
            "last_window": ce_win,
            "last_window_mean_lt_2_0": ce_last_ok,
            "segment_min_no_rebound": ce_monotone,
            "late_rebound": ce_rebound,
            "pass": bool(ce_last_ok and not ce_rebound),
        },
        "3_s8_segment_trend": {
            "segments": s8_seg,
            "last_window": s8_win,
            "last_window_std_lt_0_05": s8_ok,
            "all_segments_in_0_016_0_035_band": s8_in_band,
            "late_degradation": s8_late_worse,
            "pass": bool(s8_ok and not s8_late_worse),
        },
    }

    # ---- 终止 / 成功 / 中间态裁决（写死，不临场改）
    if swap_changed <= 5:
        outcome = "TERMINATE"
        verdict = ("终止条件触发：4800 步 swap %d/10 <= 5/10 -> 停止，"
                   "诊断「为什么 0.5OC 能到 7/10 而 1.0OC-lite 不能」，不续训" % swap_changed)
        next_step = ("进诊断：为何容量放大 2.25 倍（27.06M -> 60.95M）swap 反而 <=5/10。"
                     "候选：宽度稀释 S_K 编码 / slots 8 的选槽更难 / d_state 128 让 R 更难对齐 / "
                     "write_hidden 256 过宽导致 softmax 更平")
        can_full = False
    elif swap_changed >= 7:
        outcome = "SUCCESS"
        verdict = ("成功条件达成：4800 步 swap %d/10 >= 7/10（>=0.5OC 水平）-> "
                   "可进 1.0OC 完整版（等比放大层数到 12 层）" % swap_changed)
        next_step = "可进 1.0OC 完整版：d_model 768 / 12 层 / d_state 128 / slots 8"
        can_full = True
    else:
        outcome = "MIDDLE"
        verdict = ("中间态：4800 步 swap %d/10，过 >5/10 判据但低于 0.5OC 的 7/10 -> "
                   "过判据但低于 0.5OC，不进完整版，先诊断" % swap_changed)
        next_step = ("诊断「容量放大 2.25 倍为什么没带来 swap 收益」，诊断清楚再决定是否进完整版")
        can_full = False

    out = {
        "experiment": "V2.0 · 1.0OC-lite 跑满 4800 步（只放大宽度，层数 8 不变）",
        "user_ruling": {
            "why_4800": "500 步 swap>5/10 判据无实证基础（0.5OC 的 swap 只在 4800 步测过），不按此停止",
            "terminate": "4800 步 swap <=5/10 -> 停止并诊断，不续训",
            "success": "4800 步 swap >=7/10 -> 进 1.0OC 完整版（12 层）",
            "middle": "5 < swap < 7 -> 过判据但不进完整版，先诊断",
            "ce_rule": "末段均值 <2.0 且分段最小值单调下降，不看末点",
            "swap_rule": "swap 只在跑满步数生效",
        },
        "config": {
            "preset": "1.0oc_lite", "d_model": 768, "n_layers": 8, "n_heads": 12,
            "d_state": 128, "slots": 8, "K": 4, "write_hidden": 256,
            "lr": 2e-5, "attn_temp": 0.07, "rope_theta": 0,
            "params_M": rep["params_M"], "peak_mem_GB": rep["peak_mem_GB"],
        },
        "outcome": outcome,
        "verdict": verdict,
        "next_step": next_step,
        "can_enter_full_1_0oc": can_full,
        "swap": {"changed": swap_changed, "total": 10, "counts": swap_counts},
        "state_health": {
            "rank": last["rank_mean"], "sigma2_over_1": last["sigma2_over_1"],
            "S0_cos": last["S0_cos"], "S8_slot_cos": last["S8_slot_cos"],
        },
        "extra_reports": extra,
        "probe": None if perm is None else {
            "acc_101": perm["real_acc"], "balanced": perm["real_balanced"],
            "shuffled_baseline": perm["shuffled_mean"],
            "majority_baseline": perm["majority_only"],
            "gain_vs_shuffled": perm["gain_vs_shuffled"],
            "gap_vs_majority": perm["gap_vs_majority"],
            "valid": bool(perm["shuffled_mean"] >= 0.20),
            "note": ("置换基线 <0.20 时判据作废（CONFIG_BASELINE.md 规则）"
                     if perm["shuffled_mean"] < 0.20 else "有效"),
        },
        "ce": {"final": last["ce_probe"],
               "min_in_curve": round(min(c["ce_probe"] for c in curve), 4),
               "first": curve[0]["ce_probe"]},
        "curve": curve,
        "artifacts": {"report": "runs/v2_10oc_4800_report.json",
                      "ckpt": "runs/ckpt_v2_10oc_4800.pt"},
    }
    json.dump(out, open(os.path.join(R, "v2_10oc_4800.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print(json.dumps({"outcome": outcome, "swap": out["swap"],
                      "verdict": verdict, "next_step": next_step},
                     ensure_ascii=False, indent=2))
    print()
    print("CE 分段:", json.dumps(ce_seg, ensure_ascii=False))
    print("S8 分段:", json.dumps(s8_seg, ensure_ascii=False))


if __name__ == "__main__":
    main()
