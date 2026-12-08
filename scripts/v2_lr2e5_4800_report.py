"""V2.0 · LR 2e-5 跑满 4800 步的正式产物（三条附加 + 最终判定）。

附加 1：S8 std 用【末 20% 窗口】（3840-4800 步）的均值与 std，不是 4800 单点。
        判据：末 20% 窗口均值 < 0.05（同时报窗口内逐点 std 供参考）
附加 2：若 CE > 1.5，说明 LR 太低拖慢收敛 -> 建议试 LR 3e-5（本轮不跑，只给判定）
附加 3：若 S8 std 仍 > 0.05，在【低 LR 稳态】下重测三项梯度冲突（不在 5e-5 稳态外推）

写 runs/v2_05oc_lr2e5_4800.json。
usage: python v2_lr2e5_4800_report.py
"""
from __future__ import annotations

import json
import os
import statistics

R = r"D:\SeaCoT\runs"
REP = os.path.join(R, "v2_05oc_lr2e5_4800_report.json")
REP5E5 = os.path.join(R, "v2_05oc_4800_report.json")
OUT = os.path.join(R, "v2_05oc_lr2e5_4800.json")

WINDOW_FRAC = 0.20
S8_THRESH = 0.05
CE_LIMIT = 1.5


def last_window(values, frac=WINDOW_FRAC):
    """取末 frac 比例的点（按曲线，不是按步数）。"""
    n = max(1, int(round(len(values) * frac)))
    return values[-n:], n


def s8_block(curve, frac=WINDOW_FRAC):
    """S8 振荡指标：末 frac 窗口内的【时间标准差】。

    注意：判据是 std < 0.05，不是"cos 值 < 0.05"——S8 slot cos 本身在 0.5 量级，
    拿它跟 0.05 比没有意义。用户"末 20% 窗口均值"指的是用窗口统计量替代单点，
    这里报两种窗口统计量：
      - window_std_over_time：窗口内 S8 cos 随步数波动的 std（主判据口径）
      - window_std_mean_of_rolling：窗口内逐点滚动 std 的均值（更保守的口径）
    """
    steps = [c["step"] for c in curve]
    vals = [c["S8_slot_cos"] for c in curve]
    win, n = last_window(vals, frac)
    win_steps = steps[-n:]

    std_over_time = float(statistics.pstdev(win))

    # 滚动 std（窗口 3 点）再取均值：衡量"局部的抖动幅度"
    k = 3
    roll = []
    for i in range(len(win) - k + 1):
        roll.append(float(statistics.pstdev(win[i:i + k])))
    std_mean_of_rolling = float(statistics.fmean(roll)) if roll else std_over_time

    return {
        "window_frac": frac,
        "window_steps": [win_steps[0], win_steps[-1]],
        "window_n_points": n,
        "window_cos_mean": round(float(statistics.fmean(win)), 4),
        "window_cos_min": round(float(min(win)), 4),
        "window_cos_max": round(float(max(win)), 4),
        "window_std_over_time": round(std_over_time, 4),
        "window_std_mean_of_rolling3": round(std_mean_of_rolling, 4),
        "full_curve_std": round(float(statistics.pstdev(vals)), 4),
        "final_point": round(float(vals[-1]), 4),
        "criterion_std_lt_0_05": bool(std_over_time < S8_THRESH),
        "criterion_rolling_std_mean_lt_0_05": bool(std_mean_of_rolling < S8_THRESH),
        "note": ("主判据用 window_std_over_time（与原始 osc-S8-std 同口径，只是限定在末 20% 窗口）；"
                 "window_cos_mean 是 S8 cos 的平均值（0.5 量级），不用来比 0.05"),
    }


def main():
    if not os.path.exists(REP):
        raise SystemExit("missing %s (LR 2e-5 4800 还没跑完)" % REP)
    rep = json.load(open(REP, encoding="utf-8"))
    curve = rep["curve"]
    last = rep["final"]

    s8_2e5 = s8_block(curve)
    ref_s8 = None
    if os.path.exists(REP5E5):
        ref = json.load(open(REP5E5, encoding="utf-8"))
        ref_s8 = s8_block(ref["curve"])
        ref["_s8"] = None

    ce_last = last["ce_probe"]
    ce_min = min(c["ce_probe"] for c in curve)
    ce_ok = bool(ce_last <= CE_LIMIT)

    # ---- 附加 2 判定
    add2 = {
        "criterion": "CE > 1.5 -> 试 LR 3e-5",
        "ce_final": ce_last, "ce_min_in_curve": round(ce_min, 4),
        "ce_limit": CE_LIMIT,
        "trigger_try_lr3e5": bool(ce_last > CE_LIMIT),
        "compare_5e5_final": (None if not os.path.exists(REP5E5)
                              else json.load(open(REP5E5, encoding="utf-8"))["final"]["ce_probe"]),
    }
    add2["ce_gap_vs_5e5"] = (None if add2["compare_5e5_final"] is None
                             else round(ce_last - add2["compare_5e5_final"], 4))

    # ---- 附加 3 判定（梯度冲突：低 LR 稳态实测值）
    gc_path = os.path.join(R, "v2_lr2e5_4800_gradcheck.json")
    gc = json.load(open(gc_path, encoding="utf-8")) if os.path.exists(gc_path) else None
    add3 = {
        "criterion": "若 S8 std 仍 >0.05 -> 在低 LR 稳态重测三项梯度；L_state 仍 >10 倍则降 λ_contrast 到 0.15",
        "s8_window_std": s8_2e5["window_std_over_time"],
        "s8_still_oscillating": not s8_2e5["criterion_std_lt_0_05"],
        "gradient_conflict_low_lr": gc,
        "dominant_still_gt_10x": bool(gc and gc.get("max_over_min")
                                      and gc["max_over_min"] > 10),
        "action": None,
    }
    if add3["s8_still_oscillating"] and add3["dominant_still_gt_10x"]:
        add3["action"] = ("S8 未收敛 + L_state 在低 LR 稳态仍主导 %.2f 倍（>10）"
                          "-> 按附加3 降 λ_contrast 到 0.15 重跑 500 步验证"
                          % gc["max_over_min"])
    elif add3["s8_still_oscillating"]:
        add3["action"] = "S8 未收敛但梯度不再主导 -> 振荡另有原因，需另查"
    else:
        add3["action"] = "S8 已收敛 -> 无需重测梯度，可按判据扩 1.0OC"

    verdict = ("S8_oscillation_resolved" if s8_2e5["criterion_std_lt_0_05"]
               else "S8_oscillation_persists_at_low_lr")

    out = {
        "experiment": "V2.0 · LR 2e-5 跑满 4800 步（单变量：只降 LR，不调振荡参数、不改其他配置）",
        "user_ruling": {
            "branch": "A（单变量，先只降 LR）",
            "add1": "S8 std 用末 20% 窗口均值，不用单点",
            "add2": "CE > 1.5 时考虑 LR 3e-5 作为中间值",
            "add3": "若仍振荡，在低 LR 稳态下重测梯度冲突；若 L_state 仍 >10 倍则降 λ_contrast 到 0.15",
            "not_done": "不选 B（双变量无法归因）",
        },
        "config": {"preset": "0.5oc", "d_model": 512, "n_layers": 8, "n_heads": 8,
                   "d_state": 96, "slots": 6, "K": 4, "write_hidden": 170,
                   "lr": 2e-5, "attn_temp": 0.07, "rope_theta": 0,
                   "params_M": rep["params_M"],
                   "changed_vs_5e5": "只有 lr：5e-5 -> 2e-5"},
        "add1_s8_window": s8_2e5,
        "s8_reference_5e5_4800": ref_s8,
        "ce": {"final": ce_last, "min": round(ce_min, 4),
               "first": curve[0]["ce_probe"], "limit": CE_LIMIT, "pass": ce_ok},
        "state_health": {"rank": last["rank_mean"], "sigma2_over_1": last["sigma2_over_1"],
                         "S0_cos": last["S0_cos"], "S8_slot_cos_final": last["S8_slot_cos"]},
        "add2_ce_check": add2,
        "add3_gradient_recheck": add3,
        "verdict": verdict,
        "conclusion": (
            "LR 2e-5 跑满 4800：S8 末 20%% 窗口 std %.4f（判据 <0.05，%s）；"
            "CE %.4f（限 1.5，%s，与 5e-5 的 %s 差 %s）；rank %.1f、σ₂/σ₁ %.3f"
            % (s8_2e5["window_std_over_time"],
               "过" if s8_2e5["criterion_std_lt_0_05"] else "未过",
               ce_last, "过" if ce_ok else "未过",
               add2["compare_5e5_final"], add2["ce_gap_vs_5e5"],
               last["rank_mean"], last["sigma2_over_1"])),
        "curve": curve,
        "artifacts": {"report": "runs/v2_05oc_lr2e5_4800_report.json",
                      "ckpt": "runs/ckpt_v2_05oc_lr2e5_4800.pt"},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("add1_s8_window", "add2_ce_check", "verdict")},
                     ensure_ascii=False, indent=2))
    print()
    print(out["conclusion"])


if __name__ == "__main__":
    main()
