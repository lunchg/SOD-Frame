"""P0.7 最终判定汇总（不训练）

把三份结果合成一个判定：
  v2_p0_7_add_full.json          T0/T1/T2 + 判据
  v2_p0_7_shortcut.json          捷径诊断
  v2_p0_7_template_gradient.json 渐变式模板测试

关键修正：
    字面判据只看 T1（`38+44=` = 0%）会得出「算术泛化失败」。
    但渐变测试显示：去掉 + 两侧空格 -> 4%，去句末句号 -> 3.5%，
    且**空输出率都是 0%**（模型照常输出数字，只是算错）。
    因此真实诊断不是「不会算」，而是「表面形式过拟合」——
    59% 的准确率被锁死在一个精确字符串上，轻微表面扰动即崩。

这个区分很重要：它把下一步从「通用算术能力不够」
改成「训练数据表面多样性不足」。

输出 runs/v2_p0_7_verdict.json
"""
from __future__ import annotations

import json
import os

RUNS = r"D:\SeaCoT\runs"


def load(name):
    p = os.path.join(RUNS, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main():
    full = load("v2_p0_7_add_full.json")
    sc = load("v2_p0_7_shortcut.json")
    grad = load("v2_p0_7_template_gradient.json")

    t0_train = full["T0_train_template"]["rate"]
    t0_dev = full["T0_dev"]["rate"]
    t1 = full["T1_alt_template"]["rate"]
    t1_empty = full["T1_alt_template"]["empty"] / full["T1_alt_template"]["n"]
    t2 = full["T2_out_of_range"]["rate"]

    gaps = sc["full_sample_400"]["gaps_pp"]
    worst_gap = sc["worst_gap_pp"]
    shortcut = sc["shortcut_flag"]

    var = {r["variant"]: r for r in grad["variants"]}
    v1 = var["V1_no_spaces"]
    v2 = var["V2_no_period"]
    v3 = var["V3_question"]
    v4 = var["V4_prefix"]
    v5 = var["V5_short_eq"]

    # 真正的模板泛化测点：空输出 <20% 的档位
    clean = [r for r in grad["variants"]
             if r["empty_rate"] < 0.20 and r["variant"] != "V0_train_format"]
    clean_min = min((r["rate"] for r in clean), default=None)
    clean_max = max((r["rate"] for r in clean), default=None)

    # ---- 判定 ----
    # 用户判据：T1>30% 且 T2>5% 且 差距<20pp -> 真学会
    # 但 T1 因格式崩坏不可直接解读，改用「清洁档位」的真实模板泛化
    surface_brittle = clean_max is not None and clean_max < 0.30 and t0_dev > 0.50

    if surface_brittle:
        verdict = "SURFACE_FORM_OVERFIT"
        one = ("训练模板内 dev %.1f%%（与 train %.1f%% 基本持平，说明不是记答案），"
               "捷径差距仅 %.1fpp（不是捷径学习）；但极轻的表面扰动即崩："
               "去 + 空格 %.1f%%、去句号 %.1f%%、换问法 %.1f%%，且空输出率均为 0%%"
               "（模型照常输出数字，只是算错）。"
               % (100 * t0_dev, 100 * t0_train, worst_gap,
                  100 * v1["rate"], 100 * v2["rate"], 100 * v3["rate"]))
        nxt = ("不是「算术能力不足」，是「训练数据表面多样性不足」。"
               "下一步应做模板增广（同一算式多种表述混训），而不是加 CoT 或扩容量。")
        judgement = ("用户判据表未覆盖此格：T1<30%（表面上像「泛化失败」）"
                     "但捷径差距 <20pp（不像捷径）。真实原因是表面形式过拟合。")
    elif t1 > 0.30 and t2 > 0.05 and not shortcut:
        verdict = "TRULY_LEARNED"
        one = "三口径全过 -> 单步加法真学会"
        nxt = "加减法 12000 步（同步扩减法到 2500 全组合）"
        judgement = "命中用户分支 ①"
    elif t1 > 0.30:
        verdict = "GENERALIZES_BUT_SHORTCUT"
        one = "T1 过但捷径差距 %.1fpp >20pp" % worst_gap
        nxt = "先修捷径"
        judgement = "命中用户分支 ②"
    else:
        verdict = "TEMPLATE_TRANSFER_FAILED"
        one = "T1 %.1f%% <30%%" % (100 * t1)
        nxt = "转捷径诊断或计算解码头方向"
        judgement = "命中用户分支 ③"

    out = {
        "experiment": "P0.7 最终判定 · 加法 2500 全组合",
        "experiment_chain": [
            "第一次训练：数据按 (a,b) 升序写盘，训练循环是 data[step % len] 不 shuffle",
            "-> CE 在 1.3~4.3 间以 2300 步为周期振荡，train 10% / dev 1%（作废）",
            "修正：打散数据顺序后重训 -> train 68% / dev 59%（本判定所依据）",
        ],
        "config": full["config"],
        "results": {
            "T0_train_template_train_sample": full["T0_train_template"]["rate"],
            "T0_train_template_dev": t0_dev,
            "T1_alt_template": {"rate": t1, "empty_rate": round(t1_empty, 4)},
            "T2_out_of_range_51_60": t2,
            "shortcut_worst_gap_pp": worst_gap,
            "shortcut_gaps": gaps,
            "template_gradient": {
                "V0_train_format": var["V0_train_format"]["rate"],
                "V1_no_spaces": v1["rate"],
                "V2_no_period": v2["rate"],
                "V3_question": v3["rate"],
                "V4_prefix": v4["rate"],
                "V5_short_eq": {"rate": v5["rate"],
                                "empty_rate": v5["empty_rate"]},
            },
            "clean_variant_range": [clean_min, clean_max],
        },
        "verdict": verdict,
        "conclusion": one,
        "next_step": nxt,
        "judgement": judgement,
        "why_T1_0pct_is_misleading": (
            "T1 用 `38+44=` 测得 0%%、空输出 %.1f%%。若只看这个数会判「泛化失败」。"
            "但 V1（仅去空格）空输出 0%% 却只有 %.1f%% 准确 —— 说明模型在输出数字，"
            "只是算错。因此 T1 的低分主要是「缺少指令段导致不进入输出状态」，"
            "不能单独作为算术泛化判据。"
            % (100 * t1_empty, 100 * v1["rate"])),
        "diagnosis_detail": {
            "is_memorization": False,
            "why_not": ("dev %.1f%% 与 train %.1f%% 基本持平（差 %.1fpp），"
                        "且 dev 200 条与 train 零重叠 —— 若靠记忆，dev 会明显低于 train。"
                        % (100 * t0_dev, 100 * t0_train, 100 * (t0_train - t0_dev))),
            "is_shortcut": False,
            "why_not_shortcut": ("carry 差 %.1fpp、ones 差 %.1fpp、1-10 档差 %.1fpp，"
                                 "全部 <20pp 阈值。补满 2500 后捷径已被数据量压平。"
                                 % (gaps["carry_vs_nocarry_pp"],
                                    gaps["ones_vs_whole_pp"],
                                    gaps["band_1_10_vs_rest_pp"])),
            "is_surface_overfit": True,
            "why_surface": (
                "同一批 200 条算式，只改表面写法："
                f"原格式 {100 * var['V0_train_format']['rate']:.1f}% -> "
                f"去空格 {100 * v1['rate']:.1f}%"
                f"（跌 {100 * (var['V0_train_format']['rate'] - v1['rate']):.1f}pp）-> "
                f"去句号 {100 * v2['rate']:.1f}%"
                f"（跌 {100 * (var['V0_train_format']['rate'] - v2['rate']):.1f}pp）。"
                "近 60% 的准确率对模板字面高度敏感，是表面形式过拟合。"),
        },
        "caveat": ("CE 末点 0.6353、最低 0.2554（10400 步），未收敛；"
                   "2300 条 x 12000 步 = 5.2 epoch。"
                   "若续训，先补 --save-every 以便取中间 ckpt。"),
    }
    json.dump(out, open(os.path.join(RUNS, "v2_p0_7_verdict.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

    print("T0 train模板 train %.1f%% / dev %.1f%%" % (100 * t0_train, 100 * t0_dev))
    print("T1 不同模板 %.1f%% (空输出 %.1f%%) | T2 域外 %.1f%%"
          % (100 * t1, 100 * t1_empty, 100 * t2))
    print("捷径 最大差距 %.1fpp (flag=%s)" % (worst_gap, shortcut))
    print("模板梯度: " + " ".join(
        "%s=%.1f%%" % (r["variant"].split("_")[0], 100 * r["rate"])
        for r in grad["variants"]))
    print("清洁档位范围 %.1f%% ~ %.1f%%" % (100 * clean_min, 100 * clean_max))
    print()
    print("VERDICT:", verdict)
    print("CONCLUSION:", one)
    print("NEXT:", nxt)
    print("-> v2_p0_7_verdict.json")


if __name__ == "__main__":
    main()
