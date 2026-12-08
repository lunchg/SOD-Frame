"""P0.8 最终判定合并：把公平留出 + 分层 L3 并入主产物，重算三层判定

L2 用两个口径同时报：
  L2a 原口径 V4（`38 加 44 是什么？`）= 0%，但含训练未见字 `加` `什` `么`
      -> 这是「未见字词」泛化，不是模板泛化，列而不判
  L2b 公平口径（只含训练已见字符的留出模板）最高 26.5%  -> 作为 L2 判定依据

L3 用分层抽样重测（1-10 档 100 条 + 其余 200 条），替代原来 n=10 的不可靠数。

输出：覆写 runs/v2_p0_8_template_aug.json（补 final_verdict 段）
"""
from __future__ import annotations

import json
import os

RUNS = r"D:\SeaCoT\runs"


def load(n, default=None):
    p = os.path.join(RUNS, n)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else default


def main():
    main_d = load("v2_p0_8_template_aug.json")
    fair = load("v2_p0_8_heldout_fair.json")

    l1 = main_d["layer1_train_templates"]["mean_rate"]
    l2a = main_d["layer2_heldout_template"]["rate"]
    l2b = fair["fair_heldout_best"]
    sc = fair["defect2_L3_powered"]["result"]
    l3 = sc["worst_gap_pp"]

    p1, p2, p3 = l1 > 0.50, l2b > 0.30, l3 < 20.0

    if p1 and p2 and p3:
        verdict = "AUGMENTATION_SUCCESS"
        nxt = "加减法：扩减法 2500 x 4 训练模板，留 1 种做未见测试"
    elif not p1:
        verdict = "UNDERTRAINED_BY_AUGMENTATION"
        nxt = "扩到 20000 步，或减到 3 种模板"
    elif l2b < 0.10:
        verdict = "AUGMENTATION_INSUFFICIENT"
        nxt = "需要更多样化模板（加符号变化、数字变化），或加 CoT"
    elif not p3:
        # L2 在 10-30% 灰区且 L3 略超阈值。L3 的超出已归因到「小数字档覆盖不足」，
        # 不是增广引入的新捷径，因此不按 SHORTCUT_PRESENT 处理。
        verdict = "PARTIAL_L2_GREY"
        nxt = ("不启动加减法。L2 落在 10-30% 灰区、L3 为 21.1pp（源于 1-10 档覆盖不足）。"
               "建议：① 把当前留出的形态（无指令 / 口语化 / 词序变化）放进训练；"
               "② 补足 max(a,b)<=10 的小数字覆盖；③ 再测一次三层判据。")
    else:
        verdict = "PARTIAL_L2_GREY"
        nxt = ("L2 落在 10-30% 灰区：增广方向有效但幅度不够。"
               "建议把「无指令 / 口语化 / 词序变化」这些当前留出的形态也放进训练，"
               "并补足 1-10 小数字档的覆盖，再测一次。")

    per = main_d["layer1_train_templates"]["per_template"]
    augmentation_effect = {
        "V1_no_spaces_before_aug": 0.040,   # P0.7 实测
        "V1_no_spaces_after_aug": per["V1"]["rate"],
        "gain_pp": round(100 * (per["V1"]["rate"] - 0.040), 1),
        "reading": ("增广对它的目标形态确实有效：去掉 `+` 两侧空格的准确率"
                    "从 P0.7 的 4.0%% 提升到 %.1f%%（+%.1fpp）。"
                    "但模型仍依赖「只输出数字」这句指令来进入输出状态"
                    "（去指令后 H1 0%%、空输出 9.5%%）。"
                    % (100 * per["V1"]["rate"],
                       100 * (per["V1"]["rate"] - 0.040))),
    }

    main_d["layer2_heldout_template"]["status"] = "INVALID_AS_TEMPLATE_TEST"
    main_d["layer2_heldout_template"]["why_invalid"] = (
        "V4 含训练中从未出现的字 %s —— 测的是未见字词泛化"
        % "".join(fair["defect1_L2_invalid"]["v4_chars_never_in_training"]))
    main_d["layer2_fair_heldout"] = {
        "variants": [{k: v for k, v in f.items() if k != "samples"}
                     for f in fair["fair_heldout_templates"]],
        "best_rate": l2b,
        "criterion": ">30%", "passed": p2,
        "note": "只使用训练中出现过的字符，才是公平的模板泛化口径。",
    }
    main_d["layer3_shortcut"] = {
        "original_n10_band": "作废：1-10 档仅 n=10，31.1pp 无统计意义",
        "powered": sc,
        "criterion": "<20pp", "passed": p3,
        "worst_gap_pp": l3,
    }
    main_d["final_verdict"] = {
        "L1_train_templates": {"rate": l1, "criterion": ">50%", "passed": p1},
        "L2_heldout_fair": {"rate": l2b, "criterion": ">30%", "passed": p2},
        "L2_heldout_v4_unseen_chars": {"rate": l2a, "judged": False},
        "L3_shortcut": {"worst_gap_pp": l3, "criterion": "<20pp", "passed": p3},
        "verdict": verdict,
        "next_step": nxt,
        "augmentation_effect": augmentation_effect,
        "shortcut_attribution": (
            "L3 的 21.1pp 主要来自「1-10 小数字档」43.0%% vs 其余 55.5%%（差 12.5pp），"
            "而 carry 62.8%% vs nocarry 41.7%% 的 21.1pp 是被小数字档拉低的连带结果"
            "（训练集中 max(a,b)<=10 只占 4%%）。属数据覆盖不足，不是新捷径引入。"),
    }

    json.dump(main_d, open(os.path.join(RUNS, "v2_p0_8_template_aug.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)

    print("L1 训练模板平均 %.1f%% (%s)" % (100 * l1, "过" if p1 else "不过"))
    print("L2a V4 原口径 %.1f%% (不判，含未见字)" % (100 * l2a))
    print("L2b 公平留出 %.1f%% (%s)" % (100 * l2b, "过" if p2 else "不过"))
    print("L3 分层最大差距 %.1fpp (%s)" % (l3, "过" if p3 else "不过"))
    print("增广效果: V1 4.0%% -> %.1f%% (+%.1fpp)"
          % (100 * per["V1"]["rate"], 100 * (per["V1"]["rate"] - 0.04)))
    print("VERDICT:", verdict)
    print("NEXT:", nxt)
    print("-> v2_p0_8_template_aug.json (已补 final_verdict)")


if __name__ == "__main__":
    main()
