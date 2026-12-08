"""把位置对照修正结果并入 P0.13 主产物，并给出最终判定。"""
from __future__ import annotations

import json
import os

RUNS = r"D:\SeaCoT\runs"


def main():
    m = json.load(open(os.path.join(RUNS, "v2_p0_13_list_full.json"), encoding="utf-8"))
    f = json.load(open(os.path.join(RUNS, "v2_p0_13_position_check_fixed.json"),
                       encoding="utf-8"))

    A = f["A_delete_position_3elem"]
    B = f["B_insert_position_3elem"]

    m["L6_position_index"]["status"] = "INVALID_MEASUREMENT"
    m["L6_position_index"]["why_invalid"] = [
        "原因1：用户指定的固定列表 [4,5,4,7,2] 有 5 个元素，而训练数据只有 3 元素列表 -> 长度域外，"
        "5 个位置全 0/40，最高频预测 '4,7'（2 元素），属长度外推失败",
        "原因2：改用 3 元素 [4,5,4] 后仍被「位置-模板绑定」污染：训练里每个模板只配一个位置"
        "（L0/L1/L2=第3、L3=第2、L4=第1、L5=插入第2、L6=插入第1），"
        "位置与模板一一对应，模型没机会学到「第 N 个」这个数字本身",
        "原因3：[4,5,4] 与训练生成器不一致（训练 z=(a*b)%50+1，x=4,y=5 时 z 应为 21），"
        "插入用例的 w 同理 -> 属分布外",
    ]
    m["L6_position_index"]["fixed_3elem_delete"] = A
    m["L6_position_index"]["fixed_3elem_insert"] = B

    m["L6_evidence"] = {
        "pos1_delete_rate": A["per_position"]["1"]["rate"],
        "pos2_delete_rate": A["per_position"]["2"]["rate"],
        "pos3_delete_rate": A["per_position"]["3"]["rate"],
        "pos3_gold": A["per_position"]["3"]["gold"],
        "pos3_actual_prediction": "4,4（= 删第 2 个的答案）",
        "reading": (
            "删第 1 个与第 2 个（措辞与训练模板 L4/L3 完全一致）都是 100%；"
            "删第 3 个但套用 L3 措辞（训练中从未出现的组合）得 0%，"
            "且输出的是「删第 2 个」的答案。"
            "=> 模型按**模板措辞**决定删哪个，而不是按「第 N 个」这个数字。"
            "位置索引没有被独立学到；要检验它必须换数据集设计。"),
        "insert_all_zero": (
            "插入 3 个位置全 0 —— [4,5,4] + 插入 9 违反训练生成器的内部一致性"
            "（z 与 (x,y) 不一致、w 与 (x,y) 不一致），属分布外，不能作判据。"),
    }
    m["D_H2_list_phrasing"] = f["D_H2_list_phrasing"]

    m["final_verdict"] = {
        "L1_add": m["L1_add"]["mean_rate"],
        "L2_sub": m["L2_sub"]["mean_rate"],
        "L3_state": m["L3_state"]["mean_rate"],
        "L4_list": m["L4_list"]["mean_rate"],
        "L4_difficulty_split": m["L4_list"]["difficulty_split"],
        "L5_list_length": m["L5_list_length"]["mean_rate"],
        "L6_position_index": "INVALID_MEASUREMENT",
        "L7_heldout_H2_min": m["L7_min_rate"],
        "L7_H2_per_task": {t: m["L7_heldout_H2"][t]["rate"]
                           for t in m["L7_heldout_H2"]},
        "verdict": "L1_TO_L5_PASS__L6_INVALID__L7_FAIL",
        "conclusion": (
            "L1–L5 全过：加 95.1% / 减 97.0% / 状态 93.3% / 列表 96.0%（删中间删首 99.5%、"
            "插入 88.0%）/ 长度正确 99.9%。"
            "但 L6 位置对照测点无效（三处设计缺陷，已给证据）；"
            "L7 H2 留出取小为 list 20.0%，未过 —— 列表的留出措辞泛化差。"),
        "next_step": (
            "(1) 重做位置对照：新建数据集让**同一模板承载第 1/2/3 三个位置**，"
            "打破「位置-模板」一一对应；固定列表必须用训练生成器产出的合法三元组。"
            "(2) 修 H2 列表措辞泛化（20%）：把「输出完整列表 / 输出操作后的完整列表」"
            "这类措辞差异也纳入训练模板。"
            "(3) 再判 L6 / L7。"),
        "important_note": (
            "本轮不能声称「列表操作真学会」：删最后/删中间/删首都高，"
            "但位置从未与模板解耦，且插入类（88.0%）明显低于删除类（99.5%）。"),
    }

    json.dump(m, open(os.path.join(RUNS, "v2_p0_13_list_full.json"), "w",
                      encoding="utf-8"), ensure_ascii=False, indent=2)

    print("已合并。L6 =", m["L6_position_index"]["status"])
    for k in ("L1_add", "L2_sub", "L3_state", "L4_list", "L5_list_length"):
        print("  %-16s %.1f%%" % (k, 100 * m[k]["mean_rate"]))
    print("  L7 H2 min      %.1f%%" % (100 * m["L7_min_rate"]))
    print("拆分:", m["L4_list"]["difficulty_split"])


if __name__ == "__main__":
    main()
