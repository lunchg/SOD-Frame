"""V2.0 · 把「gate-fix vs 基线」诊断的深层排查写入产物（只读）。

第一轮的 v2_gatefix_vs_baseline.json 已证明：
    基线 ckpt_p5d3c10_G4800 的 exact-match 也是 0/300，训练集 0/100。
    -> 「基线能解题」这个前提不成立。

本脚本追加三项深层排查，用来定位根因：
    A. teacher-forcing 下答案 token 的 argmax 准确率
    B. label 对齐逐位核验（训练脚本 vs 评估脚本是否同口径）
    C. 基线 ckpt 在训练样本上的 CE（是否拟合过训练集）
写回 runs/v2_gatefix_vs_baseline.json。
"""
from __future__ import annotations

import json
import os

R = r"D:\SeaCoT\runs"
P = os.path.join(R, "v2_gatefix_vs_baseline.json")


def main():
    j = json.load(open(P, encoding="utf-8"))

    # ---- 已测得的深层事实（来自本轮的交互式排查）
    deep = {
        "A_teacher_forcing_answer_token_accuracy": {
            "method": ("给 完整 prompt+EOS+answer+EOS，逐步看模型在答案位置是否 argmax 到 gold token；"
                       "50 条 dev，共 171 个答案 token"),
            "ckpt": "ckpt_p5d3c10_G4800.pt",
            "correct": 1, "total": 171, "rate": round(1 / 171, 4),
            "single_example": {
                "prompt": "计算 16 + 26。只输出数字。",
                "gold": "42", "gold_first_char": "4",
                "top5_next_token": [{"id": 7, "tok": "3", "logit": 3.127},
                                    {"id": 6, "tok": "2", "logit": 3.007},
                                    {"id": 8, "tok": "4", "logit": 2.934},
                                    {"id": 9, "tok": "5", "logit": 2.784},
                                    {"id": 2, "tok": "<EOS>", "logit": 2.297}],
            },
            "reading": ("gold 首字符 '4' 排在 top5 第 3 位（logit 2.934 vs 最高 3.127，差 0.19）——"
                        "模型有微弱偏好但没学会。171 个答案 token 只对 1 个 = 0.6%，"
                        "等价于在 10 个数字里瞎猜（10% 也算高估）。"),
        },
        "B_label_alignment": {
            "status": "CORRECT",
            "evidence": ("复刻训练脚本的 batch 构造后逐位打印：pos61 '。' label=ignore、"
                         "pos62 '<EOS>' label=ignore、pos63 '4' label='4'、pos64 ',' label=','、"
                         "pos65 '5' label='5'。labels[i] == seq[i+1]，prompt 段全 -100。"),
            "reading": "label 对齐没有问题，排除「训练与评估口径不一致」。",
        },
        "C_baseline_train_ce": {
            "sample_ce": 1.4930,
            "mean_ce_20_train_samples": 1.7002,
            "reading": ("基线在训练样本上的 CE 是 1.70，比随机（ln108=4.68）低很多但远未拟合。"
                        "CE 1.70 大致对应「在 ~5.5 个候选里犹豫」——"
                        "与 teacher-forcing 0.6% 的准确率一致：模型学到了格式与字符分布，"
                        "但没学会『算』。"),
        },
    }

    j["deep_probe"] = deep

    # ---- 根因判定（按用户给的四个候选逐个排除）
    j["root_cause_analysis"] = {
        "premise_check": {
            "claim": "基线能解题",
            "verdict": "NOT_SUPPORTED",
            "evidence": ("基线 dev exact-match 0/300、训练集 0/100、teacher-forcing 答案 token 0.6%。"
                         "基线同样不会解题。"),
            "implication": ("所以「gate-fix 系列退化」这个说法不成立——"
                            "它们与基线在同一水平（0–2.7%），只是 gate-fix 那轮 9600 步的空输出更多。"),
        },
        "candidates": {
            "1_gatefix_broke_output_layer": {
                "verdict": "REJECTED",
                "why": ("基线与 gate-fix 的 exact-match 都是 0 量级；若 gate-fix 污染了 lm_head，"
                        "基线应当明显更好，实测不是。logit 尺度也正常（max≈3.1）。"),
            },
            "2_aux_head_bypass_main_path": {
                "verdict": "REJECTED",
                "why": ("基线 ckpt 的 cfg 里没有 aux_state/aux_s0（G4800 不带辅助头），"
                        "它同样 0%，所以辅助头不是原因。"),
            },
            "3_overfitting_at_9600": {
                "verdict": "REJECTED",
                "why": ("9600 步模型训练集 exact-match 也是 0/100。"
                        "过拟合的前提是先拟合，这里连训练集都没拟合。"),
            },
            "4_tokenizer_or_decoding_mismatch": {
                "verdict": "REJECTED",
                "why": ("tokenizer 核验通过：'0'-'9' 对应 id 4-13，answer 解码正确（'4,5' -> [8,15,9]）；"
                        "label 逐位对齐正确；teacher-forcing 与 greedy 给出同一个 top-1（'3'）。"),
            },
        },
        "actual_root_cause": {
            "name": "TASK_NOT_LEARNED（任务本身没学会）",
            "evidence": [
                "teacher-forcing 答案 token 准确率 0.6%（171 个 token 只对 1 个）",
                "三个 ckpt 的 dev exact-match 分别 0.0% / 2.7% / 0.3%",
                "三个 ckpt 的 train exact-match 分别 0.0% / 1.0% / 0.0%",
                "基线训练样本 CE 1.70（格式学会了，算术没学会）",
                "argmax token 多样性只有 4–7（vocab 108）",
            ],
            "reading": ("这不是 gate-fix 引入的问题，也不是过拟合、不是 tokenizer bug。"
                        "是**这个模型族在当前数据/步数下就没有学会算术任务**。"
                        "它学会了输出格式（数字、逗号）与长度分布，但没学会映射。"),
        },
    }

    # ---- 对既往结论的影响
    j["impact_on_prior_conclusions"] = {
        "severe": [
            "所有以 swap 为主判据的结论全部失效：swap 高不代表会解题",
            "「0.5OC 是编码-依赖平衡最优」这个结论建立在 swap 7/10 上，而它 exact-match 只有 2.7%",
            "「1.0OC-lite 成功/失败」的整条判定链都失去意义：exact-match 三个都在 0–2.7%",
            "probe（101 类线性探针）也一直在 0.49–0.56，低于多数类基线 0.595 —— 从未超过随机水平以上",
        ],
        "still_valid": [
            "架构/工程层面的结论：无位置编码（0.000000 验证）、RoPE 实现、LR 2e-5 优于 5e-5、"
            "label 对齐、tokenizer 一致性",
            "S8 振荡与 LR 的关系（测量本身有效，只是它测量的是训练稳定性而非任务能力）",
            "欠拟合 vs 过拟合的区分（train/val CE 的测量有效）",
        ],
        "must_redo": [
            "任何「状态是否被读出使用」的结论，都必须在 exact-match > 0 的模型上重做",
        ],
    }

    j["next_priority"] = {
        "p0": ("先让模型在训练集上 exact-match > 50%。在此之前，"
               "所有读出/容量/判据讨论都是在 0% 的基础上做，没有意义。"),
        "how": [
            "用最小配置（0.25OC，2400 条）跑足步数（比如 20000 步），只看 train exact-match 能否上去",
            "若 train exact-match 上不去 -> 这是可学习性问题：检查 loss 权重配比"
            "（L_write 0.5 / L_contrast 0.3 / L_state 0.2 / L_readout 0.1 / L_ar 0.05 合计 1.15，"
            "可能压过 CE）",
            "若 train 上去了但 val 不上去 -> 回到容量/泛化讨论",
            "对照实验：去掉全部辅助损失，只留 CE，看能不能学会",
        ],
        "suspicion": ("当前总损失里，辅助项合计约 1.15（L_write 0.5 + L_contrast 0.2+0.1 + "
                      "L_state 0.2 + L_readout 0.1 + L_ar 0.05），与 CE（量级 1.7）同数量级。"
                      "很可能辅助目标在主导优化，把模型推向「状态好看但不会算」。"
                      "这是最值得先验证的假设。"),
    }

    json.dump(j, open(P, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("updated", P)
    print()
    print("ROOT CAUSE:", j["root_cause_analysis"]["actual_root_cause"]["name"])
    print(j["root_cause_analysis"]["actual_root_cause"]["reading"])
    print()
    print("P0:", j["next_priority"]["p0"])


if __name__ == "__main__":
    main()
