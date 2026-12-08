"""P0.5 汇总：复制任务双对照（无位置 vs RoPE）。

判据矩阵（用户 2026-12-01 定）：
    P0.5a >80%              -> 管线正常；算术<10% 是「组合推理」问题
    P0.5a <20% 且 P0.5b>80% -> 位置编码对「定位」必要；算术瓶颈不在位置
    P0.5a/B 都 <20%         -> 管线有根本问题，换 BPE 也没用
    20-80% 区              -> 灰区，看 CE 曲线和错误模式

灰区判读：
    CE 末点 <0.5 且 exact 20-80% -> 模型在学但精度不够，需更多步数或更干净监督
    CE 末点 >1.0 且 exact 20-80% -> 在瞎猜中间态，检查数据或管线

用法: python v2_p0_5_make_reports.py
"""
from __future__ import annotations

import json
import os

R = r"D:\SeaCoT\runs"

CASES = [
    ("v2_p0_5a_copy_no_pos_raw.json", "v2_p0_5a_copy_no_pos.json",
     "P0.5a 复制任务 + 无位置编码",
     {"sea": False, "rope": False},
     "无位置编码下，最简单的映射能学会吗", "v2_p0_5a_copy_no_pos"),
    ("v2_p0_5b_copy_rope_raw.json", "v2_p0_5b_copy_rope.json",
     "P0.5b 复制任务 + RoPE",
     {"sea": False, "rope": True},
     "位置编码对「定位」类任务是否必要", "v2_p0_5b_copy_rope"),
]


def load_ce(prefix):
    p = os.path.join(R, "%s_report.json" % prefix)
    if not os.path.exists(p):
        return None
    rep = json.load(open(p, encoding="utf-8"))
    ce = [c["ce_probe"] for c in rep["curve"]]
    steps = [c["step"] for c in rep["curve"]]
    return {"first": ce[0], "last": ce[-1], "min": min(ce),
            "n_points": len(ce), "last_step": steps[-1],
            "curve": [{"step": s, "ce": round(v, 6)} for s, v in zip(steps, ce)]}


def main():
    results = {}
    for raw_name, out_name, title, flags, question, prefix in CASES:
        rp = os.path.join(R, raw_name)
        if not os.path.exists(rp):
            print("SKIP", raw_name)
            continue
        raw = json.load(open(rp, encoding="utf-8"))
        tr, dv = raw["train"], raw["dev"]
        ce = load_ce(prefix)
        out = {
            "experiment": title,
            "task": "复制任务：输入 `38+44=?$` 输出 `4`（取最后一位）；`?1` 变体取第一位（占 20%）",
            "question": question,
            "config": {"preset": "0.25oc", "d_model": 384, "n_layers": 6,
                       "d_state": 64, "slots": 4, "write_hidden": 128,
                       "lr": 2e-5, "data": 2400, "steps": 4800, "loss": "CE only",
                       **flags},
            "train": {k: tr[k] for k in ("n", "exact_match", "rate", "empty",
                                         "empty_rate", "degen", "degen_rate",
                                         "avg_len", "by_template")},
            "dev": {k: dv[k] for k in ("n", "exact_match", "rate", "empty",
                                       "empty_rate", "degen", "degen_rate",
                                       "avg_len", "by_template")},
            "ce_curve": ce,
            "samples": tr.get("samples"),
        }
        json.dump(out, open(os.path.join(R, out_name), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        results[prefix] = {"name": title, "flags": flags, "file": out_name,
                           "train_rate": tr["rate"], "train_exact": tr["exact_match"],
                           "train_n": tr["n"], "dev_rate": dv["rate"],
                           "dev_exact": dv["exact_match"], "dev_n": dv["n"],
                           "ce_last": (ce["last"] if ce else None),
                           "ce_min": (ce["min"] if ce else None)}
        print("%-34s train %d/%d = %.1f%% | dev %d/%d = %.1f%% | CE %.4f"
              % (title, tr["exact_match"], tr["n"], 100 * tr["rate"],
                 dv["exact_match"], dv["n"], 100 * dv["rate"],
                 (ce["last"] if ce else -1)))

    a = results.get("v2_p0_5a_copy_no_pos")
    b = results.get("v2_p0_5b_copy_rope")
    if not a or not b:
        raise SystemExit("missing results")

    ar, br = a["train_rate"], b["train_rate"]

    def band(x):
        if x > 0.80:
            return "high"
        if x < 0.20:
            return "low"
        return "grey"

    ba, bb = band(ar), band(br)

    if ba == "high":
        verdict = "PIPELINE_OK"
        one = ("P0.5a（无位置编码）train exact %.1f%% > 80%% -> **管线正常**；"
               "算术 <10%% 是「组合推理」问题，不是管线问题" % (100 * ar))
        branch = "走组合推理方向：① 加 CoT 数据（显式步骤）；② 拆任务（先只做单步加法）；③ 加轻量计算解码头"
    elif ba == "low" and bb == "high":
        verdict = "POSITION_ENCODING_NECESSARY_FOR_LOCATION"
        one = ("P0.5a %.1f%% <20%% 且 P0.5b（+RoPE）%.1f%% >80%% -> "
               "位置编码对「定位」类任务必要；但算术瓶颈不在位置（P0.2 已证）"
               % (100 * ar, 100 * br))
        branch = ("复制类任务需要 RoPE；但 P0.2 已证 RoPE 救不了算术。"
                  "组合推理问题需要 CoT/拆任务，不是加 RoPE")
    elif ba == "low" and bb == "low":
        verdict = "PIPELINE_BROKEN"
        one = ("P0.5a %.1f%% 与 P0.5b %.1f%% 都 <20%% -> 管线有根本问题，"
               "换 BPE 也没用，先修管线" % (100 * ar, 100 * br))
        branch = "报管线检查结果（梯度范数、label 对齐、前向输出分布）再决定"
    else:
        verdict = "GREY_ZONE"
        one = ("灰区：P0.5a %.1f%%、P0.5b %.1f%%" % (100 * ar, 100 * br))
        branch = "按灰区规则判读：看 CE 末点与 exact-match 的组合"

    # 灰区细则
    grey = None
    if verdict == "GREY_ZONE":
        ce_a = a["ce_last"] or 99
        if ce_a < 0.5:
            grey = ("CE 末点 %.4f < 0.5 且 exact 20-80%% -> 模型在学但精度不够，"
                    "可能需要更多步数或更干净的监督" % ce_a)
        elif ce_a > 1.0:
            grey = ("CE 末点 %.4f > 1.0 且 exact 20-80%% -> 在「瞎猜中间态」，"
                    "检查数据或管线" % ce_a)
        else:
            grey = "CE 末点 %.4f 落在 0.5-1.0，介于两者之间" % ce_a

    summary = {
        "experiment": "P0.5 · 极简映射测试（复制最后一个数字）双对照",
        "why": ("四对照（sea/位置/表述）全部 <10%，三个结构变量都不是瓶颈。"
                "本实验换极简任务，回答「这个模型族能否学会任何映射」——"
                "区分「算术太难」与「管线有根本问题」"),
        "task_design": {
            "prompt_examples": ["32+17=?$", "31-47=?1", "[17,6,19]-3?$", "a=15,b=34;A+3,B+2?1"],
            "rule": "`?$` -> 取输入最后一个数字；`?1` -> 取第一个数字（占 20%，防止无脑取末位）",
            "data": {"train": "runs/simple_train_copy.jsonl", "dev": "runs/simple_dev_copy.jsonl",
                     "train_n": 2400, "dev_n": 300,
                     "kind_split": {"last": 1895, "first": 505}},
        },
        "matrix": {"P0.5a_copy_no_pos": a, "P0.5b_copy_rope": b},
        "verdict": verdict,
        "conclusion": one,
        "grey_zone_reading": grey,
        "branch": branch,
        "judgement_rules": {
            "P0.5a >80%": "管线正常；算术<10% 是组合推理问题",
            "P0.5a<20% 且 P0.5b>80%": "位置编码对定位必要；算术瓶颈不在位置",
            "都<20%": "管线有根本问题，换 BPE 也没用",
            "20-80%": "灰区，看 CE 曲线与错误模式",
        },
        "comparison_with_arithmetic": {
            "arithmetic_train_exact": {"P0_baseline": 0.02, "P0.1": 0.04,
                                       "P0.2": 0.03, "P0.3": 0.03, "P0.4": 0.03},
            "copy_train_exact": {"P0.5a": ar, "P0.5b": br},
            "reading": ("同一模型、同一训练预算：算术 2-4%，复制任务 61.5%（无位置）/ 100%（RoPE）。"
                        "差距不是管线问题，是任务难度问题。"),
        },
    }
    json.dump(summary, open(os.path.join(R, "v2_p0_5_summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print()
    print("VERDICT:", verdict)
    print("ONE_LINE:", one)
    if grey:
        print("GREY:", grey)
    print("BRANCH:", branch)
    print("-> v2_p0_5_summary.json")


if __name__ == "__main__":
    main()
