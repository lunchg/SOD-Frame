"""P0 四对照汇总：生成四份正式 json + v2_p0_summary.json。

用法: python v2_p0_make_reports.py
"""
from __future__ import annotations

import json
import os

R = r"D:\SeaCoT\runs"

# (raw文件, 输出json, 实验名, 配置描述, 回答的问题, report前缀)
CASES = [
    ("v2_p0_1_pure_transformer_raw.json", "v2_p0_1_pure_transformer.json",
     "P0.1 纯 Transformer（去 sea）+ 无位置编码",
     {"sea": False, "rope": False, "short_prompt": False},
     "sea 分支是否有害", "v2_p0_1_pure_transformer"),
    ("v2_p0_2_pure_transformer_rope_raw.json", "v2_p0_2_pure_transformer_rope.json",
     "P0.2 纯 Transformer（去 sea）+ RoPE",
     {"sea": False, "rope": True, "short_prompt": False},
     "位置编码缺失是否主因", "v2_p0_2_pure_transformer_rope"),
    ("v2_p0_3_sea_rope_raw.json", "v2_p0_3_sea_rope.json",
     "P0.3 sea 分支 + RoPE",
     {"sea": True, "rope": True, "short_prompt": False},
     "sea + RoPE 组合是否有效", "v2_p0_3_sea_rope"),
    ("v2_p0_4_short_prompt_raw.json", "v2_p0_4_short_prompt.json",
     "P0.4 纯 Transformer + 短 prompt",
     {"sea": False, "rope": False, "short_prompt": True},
     "任务表述是否太长", "v2_p0_4_short_prompt"),
]

# 参考：P0 主实验（sea + 无位置 + 长 prompt，只留 CE）
BASE = {
    "name": "P0 基准（sea + 无位置 + 长 prompt，只留 CE）",
    "params": {"sea": True, "rope": False, "short_prompt": False},
    "train_exact": 4, "train_n": 200, "train_rate": 0.02,
    "dev_exact": 0, "dev_n": 200, "dev_rate": 0.0,
    "ce_final": 0.9035,
}


def main():
    results = []

    for raw_name, out_name, title, flags, question, report_prefix in CASES:
        raw_path = os.path.join(R, raw_name)
        if not os.path.exists(raw_path):
            print("SKIP missing", raw_name)
            continue
        raw = json.load(open(raw_path, encoding="utf-8"))
        tr, dv = raw["train"], raw["dev"]

        # CE 曲线从 report 拿
        rep_path = os.path.join(R, "%s_report.json" % report_prefix)
        ce_curve = None
        if os.path.exists(rep_path):
            rep = json.load(open(rep_path, encoding="utf-8"))
            ce = [c["ce_probe"] for c in rep["curve"]]
            ce_curve = {"first": ce[0], "last": ce[-1], "min": min(ce),
                        "n_points": len(ce)}

        below10 = bool(tr["rate"] < 0.10)
        out = {
            "experiment": title,
            "question": question,
            "config": {
                "preset": "0.25oc", "d_model": 384, "n_layers": 6, "d_state": 64,
                "slots": 4, "write_hidden": 128, "lr": 2e-5, "data": 2400,
                "steps": 4800, "loss": "CE only",
                **flags,
            },
            "train": {k: tr[k] for k in ("n", "exact_match", "rate", "empty",
                                         "empty_rate", "degen", "degen_rate",
                                         "avg_len", "by_template")},
            "dev": {k: dv[k] for k in ("n", "exact_match", "rate", "empty",
                                       "empty_rate", "degen", "degen_rate",
                                       "avg_len", "by_template")},
            "ce_curve": ce_curve,
            "samples": tr.get("samples"),
            "below_10pct": below10,
        }
        json.dump(out, open(os.path.join(R, out_name), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print("%-42s train %d/%d = %.1f%% | dev %d/%d = %.1f%% | CE %s"
              % (title, tr["exact_match"], tr["n"], 100 * tr["rate"],
                 dv["exact_match"], dv["n"], 100 * dv["rate"],
                 (("%.4f" % ce_curve["last"]) if ce_curve else "n/a")))

        results.append({"name": title, "flags": flags, "file": out_name,
                        "train_exact": tr["exact_match"], "train_n": tr["n"],
                        "train_rate": tr["rate"],
                        "dev_exact": dv["exact_match"], "dev_n": dv["n"],
                        "dev_rate": dv["rate"],
                        "ce_final": (ce_curve["last"] if ce_curve else None),
                        "below_10pct": below10})

    # ---- 判读矩阵
    def get(key, name):
        for r in results:
            if r["flags"].get(key) == name:
                pass
        return None

    by = {r["file"]: r for r in results}
    p1 = by.get("v2_p0_1_pure_transformer.json")
    p2 = by.get("v2_p0_2_pure_transformer_rope.json")
    p3 = by.get("v2_p0_3_sea_rope.json")
    p4 = by.get("v2_p0_4_short_prompt.json")

    all_below = all(r["below_10pct"] for r in results) and len(results) == 4

    if p1 and p1["train_rate"] > 0.50:
        verdict = "SEA_HARMFUL"
        one = ("P0.1（纯 Transformer）train exact-match %.1f%% > 50%% -> sea 分支有害，"
               "回纯 Transformer 路线" % (100 * p1["train_rate"]))
    elif p1 and p1["train_rate"] < 0.10 and p2 and p2["train_rate"] > 0.50:
        verdict = "POSITION_ENCODING_MISSING"
        one = ("P0.1 %.1f%% <10%% 且 P0.2（+RoPE）%.1f%% >50%% -> 位置编码缺失是主因"
               % (100 * p1["train_rate"], 100 * p2["train_rate"]))
    elif (p1 and p1["train_rate"] < 0.10 and p2 and p2["train_rate"] < 0.10
          and p3 and p3["train_rate"] > 0.50):
        verdict = "SEA_PLUS_ROPE"
        one = ("P0.1/P0.2 都 <10%% 但 P0.3（sea+RoPE）%.1f%% >50%% -> sea+RoPE 组合有效"
               % (100 * p3["train_rate"]))
    elif all_below:
        verdict = "ALL_BELOW_10PCT"
        one = ("四个对照全部 <10%%（%.1f%% / %.1f%% / %.1f%% / %.1f%%）-> "
               "字符级 + 这个规模学不会计算，需要换 BPE 词表或换任务"
               % tuple(100 * (x["train_rate"] if x else 0)
                       for x in (p1, p2, p3, p4)))
    else:
        verdict = "MIXED"
        one = "结果混合，需逐项看"

    summary = {
        "experiment": "P0 · 四对照实验汇总（分离 sea 分支 / 位置编码 / 任务表述）",
        "context": ("P0 已否证「辅助损失」与「容量」两个假设；四对照进一步分离结构变量。"
                    "全部只留 CE（去掉所有辅助损失），0.25OC 尺寸，2400 条，4800 步，LR 2e-5。"),
        "baseline_for_comparison": BASE,
        "matrix": results,
        "verdict": verdict,
        "conclusion": one,
        "judgement_rules": {
            "P0.1 >50%": "sea 分支有害，回纯 Transformer 路线",
            "P0.1 <10% 且 P0.2 >50%": "位置编码缺失是主因",
            "P0.1<10% 且 P0.2<10% 且 P0.3>50%": "sea + RoPE 组合有效",
            "全 <10%": "字符级 + 这个规模学不会计算，需换 BPE 词表或换任务",
        },
        "next_step": None,
    }

    if verdict == "ALL_BELOW_10PCT":
        summary["next_step"] = {
            "p0_5_pre_requisite": {
                "name": "验证「模型能不能学任何映射」",
                "task": ("换成极简任务：比如「复制最后一个数字」（输入 38+44= , 输出 4）或"
                         "「输出第一个数字」。这类任务有明确的浅层归纳偏置，"
                         "若连这个都学不会 -> 是训练管线/架构的根本问题；"
                         "若能学会 -> 是算术任务的组合推理要求超出当前规模"),
                "why": ("四个结构变量（sea / 位置编码 / 任务表述）全部不影响结果，"
                        "说明瓶颈不在这些变量上。需要先确认这个模型族能否学习【任何】映射。"),
            },
            "p0_6_bpe": {
                "name": "换 BPE 词表",
                "note": ("字符级 vocab 只有 108 token，数字全是个位数 token，"
                         "做多位数加法需要跨多个 token 的组合推理。"
                         "BPE 把常见数字串合成单 token 可能大幅降低难度。"),
                "blocked_by": "用户此前要求「不混 BPE 词表（等四对照结果）」——现在结果已出",
            },
        }

    json.dump(summary, open(os.path.join(R, "v2_p0_summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print()
    print("VERDICT:", verdict)
    print("ONE_LINE:", one)
    print("-> v2_p0_summary.json")


if __name__ == "__main__":
    main()
