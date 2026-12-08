"""P0.10 数据生成：加减法混合（7 模板 x 2500 x 2 任务）

前置确认结果：
  词表 108 token **含负号 `-`**（也含 `减`）。减法模板无缺字，负数答案可编码。

★ 与用户口径的一处偏离（已说明理由）★
  用户写「7 x 2500 加法 + 7 x 2500 减法 = 35000 条」。
  但 P0.9 的加法基线（74.1%）是用「小数字档 5 倍提权」训练出来的（20300 行）。
  若本轮加法去掉提权，则「加法保持 >65%」与 74.1% 不可比 —— 掉分会被误判成
  「减法干扰」，实际是配方变了。
  -> 加法与减法**都用 P0.9 的同一配方**（小数字档 5 倍），各自 20300 行，
     合计 40600 行。按用户「≥1 epoch」规则，步数应为 42000（1.03 epoch）。

减法口径（用户规则）：词表有负号 -> a/b 全范围 1-50，
  因此约一半样本答案为负数（a<b），答案范围 -49..49。

输出：
  runs/simple_train_addsub.jsonl      训练（加减混合，打散）
  runs/simple_dev_addsub.jsonl        dev（7 模板 x 200 x 2 任务）
  runs/v2_p0_10_data_check.json       前置确认 + 数据说明
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter
from math import gcd

RUNS = r"D:\SeaCoT\runs"
VOCAB = os.path.join(RUNS, "sod_v1_vocab.json")
TRAIN_OUT = os.path.join(RUNS, "simple_train_addsub.jsonl")
DEV_OUT = os.path.join(RUNS, "simple_dev_addsub.jsonl")
CHECK_OUT = os.path.join(RUNS, "v2_p0_10_data_check.json")

N_DEV = 200
LO, HI = 1, 50
SEED = 20261204
SMALL_EXTRA = 4           # 小数字档额外重复份数（1 + 4 = 5 倍），与 P0.9 一致

TEMPLATE_KEYS = ["V0", "V1", "V2", "V3", "H1", "H3", "H4"]
TEMPLATES = {
    "+": {
        "V0": "计算 %d + %d。只输出数字。",
        "V1": "计算 %d+%d。只输出数字。",
        "V2": "计算 %d + %d。",
        "V3": "计算 %d + %d 是多少？只输出数字。",
        "H1": "%d + %d 是多少？",
        "H3": "%d+%d 是多少？",
        "H4": "多少 是 %d + %d",
    },
    "-": {
        "V0": "计算 %d - %d。只输出数字。",
        "V1": "计算 %d-%d。只输出数字。",
        "V2": "计算 %d - %d。",
        "V3": "计算 %d - %d 是多少？只输出数字。",
        "H1": "%d - %d 是多少？",
        "H3": "%d-%d 是多少？",
        "H4": "多少 是 %d - %d",
    },
}
H2 = "+"  # 占位，H2 定义见下
HELDOUT_H2 = {
    "+": "计算 %d + %d 是多少",
    "-": "计算 %d - %d 是多少",
}


def is_small(pair):
    return max(pair) <= 10


def main():
    vocab = set(json.load(open(VOCAB, encoding="utf-8"))["tokens"])

    # ---- 前置确认 1：负号 ----
    minus_in_vocab = "-" in vocab

    # ---- 字符断言（含 H2，虽然 H2 不参与训练）----
    all_tpl = []
    for op in ("+", "-"):
        for k in TEMPLATE_KEYS:
            all_tpl.append((op, k, TEMPLATES[op][k], True))
        all_tpl.append((op, "H2", HELDOUT_H2[op], False))
    assert_report = []
    for op, k, tmpl, in_train in all_tpl:
        probe = tmpl % (38, 44)
        miss = sorted(c for c in set(probe) if c not in vocab)
        ans = str(38 - 44) if op == "-" else str(38 + 44)
        miss_ans = sorted(c for c in set(ans) if c not in vocab)
        assert_report.append({"op": op, "key": k, "template": tmpl,
                              "in_train": in_train, "probe": probe,
                              "missing_prompt_chars": miss,
                              "example_answer": ans,
                              "missing_answer_chars": miss_ans})
        if miss or miss_ans:
            raise SystemExit("模板 %s%s 缺字 %s / 答案缺字 %s"
                             % (op, k, miss, miss_ans))
    print("字符断言: %d 个模板（含 H2）全部通过" % len(all_tpl))

    all_pairs = [(a, b) for a in range(LO, HI + 1) for b in range(LO, HI + 1)]
    small_pairs = [p for p in all_pairs if is_small(p)]
    rng = random.Random(SEED)

    # ---- dev：200 组合（含 30 个小数字档）----
    dev = []
    taken = set()
    for p in rng.sample(small_pairs, 30):
        dev.append(p)
        taken.add(p)
    rest = [p for p in all_pairs if p not in taken]
    dev += rng.sample(rest, N_DEV - len(dev))
    assert len(dev) == N_DEV and len(set(dev)) == N_DEV

    # ---- train 行 ----
    rows = []
    n_small = 0
    neg = 0
    for op in ("+", "-"):
        for k in TEMPLATE_KEYS:
            tmpl = TEMPLATES[op][k]
            order = list(all_pairs)
            rng.shuffle(order)
            n = len(order)
            stride = n // 7 if n % 7 else 7
            while gcd(stride, n) != 1:
                stride += 1
            order = [order[(i * stride) % n] for i in range(n)]

            seq = []
            for p in order:
                seq.append(p)
                if is_small(p):
                    seq.extend([p] * SMALL_EXTRA)
            for i, (a, b) in enumerate(seq):
                ans = a + b if op == "+" else a - b
                if is_small((a, b)):
                    n_small += 1
                if ans < 0:
                    neg += 1
                rows.append({"prompt": tmpl % (a, b), "answer": str(ans),
                             "task": "add" if op == "+" else "sub",
                             "template": "add" if op == "+" else "sub",
                             "tmpl_id": k, "steps": 1, "split": "train",
                             "id": "p10-%s-%s-%06d" % ("add" if op == "+" else "sub", k, i)})

    rng.shuffle(rows)
    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- dev 行 ----
    dev_rows = []
    for op in ("+", "-"):
        for k in TEMPLATE_KEYS:
            tmpl = TEMPLATES[op][k]
            for i, (a, b) in enumerate(dev):
                ans = a + b if op == "+" else a - b
                dev_rows.append({"prompt": tmpl % (a, b), "answer": str(ans),
                                 "task": "add" if op == "+" else "sub",
                                 "tmpl_id": k, "steps": 1, "split": "dev",
                                 "id": "p10dev-%s-%s-%04d" % ("add" if op == "+" else "sub", k, i)})
    rng.shuffle(dev_rows)
    with open(DEV_OUT, "w", encoding="utf-8") as f:
        for r in dev_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 统计 ----
    task_mix = Counter(r["task"] for r in rows)
    tmpl_mix = Counter((r["task"], r["tmpl_id"]) for r in rows)

    def first_int(prompt):
        digits = []
        for ch in prompt:
            if ch.isdigit():
                digits.append(ch)
            elif digits:
                break
        return int("".join(digits)) if digits else None
    a_vals = [v for v in (first_int(r["prompt"]) for r in rows) if v is not None]
    desc_cnt = sum(1 for i in range(1, len(a_vals)) if a_vals[i] < a_vals[i - 1])

    # 负答案占比（仅减法）
    sub_ans = [int(r["answer"]) for r in rows if r["task"] == "sub"]
    neg_rate = sum(1 for x in sub_ans if x < 0) / max(1, len(sub_ans))

    epochs_24k = 24000 / len(rows)
    epochs_36k = 36000 / len(rows)
    epochs_42k = 42000 / len(rows)

    check = {
        "experiment": "P0.10 前置确认 · 加减法数据",
        "check1_minus_sign": {
            "minus_in_vocab": minus_in_vocab,
            "vocab_size": len(vocab),
            "decision": ("词表有负号 -> a/b 全范围 1-50，允许负答案"
                         if minus_in_vocab else "无负号 -> 限制 a>=b"),
            "negative_answer_rate_in_sub": round(neg_rate, 4),
            "answer_range": [min(sub_ans), max(sub_ans)] if sub_ans else None,
        },
        "check2_volume": {
            "train_rows": len(rows), "dev_rows": len(dev_rows),
            "add_rows": task_mix["add"], "sub_rows": task_mix["sub"],
            "user_target": 35000,
            "deviation": len(rows) - 35000,
            "deviation_reason": (
                "P0.9 的加法基线 74.1%% 是用「小数字档 5 倍提权」训出的（20300 行）。"
                "本轮加减都用同一配方，各 20300 行，合计 %d 行；"
                "若砍到 35000 则加法配方与 P0.9 不一致，"
                "「加法保持 >65%%」会与 74.1%% 不可比。" % len(rows)),
            "small_rows": n_small,
            "small_pct": round(100 * n_small / len(rows), 1),
            "small_weight": SMALL_EXTRA + 1,
            "epochs": {"at_24000": round(epochs_24k, 2),
                       "at_36000": round(epochs_36k, 2),
                       "at_42000": round(epochs_42k, 2),
                       "recommended_steps": 42000,
                       "why": "用户规则 ≥1 epoch；%d 行需 42000 步才到 %.2f epoch"
                              % (len(rows), epochs_42k)},
        },
        "check3_heldout_H2": {
            "templates": HELDOUT_H2,
            "in_train": False,
            "note": "H2 两种任务都不参与训练，作为跨轮次留出测点（P0.9 加法 H2=64.5%）。",
        },
        "template_balance": {"%s_%s" % k: v for k, v in sorted(tmpl_mix.items())},
        "shuffle": {"first_20_a": a_vals[:20], "a_decreasing": desc_cnt,
                    "a_decreasing_pct": round(100 * desc_cnt / max(1, len(a_vals) - 1), 1),
                    "verdict": ("已打散" if desc_cnt > 0.2 * (len(a_vals) - 1)
                                else "警告：疑似升序")},
        "assertions": assert_report,
    }
    json.dump(check, open(CHECK_OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("负号在词表:", minus_in_vocab)
    print("train %d (add %d + sub %d) | dev %d"
          % (len(rows), task_mix["add"], task_mix["sub"], len(dev_rows)))
    print("减法负答案占比 %.1f%%，答案范围 %s"
          % (100 * neg_rate, [min(sub_ans), max(sub_ans)]))
    print("小数字档 %d 行 (%.1f%%)，权重 %d 倍"
          % (n_small, 100 * n_small / len(rows), SMALL_EXTRA + 1))
    print("epoch: 24000步=%.2f, 36000步=%.2f, 42000步=%.2f"
          % (epochs_24k, epochs_36k, epochs_42k))
    print("打散: a 递减 %.1f%% -> %s"
          % (check["shuffle"]["a_decreasing_pct"], check["shuffle"]["verdict"]))
    print("-> simple_train_addsub.jsonl / simple_dev_addsub.jsonl / v2_p0_10_data_check.json")


if __name__ == "__main__":
    main()
