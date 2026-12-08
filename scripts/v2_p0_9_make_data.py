"""P0.9 数据生成：7 种模板（含 H1/H3/H4）+ 小数字档过采样

背景：P0.8 增广解决了字符级表面变化（去空格 4.0% -> 54.5%），
但暴露指令级依赖：去掉「只输出数字」后 H1 = 0.0%（空输出 9.5%）。
本轮把 H1/H3/H4 放进训练，并补足 max(a,b)<=10 的覆盖。

★ 测点有效性规则（P0.8 教训，本轮必须遵守）★
  测试/训练模板的每个字符都必须出现在词表 + 训练语料里。
  P0.8 的 V4 含 `加` `什` `么`（训练语料从未出现），0% 是预期结果而非失败。
  本脚本对每个模板做字符断言，缺字直接报错退出。

模板（7 个全部参与训练）：
  V0  计算 %d + %d。只输出数字。
  V1  计算 %d+%d。只输出数字。
  V2  计算 %d + %d。
  V3  计算 %d + %d 是多少？只输出数字。
  H1  %d + %d 是多少？            <- 去指令（P0.8 时 0.0%）
  H3  %d+%d 是多少？              <- 无空格无前缀（P0.8 时 0.5%）
  H4  多少 是 %d + %d             <- 词序调换（P0.8 时 0.5%）

小数字档过采样：max(a,b)<=10 的 100 种组合，基准覆盖 4%，
本轮每条额外重复 4 份（合计 5 倍权重）-> 占训练量约 14%。

输出：
  runs/simple_train_add_p09.jsonl      训练（7 模板 x 2500，小数字档 5 倍）
  runs/simple_dev_add_p09.jsonl        dev（7 模板 x 200，样本内组合）
  runs/v2_p0_9_data_check.json         数据说明 + 字符断言结果
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter
from math import gcd

RUNS = r"D:\SeaCoT\runs"
VOCAB = os.path.join(RUNS, "sod_v1_vocab.json")
TRAIN_OUT = os.path.join(RUNS, "simple_train_add_p09.jsonl")
DEV_OUT = os.path.join(RUNS, "simple_dev_add_p09.jsonl")
CHECK_OUT = os.path.join(RUNS, "v2_p0_9_data_check.json")

N_DEV = 200
LO, HI = 1, 50
SEED = 20261203
SMALL_EXTRA = 4          # 小数字档额外重复份数（1 基准 + 4 = 5 倍）

TEMPLATES = [
    ("V0", "计算 %d + %d。只输出数字。", "原格式（基线）"),
    ("V1", "计算 %d+%d。只输出数字。", "去 + 两侧空格"),
    ("V2", "计算 %d + %d。", "去「只输出数字」指令段"),
    ("V3", "计算 %d + %d 是多少？只输出数字。", "换问法"),
    ("H1", "%d + %d 是多少？", "去「计算」前缀 + 去指令（P0.8 时 0.0%）"),
    ("H3", "%d+%d 是多少？", "无空格无前缀（P0.8 时 0.5%）"),
    ("H4", "多少 是 %d + %d", "词序调换（P0.8 时 0.5%）"),
]


def is_small(pair):
    return max(pair) <= 10


def main():
    vocab = set(json.load(open(VOCAB, encoding="utf-8"))["tokens"])

    # ---- 字符断言 ----
    tpl_report = []
    for key, tmpl, desc in TEMPLATES:
        probe = tmpl % (38, 44)
        missing = sorted(c for c in set(probe) if c not in vocab)
        tpl_report.append({"key": key, "template": tmpl, "desc": desc,
                           "probe": probe, "missing_chars": missing})
        if missing:
            raise SystemExit("模板 %s 含词表外字符 %s" % (key, missing))
    print("字符断言: %d 个模板全部通过（词表 %d token）"
          % (len(TEMPLATES), len(vocab)))

    all_pairs = [(a, b) for a in range(LO, HI + 1) for b in range(LO, HI + 1)]
    small_pairs = [p for p in all_pairs if is_small(p)]
    rng = random.Random(SEED)

    # ---- dev：200 组合（含小数字档保障）----
    dev = []
    taken = set()
    for p in rng.sample(small_pairs, 30):      # 保证 dev 里有 30 个小数字组合
        dev.append(p)
        taken.add(p)
    rest = [p for p in all_pairs if p not in taken]
    dev += rng.sample(rest, N_DEV - len(dev))
    assert len(dev) == N_DEV and len(set(dev)) == N_DEV

    # ---- train 行构建 ----
    rows = []
    n_small = 0
    for key, tmpl, desc in TEMPLATES:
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
                seq.extend([p] * SMALL_EXTRA)   # 小数字档 5 倍权重
        for i, (a, b) in enumerate(seq):
            if is_small((a, b)):
                n_small += 1
            rows.append({"prompt": tmpl % (a, b), "answer": str(a + b),
                         "template": "add", "tmpl_id": key, "steps": 1,
                         "split": "train",
                         "id": "p09-%s-%06d" % (key, i)})

    rng.shuffle(rows)          # 整体打散（训练循环按文件顺序循环）
    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dev_rows = []
    for key, tmpl, desc in TEMPLATES:
        for i, (a, b) in enumerate(dev):
            dev_rows.append({"prompt": tmpl % (a, b), "answer": str(a + b),
                             "template": "add", "tmpl_id": key, "steps": 1,
                             "split": "dev", "id": "p09dev-%s-%04d" % (key, i)})
    rng.shuffle(dev_rows)
    with open(DEV_OUT, "w", encoding="utf-8") as f:
        for r in dev_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 统计与打散校验 ----
    small_rows = n_small
    tmpl_mix = Counter(r["tmpl_id"] for r in rows)
    head_mix = Counter(r["tmpl_id"] for r in rows[:350])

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

    check = {
        "experiment": "P0.9 数据 · 7 模板 + 小数字档过采样",
        "templates": tpl_report,
        "char_assertion": "全部通过（无缺字）",
        "counts": {
            "train_rows": len(rows), "dev_rows": len(dev_rows),
            "templates": len(TEMPLATES), "combinations": len(all_pairs),
            "small_combinations": len(small_pairs),
            "small_rows": small_rows,
            "small_row_pct": round(100 * small_rows / len(rows), 1),
            "small_weight": SMALL_EXTRA + 1,
            "epochs_at_12000_steps": round(12000 / len(rows), 2),
        },
        "template_balance": dict(tmpl_mix),
        "head_350_template_mix": dict(head_mix),
        "shuffle": {"first_20_a": a_vals[:20], "a_decreasing": desc_cnt,
                    "a_decreasing_pct": round(100 * desc_cnt / max(1, len(a_vals) - 1), 1),
                    "verdict": ("已打散" if desc_cnt > 0.2 * (len(a_vals) - 1)
                                else "警告：疑似升序")},
        "note": ("7 模板 x 2500 组合全部进训练，因此 L1/L2/L3 均为样本内指标；"
                 "另用 H2（计算 %d + %d 是多少，未参与训练）作为真·模板留出测点。"),
    }
    json.dump(check, open(CHECK_OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("train %d | dev %d" % (len(rows), len(dev_rows)))
    print("小数字档行数 %d (%.1f%%) 权重 %d 倍"
          % (small_rows, 100 * small_rows / len(rows), SMALL_EXTRA + 1))
    print("模板总量分布:", dict(tmpl_mix))
    print("前 350 条模板分布:", dict(head_mix))
    print("打散: a 递减 %.1f%% -> %s"
          % (check["shuffle"]["a_decreasing_pct"], check["shuffle"]["verdict"]))
    print("12000 步 = %.2f epoch" % check["counts"]["epochs_at_12000_steps"])
    print("-> simple_train_add_p09.jsonl / simple_dev_add_p09.jsonl / v2_p0_9_data_check.json")


if __name__ == "__main__":
    main()
