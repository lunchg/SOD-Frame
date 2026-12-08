"""P0.5 · 生成「复制最后一个数字」极简任务数据集。

任务设计：
    输入 `38+44=`      -> 输出 `4`
    输入 `12-7=`       -> 输出 `7`
    输入 `[4,5,4]-3`   -> 输出 `3`     （最后字符是数字）
    输入 `a=27,b=24;A-2,B+2` -> 输出 `2`（最后字符）

关键：答案 = 输入最后一个数字字符。
    这是纯「定位 + 复制」，有一层浅层归纳偏置（看最后一位），
    但不需要任何算术。若模型连这个都学不会 -> 管线/架构有根本问题。

为了让任务不是「无脑取最后一位」，同时混入 20% 的「取第一位」变体：
    输入 `38+44=` -> 输出 `3`（FIRST 标记版本：`38+44=?1`）
    这样模型必须真的看标记，而不是永远输出最后一个字符。

数据集：
    runs/simple_train_copy.jsonl  (2400)
    runs/simple_dev_copy.jsonl    (300)
    prompt 用短形式（复用 simple_train_short 的构造思路）
"""
from __future__ import annotations

import json
import os
import random
import re

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")

N_TRAIN, N_DEV = 2400, 300
SEEDS = {"train": 501, "dev": 502}


def last_digit(s):
    for ch in reversed(s):
        if ch.isdigit():
            return ch
    return "0"


def first_digit(s):
    for ch in s:
        if ch.isdigit():
            return ch
    return "0"


def short_prompt(row):
    """把原 prompt 缩成短形式（复用 v2_make_short_prompts 的规则）。"""
    t = row.get("template")
    p = row["prompt"]
    if t == "add":
        m = re.match(r"计算 (\d+) \+ (\d+)。", p)
        if m:
            return "%s+%s=" % (m.group(1), m.group(2))
    if t == "sub":
        m = re.match(r"计算 (\d+) - (\d+)。", p)
        if m:
            return "%s-%s=" % (m.group(1), m.group(2))
    if t == "state":
        m = re.match(r"两个计数器 A 和 B 的初始值分别是 (\d+) 和 (\d+)。"
                     r"执行以下两步操作：第一步，A (加|减) (\d+)；"
                     r"第二步，B (加|减) (\d+)。", p)
        if m:
            a, b, s1, d1, s2, d2 = m.groups()
            sg1 = "+" if s1 == "加" else "-"
            sg2 = "+" if s2 == "加" else "-"
            return "a=%s,b=%s;A%s%s,B%s%s" % (a, b, sg1, d1, sg2, d2)
    if t == "list":
        m = re.match(r"列表初始为 \[([\d,]+)\]。(.+)", p)
        if m:
            base, rest = m.group(1), m.group(2)
            mi = re.search(r"在第? (\d+) 个元素之后插入 (\d+)", rest)
            if mi:
                return "[%s]+%s+%s" % (base, mi.group(1), mi.group(2))
            md = re.search(r"删除第 (\d+) 个元素", rest)
            if md:
                return "[%s]-%s" % (base, md.group(1))
    return None


def build(split, n, seed, src_rows):
    """从原数据取 prompt，改成复制任务。20% 走 FIRST 变体。"""
    rng = random.Random(seed)
    out = []
    pool = list(src_rows)
    rng.shuffle(pool)
    i = 0
    while len(out) < n:
        row = pool[i % len(pool)]
        i += 1
        sp = short_prompt(row)
        if sp is None:
            continue
        is_first = rng.random() < 0.20
        if is_first:
            prompt = sp + "?1"          # 标记：取第一位
            ans = first_digit(sp)
            kind = "first"
        else:
            prompt = sp + "?$"          # 标记：取最后一位
            ans = last_digit(sp)
            kind = "last"
        if len(prompt) > 120:
            continue
        out.append({"prompt": prompt, "answer": ans, "template": row.get("template"),
                    "steps": 1, "split": split, "copy_kind": kind,
                    "id": "%s-copy-%05d" % (split, len(out))})
    return out


def main():
    tr_src = [json.loads(x) for x in open(os.path.join(RUNS, "simple_train.jsonl"),
                                          encoding="utf-8")]
    dv_src = [json.loads(x) for x in open(os.path.join(RUNS, "simple_dev.jsonl"),
                                          encoding="utf-8")]

    for split, n, src in (("train", N_TRAIN, tr_src), ("dev", N_DEV, dv_src)):
        rows = build(split, n, SEEDS[split], src)
        p = os.path.join(RUNS, "simple_%s_copy.jsonl" % split)
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        from collections import Counter
        c = Counter(r["copy_kind"] for r in rows)
        print("%s: %d -> %s  %s" % (split, len(rows), p, dict(c)))

    print("\n样例（每类 6 条）:")
    tr = [json.loads(x) for x in open(os.path.join(RUNS, "simple_train_copy.jsonl"),
                                      encoding="utf-8")]
    for kind in ("last", "first"):
        print(" [%s]" % kind)
        shown = 0
        for r in tr:
            if r["copy_kind"] == kind and shown < 6:
                print("   %-28s => %s" % (r["prompt"], r["answer"]))
                shown += 1

    # 校验：答案确实等于对应位置的数字
    bad = 0
    for r in tr:
        src = r["prompt"].rsplit("?", 1)[0]
        want = first_digit(src) if r["copy_kind"] == "first" else last_digit(src)
        if r["answer"] != want:
            bad += 1
    print("\n答案自校验: %s (bad=%d)" % (bad == 0, bad))


if __name__ == "__main__":
    main()
