"""P0.4 · 生成短 prompt 数据集（同答案、同任务类型，只改 prompt 表述）。

原 prompt（长，约 51 字符）：
    计算 38 + 44。只输出数字。
    → 短：38+44=

    计算 43 - 31。减法结果可能为负，负数带负号。只输出数字。
    → 短：43-31=

    状态原文很长（"两个计数器 A 和 B 的初始值分别是…执行以下两步操作：…"）
    → 短：a=27,b=24;A+2,B+2

    列表原文很长
    → 短：[4,5,4]-3     (删除第 3 个)
       [4,5,4]+2+7    (在第 2 个后插入 7)

写 runs/simple_train_short.jsonl（2400 条）与 runs/simple_dev_short.jsonl（300 条）。
它们的 answer 与原始数据逐条相同，只有 prompt 变了 —— 这是唯一变量。
"""
from __future__ import annotations

import json
import os
import re

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")


def shorten(row):
    """把一条原始样本的 prompt 改写成短形式，返回 (short_prompt, ok)。"""
    t = row.get("template")
    p = row["prompt"]

    if t == "add":
        m = re.match(r"计算 (\d+) \+ (\d+)。", p)
        if not m:
            return None, False
        return "%s+%s=" % (m.group(1), m.group(2)), True

    if t == "sub":
        m = re.match(r"计算 (\d+) - (\d+)。", p)
        if not m:
            return None, False
        return "%s-%s=" % (m.group(1), m.group(2)), True

    if t == "state":
        m = re.match(r"两个计数器 A 和 B 的初始值分别是 (\d+) 和 (\d+)。"
                     r"执行以下两步操作：第一步，A (加|减) (\d+)；"
                     r"第二步，B (加|减) (\d+)。", p)
        if not m:
            return None, False
        a, b, s1, d1, s2, d2 = m.groups()
        sign1 = "+" if s1 == "加" else "-"
        sign2 = "+" if s2 == "加" else "-"
        return "a=%s,b=%s;A%s%s,B%s%s" % (a, b, sign1, d1, sign2, d2), True

    if t == "list":
        m = re.match(r"列表初始为 \[([\d,]+)\]。(.+)", p)
        if not m:
            return None, False
        base = m.group(1)
        rest = m.group(2)
        mi = re.search(r"在第? (\d+) 个元素之后插入 (\d+)", rest)
        if mi:
            return "[%s]+%s+%s" % (base, mi.group(1), mi.group(2)), True
        md = re.search(r"删除第 (\d+) 个元素", rest)
        if md:
            return "[%s]-%s" % (base, md.group(1)), True
        return None, False

    return None, False


def convert(src, dst):
    rows = [json.loads(x) for x in open(src, encoding="utf-8")]
    out, bad = [], 0
    for r in rows:
        sp, ok = shorten(r)
        if not ok:
            bad += 1
            continue
        out.append(dict(r, prompt=sp, short=True))
    with open(dst, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows), len(out), bad, out


def main():
    tr_src = os.path.join(RUNS, "simple_train.jsonl")
    dv_src = os.path.join(RUNS, "simple_dev.jsonl")
    tr_dst = os.path.join(RUNS, "simple_train_short.jsonl")
    dv_dst = os.path.join(RUNS, "simple_dev_short.jsonl")

    n, k, bad, tr = convert(tr_src, tr_dst)
    print("train: %d -> %d (失败 %d) -> %s" % (n, k, bad, tr_dst))
    n2, k2, bad2, dv = convert(dv_src, dv_dst)
    print("dev  : %d -> %d (失败 %d) -> %s" % (n2, k2, bad2, dv_dst))

    # 核验：answer 与原数据逐条一致
    orig = [json.loads(x) for x in open(tr_src, encoding="utf-8")]
    mismatch = sum(1 for a, b in zip(orig, tr) if a["answer"] != b["answer"])
    print("answer 与原始逐条一致: %s (mismatch=%d)" % (mismatch == 0, mismatch))

    import statistics
    lo = statistics.fmean(len(r["prompt"]) for r in orig)
    ln = statistics.fmean(len(r["prompt"]) for r in tr)
    print("prompt 长度: %.1f -> %.1f" % (lo, ln))

    print("\n样例（每个模板 2 条）:")
    seen = {}
    for r in tr:
        seen.setdefault(r["template"], []).append(r)
    for t in ("add", "sub", "state", "list"):
        for r in seen.get(t, [])[:2]:
            print("  [%-5s] %-26s => %s" % (t, r["prompt"], r["answer"]))


if __name__ == "__main__":
    main()
