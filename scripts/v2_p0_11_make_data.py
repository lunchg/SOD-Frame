"""P0.11 数据生成：加法 + 减法 + 状态跟踪（3 任务 × 7 模板）

前置确认结果：
  列表格式：`[` `]` `,`（半角）`，`（全角）全在词表 -> 列表可用括号格式（本轮不训练列表）
  状态表达：`给` `有` 在词表，但 `剩` `=` `到` **不在** -> 不能用「剩下」「A=5」「等于」这类写法。
  仓库原有 state 模板（`simple_train.jsonl`）用的是「双计数器 + 两步操作」，
  其字符全在词表内，故以它为基型扩展 7 模板。

state 任务定义（2500 组合，答案恰为状态更新后的 (A,B)）：
  初始 A = a0, B = b0，a0,b0 ∈ 1..50 -> 2500 组合
  步长由组合决定，保证答案非负：
    dA = (a0 + b0) % (a0 + 1)      -> 0..a0，故 a0 - dA >= 0
    dB = (a0 * b0) % 6            -> 0..5
  第一步 A 减 dA；第二步 B 加 dB；答案 = "a0-dA,b0+dB"
  （dA 可能为 0，是「状态不变」的合法用例）

数据规模（与 P0.10 的加减配方保持一致，便于判据可比）：
  add   = 7 模板 × (2500 + 小数字档额外 4 份) = 20300
  sub   = 20300
  state = 7 模板 × 2500 = 17500
  合计 = 58100 行

输出：
  runs/simple_train_addsubstate.jsonl
  runs/simple_dev_addsubstate.jsonl
  runs/v2_p0_11_data_check.json
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter
from math import gcd

RUNS = r"D:\SeaCoT\runs"
VOCAB = os.path.join(RUNS, "sod_v1_vocab.json")
TRAIN_OUT = os.path.join(RUNS, "simple_train_addsubstate.jsonl")
DEV_OUT = os.path.join(RUNS, "simple_dev_addsubstate.jsonl")
CHECK_OUT = os.path.join(RUNS, "v2_p0_11_data_check.json")

N_DEV = 200
LO, HI = 1, 50
SEED = 20261205
SMALL_EXTRA = 4          # 与 P0.9 / P0.10 一致：小数字档 5 倍权重

KEYS = ["V0", "V1", "V2", "V3", "H1", "H3", "H4"]

ADD_T = {
    "V0": "计算 %(a)d + %(b)d。只输出数字。",
    "V1": "计算 %(a)d+%(b)d。只输出数字。",
    "V2": "计算 %(a)d + %(b)d。",
    "V3": "计算 %(a)d + %(b)d 是多少？只输出数字。",
    "H1": "%(a)d + %(b)d 是多少？",
    "H3": "%(a)d+%(b)d 是多少？",
    "H4": "多少 是 %(a)d + %(b)d",
}
SUB_T = {
    "V0": "计算 %(a)d - %(b)d。只输出数字。",
    "V1": "计算 %(a)d-%(b)d。只输出数字。",
    "V2": "计算 %(a)d - %(b)d。",
    "V3": "计算 %(a)d - %(b)d 是多少？只输出数字。",
    "H1": "%(a)d - %(b)d 是多少？",
    "H3": "%(a)d-%(b)d 是多少？",
    "H4": "多少 是 %(a)d - %(b)d",
}
# 状态模板：全部只用词表内字符（以仓库原 state 口径为基型）
STATE_T = {
    "V0": ("两个计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。执行以下两步操作："
           "第一步，A 减 %(dA)d；第二步，B 加 %(dB)d。最后 A 和 B 分别是多少？"
           "只输出两个数字，用逗号分隔（A,B）。"),
    "V1": ("两个计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。执行以下两步操作："
           "第一步，A 减%(dA)d；第二步，B 加%(dB)d。最后 A 和 B 分别是多少？"
           "只输出两个数字，用逗号分隔（A,B）。"),
    "V2": ("两个计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。"
           "操作：A 减 %(dA)d，B 加 %(dB)d。最后 A 和 B 分别是多少？"
           "只输出两个数字，用逗号分隔。"),
    "V3": ("计数器 A 是 %(a0)d，计数器 B 是 %(b0)d。两步操作："
           "A 减 %(dA)d；B 加 %(dB)d。最后 A 和 B 分别是多少？"
           "只输出两个数字，用逗号分隔（A,B）。"),
    "H1": ("两个计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。执行以下两步操作："
           "第一步，A 减 %(dA)d；第二步，B 加 %(dB)d。最后 A 和 B 分别是多少？"),
    "H3": ("计数器 A 是 %(a0)d，计数器 B 是 %(b0)d。A 减 %(dA)d，B 加 %(dB)d。"
           "最后 A 和 B 分别是多少？"),
    "H4": ("执行以下两步操作：第一步，A 减 %(dA)d；第二步，B 加 %(dB)d。"
           "两个计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。"
           "最后 A 和 B 分别是多少？只输出两个数字，用逗号分隔（A,B）。"),
}
# H2 留出（不参与训练）
STATE_H2 = ("计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。"
            "第一步 A 减 %(dA)d，第二步 B 加 %(dB)d。最后 A 和 B 分别是多少")
ADD_H2 = "计算 %(a)d + %(b)d 是多少"
SUB_H2 = "计算 %(a)d - %(b)d 是多少"


def is_small(pair):
    return max(pair) <= 10


def deltas(a0, b0):
    return (a0 + b0) % (a0 + 1), (a0 * b0) % 6


def main():
    vocab = set(json.load(open(VOCAB, encoding="utf-8"))["tokens"])

    # ---- 前置确认 ----
    pre = {
        "list_format_chars": {
            "[": "[" in vocab, "]": "]" in vocab,
            ",": "," in vocab, "，": "，" in vocab,
            "verdict": ("[ ] , 全在词表 -> 列表可用括号格式"
                        if all(c in vocab for c in "[]，,") else "缺字符 -> 用无括号逗号分隔"),
        },
        "state_words": {w: (w in vocab) for w in ["给", "剩", "有", "到", "=", "："]},
        "state_verdict": (
            "`给` `有` 在词表，但 `剩` `=` `到` 不在 -> "
            "不能用「剩下」「A=5」「等于几」写法；采用仓库原有「双计数器 + 两步操作」口径，"
            "其字符全在词表内。"),
    }

    # ---- 字符断言（含 H2 留出）----
    probe_add = {"a": 38, "b": 44}
    probe_sub = {"a": 38, "b": 44}
    dA, dB = deltas(38, 44)
    probe_state = {"a0": 38, "b0": 44, "dA": dA, "dB": dB}
    asserts = []
    for k in KEYS:
        for task, tbl, pr in (("add", ADD_T, probe_add), ("sub", SUB_T, probe_sub),
                              ("state", STATE_T, probe_state)):
            p = tbl[k] % pr
            miss = sorted(c for c in set(p) if c not in vocab)
            asserts.append({"task": task, "key": k, "missing": miss})
            if miss:
                raise SystemExit("%s/%s 缺字 %s" % (task, k, miss))
    for task, tmpl, pr in (("add", ADD_H2, probe_add), ("sub", SUB_H2, probe_sub),
                           ("state", STATE_H2, probe_state)):
        p = tmpl % pr
        miss = sorted(c for c in set(p) if c not in vocab)
        asserts.append({"task": task, "key": "H2", "missing": miss})
        if miss:
            raise SystemExit("%s/H2 缺字 %s" % (task, miss))
    print("字符断言: %d 个模板（含 H2）全部通过" % len(asserts))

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

    rows = []
    n_small = 0
    neg = 0

    def interleave(seq):
        rng.shuffle(seq)
        n = len(seq)
        st = n // 7 if n % 7 else 7
        while gcd(st, n) != 1:
            st += 1
        return [seq[(i * st) % n] for i in range(n)]

    # ---- add / sub（保持 P0.10 配方：小数字档 5 倍）----
    for task, tbl, op in (("add", ADD_T, "+"), ("sub", SUB_T, "-")):
        for k in KEYS:
            order = interleave(list(all_pairs))
            seq = []
            for (a, b) in order:
                seq.append((a, b))
                if is_small((a, b)):
                    seq.extend([(a, b)] * SMALL_EXTRA)
            for i, (a, b) in enumerate(seq):
                ans = a + b if op == "+" else a - b
                if is_small((a, b)):
                    n_small += 1
                if ans < 0:
                    neg += 1
                rows.append({"prompt": tbl[k] % {"a": a, "b": b},
                             "answer": str(ans), "task": task, "tmpl_id": k,
                             "steps": 1, "split": "train",
                             "id": "p11-%s-%s-%06d" % (task, k, i)})

    # ---- state（1 倍权重，2500 组合）----
    for k in KEYS:
        order = interleave(list(all_pairs))
        for i, (a0, b0) in enumerate(order):
            dA_, dB_ = deltas(a0, b0)
            rows.append({"prompt": STATE_T[k] % {"a0": a0, "b0": b0,
                                                 "dA": dA_, "dB": dB_},
                         "answer": "%d,%d" % (a0 - dA_, b0 + dB_),
                         "task": "state", "tmpl_id": k, "steps": 2,
                         "split": "train",
                         "id": "p11-state-%s-%06d" % (k, i)})

    rng.shuffle(rows)
    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- dev ----
    dev_rows = []
    for k in KEYS:
        for (a, b) in dev:
            dev_rows.append({"prompt": ADD_T[k] % {"a": a, "b": b},
                             "answer": str(a + b), "task": "add", "tmpl_id": k,
                             "steps": 1, "split": "dev", "id": "p11dev-add-%s" % k})
            dev_rows.append({"prompt": SUB_T[k] % {"a": a, "b": b},
                             "answer": str(a - b), "task": "sub", "tmpl_id": k,
                             "steps": 1, "split": "dev", "id": "p11dev-sub-%s" % k})
            dA_, dB_ = deltas(a, b)
            dev_rows.append({"prompt": STATE_T[k] % {"a0": a, "b0": b,
                                                     "dA": dA_, "dB": dB_},
                             "answer": "%d,%d" % (a - dA_, b + dB_),
                             "task": "state", "tmpl_id": k, "steps": 2,
                             "split": "dev", "id": "p11dev-state-%s" % k})
    rng.shuffle(dev_rows)
    with open(DEV_OUT, "w", encoding="utf-8") as f:
        for r in dev_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 统计 ----
    task_mix = Counter(r["task"] for r in rows)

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

    # state 答案合法性
    bad_state = 0
    for r in rows:
        if r["task"] != "state":
            continue
        p, q = [int(x) for x in r["answer"].split(",")]
        if p < 0 or q < 0:
            bad_state += 1

    check = {
        "experiment": "P0.11 前置确认 · 加法+减法+状态跟踪",
        "precheck": pre,
        "char_assertions": "全部通过（%d 个模板，含 H2）" % len(asserts),
        "state_task_definition": {
            "form": "双计数器 A/B，两步操作（A 减 dA；B 加 dB）",
            "combos": len(all_pairs),
            "dA": "(a0 + b0) % (a0 + 1)  -> 0..a0，保证 a0-dA >= 0",
            "dB": "(a0 * b0) % 6        -> 0..5",
            "answer": "a0-dA,b0+dB（逗号分隔）",
            "negative_answers": bad_state,
            "multi_step": True,
            "why_this_form": "仓库原 state 模板即此形式，字符全在词表内，无需扩词表",
        },
        "volume": {
            "train_rows": len(rows), "dev_rows": len(dev_rows),
            "add_rows": task_mix["add"], "sub_rows": task_mix["sub"],
            "state_rows": task_mix["state"],
            "add_recipe": "小数字档 5 倍（与 P0.10 一致，保证判据可比）",
            "state_recipe": "1 倍权重",
            "user_estimate": 50000,
            "epochs_at_100000": round(100000 / len(rows), 2),
            "epochs_at_116200": round(116200 / len(rows), 2),
            "recommended_steps": 116200,
            "why": ("用户估 50000 条 / 100000 步=2 epoch；实际 %d 条，"
                    "2 epoch 需 %d 步。按 2 epoch 规则取 116200。"
                    % (len(rows), 2 * len(rows))),
        },
        "task_balance": dict(task_mix),
        "shuffle": {"first_20_a": a_vals[:20], "a_decreasing": desc_cnt,
                    "a_decreasing_pct": round(100 * desc_cnt / max(1, len(a_vals) - 1), 1),
                    "verdict": ("已打散" if desc_cnt > 0.2 * (len(a_vals) - 1)
                                else "警告：疑似升序")},
        "heldout_H2": {
            "add": ADD_H2, "sub": SUB_H2, "state": STATE_H2,
            "in_train": False,
            "note": "H2 三任务都不参与训练，作为跨轮次留出测点。",
        },
    }
    json.dump(check, open(CHECK_OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("列表格式: [ ] , 全在词表 ->", pre["list_format_chars"]["verdict"])
    print("state 用字:", {k: v for k, v in pre["state_words"].items()})
    print("train %d (add %d + sub %d + state %d) | dev %d"
          % (len(rows), task_mix["add"], task_mix["sub"],
             task_mix["state"], len(dev_rows)))
    print("state 负答案 %d 个" % bad_state)
    print("2 epoch 需 %d 步（用户估 100000）" % (2 * len(rows)))
    print("打散: a 递减 %.1f%% -> %s"
          % (check["shuffle"]["a_decreasing_pct"], check["shuffle"]["verdict"]))
    print("state 样例:", rows[-1]["prompt"][:60], "... ->", rows[-1]["answer"])
    print("-> simple_train_addsubstate.jsonl / simple_dev_addsubstate.jsonl / v2_p0_11_data_check.json")


if __name__ == "__main__":
    main()
