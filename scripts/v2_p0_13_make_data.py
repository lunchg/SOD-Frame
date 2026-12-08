"""P0.13 数据生成：7 种列表模板（含插入/删中间）+ 加/减/状态

列表模板（用户 2026-12-01 定）：
  L0 删最后（复制+截断，低）
  L1 去空格（低）
  L2 词序调换（低）
  L3 删中间（第 2 个，中：需要定位）
  L4 删第一个（中：需要定位）
  L5 插入中间（作为第 2 个元素，高：定位+插入）
  L6 插入第一个（作为第 1 个元素，高：定位+插入）

列表由 (a,b) 生成 2500 个组合：
  x = a, y = b, z = (a*b) % 50 + 1      # 输入三元组 [x,y,z]
  w = (a+b) % 50 + 1                    # 插入用的新元素
  删除类：输出长度 2；插入类：输出长度 4

★ 数据量：add 20300 + sub 20300 + state 17500 + list 17500 = 70600 行
  按 §0.0 规则 A（行数 × 2）应为 141200 步。

输出：
  runs/simple_train_asls_full.jsonl
  runs/simple_dev_asls_full.jsonl
  runs/v2_p0_13_data_check.json
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter
from math import gcd

RUNS = r"D:\SeaCoT\runs"
VOCAB = os.path.join(RUNS, "sod_v1_vocab.json")
TRAIN_OUT = os.path.join(RUNS, "simple_train_asls_full.jsonl")
DEV_OUT = os.path.join(RUNS, "simple_dev_asls_full.jsonl")
CHECK_OUT = os.path.join(RUNS, "v2_p0_13_data_check.json")

N_DEV = 200
LO, HI = 1, 50
SEED = 20261205      # 与 P0.11/P0.12 相同，保证 add/sub/state 数据一致
SMALL_EXTRA = 4

KEYS7 = ["V0", "V1", "V2", "V3", "H1", "H3", "H4"]
KEYS_LIST = ["L0", "L1", "L2", "L3", "L4", "L5", "L6"]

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
# ---- 7 种列表模板 ----
LIST_T = {
    "L0": ("列表初始为 [%(x)d,%(y)d,%(z)d]。删除第 3 个元素。"
           "输出操作后的完整列表，元素用逗号分隔，例如 3,7,1 或 3,7,1,5。"),
    "L1": ("列表初始为[%(x)d,%(y)d,%(z)d]。删除第3个元素。"
           "输出操作后的完整列表，元素用逗号分隔。"),
    "L2": ("删除第 3 个元素。列表初始为 [%(x)d,%(y)d,%(z)d]。"
           "输出操作后的完整列表，元素用逗号分隔。"),
    "L3": ("列表初始为 [%(x)d,%(y)d,%(z)d]。删除第 2 个元素。"
           "输出操作后的完整列表，元素用逗号分隔。"),
    "L4": ("列表初始为 [%(x)d,%(y)d,%(z)d]。删除第 1 个元素。"
           "输出操作后的完整列表，元素用逗号分隔。"),
    "L5": ("列表初始为 [%(x)d,%(y)d,%(z)d]。插入 %(w)d 作为第 2 个元素。"
           "输出操作后的完整列表，元素用逗号分隔。"),
    "L6": ("列表初始为 [%(x)d,%(y)d,%(z)d]。插入 %(w)d 作为第 1 个元素。"
           "输出操作后的完整列表，元素用逗号分隔。"),
}
# 每个模板的「期望输出元素个数」
LIST_WANT = {"L0": 2, "L1": 2, "L2": 2, "L3": 2, "L4": 2, "L5": 4, "L6": 4}

H2 = {
    "add": ("计算 %(a)d + %(b)d 是多少", {"a": 38, "b": 44}),
    "sub": ("计算 %(a)d - %(b)d 是多少", {"a": 38, "b": 44}),
    "state": ("计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。"
              "第一步 A 减 %(dA)d，第二步 B 加 %(dB)d。最后 A 和 B 分别是多少",
              {"a0": 38, "b0": 44}),
    "list": ("列表初始为 [%(x)d,%(y)d,%(z)d]。删除第 %(pos)d 个元素。"
             "输出完整列表，用逗号分隔。", {"x": 4, "y": 5, "z": 4, "pos": 2}),
}


def is_small(pair):
    return max(pair) <= 10


def deltas(a0, b0):
    return (a0 + b0) % (a0 + 1), (a0 * b0) % 6


def elems(a, b):
    """(x, y, z, w)"""
    return a, b, (a * b) % HI + 1, (a + b) % HI + 1


def list_answer(k, x, y, z, w):
    """按模板计算 (答案, 答案元素数)"""
    seq = [x, y, z]
    if k in ("L0", "L1", "L2"):     # 删第 3 个
        out = seq[:2]
    elif k == "L3":                  # 删第 2 个
        out = [seq[0], seq[2]]
    elif k == "L4":                  # 删第 1 个
        out = [seq[1], seq[2]]
    elif k == "L5":                  # 插入为第 2 个
        out = [seq[0], w, seq[1], seq[2]]
    elif k == "L6":                  # 插入为第 1 个
        out = [w, seq[0], seq[1], seq[2]]
    else:
        raise ValueError(k)
    return ",".join(str(v) for v in out), len(out)


def main():
    vocab = set(json.load(open(VOCAB, encoding="utf-8"))["tokens"])

    pr = {"a": 38, "b": 44}
    dA, dB = deltas(38, 44)
    prs = {"a0": 38, "b0": 44, "dA": dA, "dB": dB}
    prl = {"x": 4, "y": 5, "z": 4, "w": 9, "pos": 2}

    asserts = []
    for k in KEYS7:
        for task, tbl, p in (("add", ADD_T, pr), ("sub", SUB_T, pr),
                             ("state", STATE_T, prs)):
            s = tbl[k] % p
            miss = sorted(c for c in set(s) if c not in vocab)
            asserts.append({"task": task, "key": k, "missing": miss})
            if miss:
                raise SystemExit("%s/%s 缺字 %s" % (task, k, miss))
    for k in KEYS_LIST:
        s = LIST_T[k] % prl
        miss = sorted(c for c in set(s) if c not in vocab)
        # 答案字符也要检查
        ans, _ = list_answer(k, 4, 5, 4, 9)
        miss_ans = sorted(c for c in set(ans) if c not in vocab)
        asserts.append({"task": "list", "key": k, "missing": miss,
                        "missing_answer": miss_ans})
        if miss or miss_ans:
            raise SystemExit("list/%s 缺字 %s / 答案缺字 %s" % (k, miss, miss_ans))
    for task, (tmpl, p0) in H2.items():
        p = dict(p0)
        if task == "state":
            p.update({"dA": dA, "dB": dB})
        s = tmpl % p
        miss = sorted(c for c in set(s) if c not in vocab)
        asserts.append({"task": task, "key": "H2", "missing": miss})
        if miss:
            raise SystemExit("%s/H2 缺字 %s" % (task, miss))
    print("字符断言: %d 个模板（含 4 个 H2）全部通过" % len(asserts))

    all_pairs = [(a, b) for a in range(LO, HI + 1) for b in range(LO, HI + 1)]
    small_pairs = [p for p in all_pairs if is_small(p)]
    rng = random.Random(SEED)

    dev = []
    taken = set()
    for p in rng.sample(small_pairs, 30):
        dev.append(p)
        taken.add(p)
    rest = [p for p in all_pairs if p not in taken]
    dev += rng.sample(rest, N_DEV - len(dev))
    assert len(dev) == N_DEV and len(set(dev)) == N_DEV

    def interleave(seq):
        rng.shuffle(seq)
        n = len(seq)
        st = n // 7 if n % 7 else 7
        while gcd(st, n) != 1:
            st += 1
        return [seq[(i * st) % n] for i in range(n)]

    rows = []
    n_small = 0

    for task, tbl, op in (("add", ADD_T, "+"), ("sub", SUB_T, "-")):
        for k in KEYS7:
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
                rows.append({"prompt": tbl[k] % {"a": a, "b": b},
                             "answer": str(ans), "task": task, "tmpl_id": k,
                             "steps": 1, "split": "train",
                             "id": "p13-%s-%s-%06d" % (task, k, i)})

    for k in KEYS7:
        order = interleave(list(all_pairs))
        for i, (a0, b0) in enumerate(order):
            dA_, dB_ = deltas(a0, b0)
            rows.append({"prompt": STATE_T[k] % {"a0": a0, "b0": b0,
                                                 "dA": dA_, "dB": dB_},
                         "answer": "%d,%d" % (a0 - dA_, b0 + dB_),
                         "task": "state", "tmpl_id": k, "steps": 2,
                         "split": "train",
                         "id": "p13-state-%s-%06d" % (k, i)})

    for k in KEYS_LIST:
        order = interleave(list(all_pairs))
        for i, (a, b) in enumerate(order):
            x, y, z, w = elems(a, b)
            ans, _ = list_answer(k, x, y, z, w)
            rows.append({"prompt": LIST_T[k] % {"x": x, "y": y, "z": z, "w": w},
                         "answer": ans, "task": "list", "tmpl_id": k,
                         "steps": 1, "split": "train",
                         "id": "p13-list-%s-%06d" % (k, i)})

    rng.shuffle(rows)
    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dev_rows = []
    for k in KEYS7:
        for (a, b) in dev:
            dev_rows.append({"prompt": ADD_T[k] % {"a": a, "b": b},
                             "answer": str(a + b), "task": "add", "tmpl_id": k,
                             "split": "dev", "id": "p13dev-add-%s" % k})
            dev_rows.append({"prompt": SUB_T[k] % {"a": a, "b": b},
                             "answer": str(a - b), "task": "sub", "tmpl_id": k,
                             "split": "dev", "id": "p13dev-sub-%s" % k})
            dA_, dB_ = deltas(a, b)
            dev_rows.append({"prompt": STATE_T[k] % {"a0": a, "b0": b,
                                                     "dA": dA_, "dB": dB_},
                             "answer": "%d,%d" % (a - dA_, b + dB_),
                             "task": "state", "tmpl_id": k, "steps": 2,
                             "split": "dev", "id": "p13dev-state-%s" % k})
    for k in KEYS_LIST:
        for (a, b) in dev:
            x, y, z, w = elems(a, b)
            ans, _ = list_answer(k, x, y, z, w)
            dev_rows.append({"prompt": LIST_T[k] % {"x": x, "y": y, "z": z, "w": w},
                             "answer": ans, "task": "list", "tmpl_id": k,
                             "split": "dev", "id": "p13dev-list-%s" % k})
    rng.shuffle(dev_rows)
    with open(DEV_OUT, "w", encoding="utf-8") as f:
        for r in dev_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    task_mix = Counter(r["task"] for r in rows)
    ans_len = Counter((r["tmpl_id"], len(r["answer"].split(",")))
                      for r in rows if r["task"] == "list")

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
        "experiment": "P0.13 数据 · 7 种列表模板（含插入/删中间）+ 加减状态",
        "list_templates": {
            k: {"template": LIST_T[k], "want_elems": LIST_WANT[k],
                "task_desc": {
                    "L0": "删最后（复制+截断，低）", "L1": "去空格（低）",
                    "L2": "词序调换（低）", "L3": "删中间第2个（需定位，中）",
                    "L4": "删第一个（需定位，中）",
                    "L5": "插入为第2个（定位+插入，高）",
                    "L6": "插入为第1个（定位+插入，高）"}[k]}
            for k in KEYS_LIST},
        "list_answer_lengths": {"%s_%d" % k: v for k, v in sorted(ans_len.items())},
        "volume": {
            "train_rows": len(rows), "dev_rows": len(dev_rows),
            "add_rows": task_mix["add"], "sub_rows": task_mix["sub"],
            "state_rows": task_mix["state"], "list_rows": task_mix["list"],
            "user_estimate": 70000,
            "rule_A_2epoch_steps": 2 * len(rows),
            "epochs_at_140000": round(140000 / len(rows), 2),
        },
        "shuffle": {"first_20_a": a_vals[:20], "a_decreasing": desc_cnt,
                    "a_decreasing_pct": round(100 * desc_cnt / max(1, len(a_vals) - 1), 1),
                    "verdict": ("已打散" if desc_cnt > 0.2 * (len(a_vals) - 1)
                                else "警告：疑似升序")},
        "heldout_H2": {t: v[0] for t, v in H2.items()},
        "char_assertions": "全部通过（%d 个模板）" % len(asserts),
    }
    json.dump(check, open(CHECK_OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("train %d (add %d + sub %d + state %d + list %d) | dev %d"
          % (len(rows), task_mix["add"], task_mix["sub"],
             task_mix["state"], task_mix["list"], len(dev_rows)))
    print("列表答案长度分布:", dict(ans_len))
    print("规则 A 需 %d 步；140000 步 = %.2f epoch"
          % (2 * len(rows), 140000 / len(rows)))
    print("打散: a 递减 %.1f%% -> %s"
          % (check["shuffle"]["a_decreasing_pct"], check["shuffle"]["verdict"]))
    print("-> simple_train_asls_full.jsonl / simple_dev_asls_full.jsonl / v2_p0_13_data_check.json")


if __name__ == "__main__":
    main()
