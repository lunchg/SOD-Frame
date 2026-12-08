"""P0.12 数据生成：加法 + 减法 + 状态跟踪 + 列表（最小版）

列表任务（用户 2026-12-01 定，最小版）：
  长度 3 的列表，删除第 3 个（只删最后，不删中间，不插入）
  输入 `[4,5,4]` 删第 3 个 -> 输出 `4,5`
  3 种模板；共 2500 组合

★ 与用户口径的偏离（说明理由）★
  用户写「4 任务 × 3 模板 × 2500 ≈ 50000 条，2 epoch = 100000 步」。
  但加法/减法/状态在 P0.11 已经是 **7 模板**（以保证跨轮「保持」判据可比），
  若这次砍到 3 模板，「加法保持 >80%」就与 P0.11 的 89.0% 不可比。
  -> 加减/状态**沿用 P0.11 完全相同的配方与随机种子**（同数据），列表新增 3 模板。
     合计 = 20300 + 20300 + 17500 + 7500 = 65600 行。
     按规则 A（行数 × 2）应为 131200 步；实跑按用户给的 100000 步（1.52 epoch）。

输出：
  runs/simple_train_asls.jsonl
  runs/simple_dev_asls.jsonl
  runs/v2_p0_12_data_check.json
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter
from math import gcd

RUNS = r"D:\SeaCoT\runs"
VOCAB = os.path.join(RUNS, "sod_v1_vocab.json")
TRAIN_OUT = os.path.join(RUNS, "simple_train_asls.jsonl")
DEV_OUT = os.path.join(RUNS, "simple_dev_asls.jsonl")
CHECK_OUT = os.path.join(RUNS, "v2_p0_12_data_check.json")

N_DEV = 200
LO, HI = 1, 50
SEED = 20261205      # 与 P0.11 相同：保证 add/sub/state 数据完全一致
SMALL_EXTRA = 4

KEYS7 = ["V0", "V1", "V2", "V3", "H1", "H3", "H4"]
KEYS_LIST = ["L0", "L1", "L2"]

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
LIST_T = {
    "L0": ("列表初始为 [%(x)d,%(y)d,%(z)d]。删除第 3 个元素。"
           "输出操作后的完整列表，元素用逗号分隔，例如 3,7,1 或 3,7,1,5。"),
    "L1": ("列表初始为[%(x)d,%(y)d,%(z)d]。删除第3个元素。"
           "输出操作后的完整列表，元素用逗号分隔。"),
    "L2": ("删除第 3 个元素。列表初始为 [%(x)d,%(y)d,%(z)d]。"
           "输出操作后的完整列表，元素用逗号分隔。"),
}
# H2 留出（不参与训练）
H2 = {
    "add": ("计算 %(a)d + %(b)d 是多少", {"a": 38, "b": 44}),
    "sub": ("计算 %(a)d - %(b)d 是多少", {"a": 38, "b": 44}),
    "state": ("计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。"
              "第一步 A 减 %(dA)d，第二步 B 加 %(dB)d。最后 A 和 B 分别是多少",
              {"a0": 38, "b0": 44}),
    "list": ("列表初始为 [%(x)d,%(y)d,%(z)d]。删除第 3 个元素。"
             "输出完整列表，元素用逗号分隔。", {"x": 4, "y": 5, "z": 4}),
}


def is_small(pair):
    return max(pair) <= 10


def deltas(a0, b0):
    return (a0 + b0) % (a0 + 1), (a0 * b0) % 6


def list_triple(a, b):
    """由 (a,b) 生成 2500 个唯一三元组，第 3 个元素由 (a,b) 决定。"""
    z = (a * b) % HI + 1
    return a, b, z


def main():
    vocab = set(json.load(open(VOCAB, encoding="utf-8"))["tokens"])

    # ---- 字符断言 ----
    asserts = []
    pr = {"a": 38, "b": 44}
    dA, dB = deltas(38, 44)
    prs = {"a0": 38, "b0": 44, "dA": dA, "dB": dB}
    prl = {"x": 4, "y": 5, "z": 4}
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
        asserts.append({"task": "list", "key": k, "missing": miss})
        if miss:
            raise SystemExit("list/%s 缺字 %s" % (k, miss))
    for task, (tmpl, p0) in H2.items():
        p = dict(p0)
        if task == "state":
            dd = deltas(38, 44)
            p.update({"dA": dd[0], "dB": dd[1]})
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
    neg = 0

    # ---- add / sub（与 P0.11 完全一致）----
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
                if ans < 0:
                    neg += 1
                rows.append({"prompt": tbl[k] % {"a": a, "b": b},
                             "answer": str(ans), "task": task, "tmpl_id": k,
                             "steps": 1, "split": "train",
                             "id": "p12-%s-%s-%06d" % (task, k, i)})

    # ---- state（与 P0.11 完全一致）----
    for k in KEYS7:
        order = interleave(list(all_pairs))
        for i, (a0, b0) in enumerate(order):
            dA_, dB_ = deltas(a0, b0)
            rows.append({"prompt": STATE_T[k] % {"a0": a0, "b0": b0,
                                                 "dA": dA_, "dB": dB_},
                         "answer": "%d,%d" % (a0 - dA_, b0 + dB_),
                         "task": "state", "tmpl_id": k, "steps": 2,
                         "split": "train",
                         "id": "p12-state-%s-%06d" % (k, i)})

    # ---- list（3 模板 × 2500）----
    for k in KEYS_LIST:
        order = interleave(list(all_pairs))
        for i, (a, b) in enumerate(order):
            x, y, z = list_triple(a, b)
            rows.append({"prompt": LIST_T[k] % {"x": x, "y": y, "z": z},
                         "answer": "%d,%d" % (x, y),
                         "task": "list", "tmpl_id": k, "steps": 1,
                         "split": "train",
                         "id": "p12-list-%s-%06d" % (k, i)})

    rng.shuffle(rows)
    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- dev ----
    dev_rows = []
    for k in KEYS7:
        for (a, b) in dev:
            dev_rows.append({"prompt": ADD_T[k] % {"a": a, "b": b},
                             "answer": str(a + b), "task": "add", "tmpl_id": k,
                             "split": "dev", "id": "p12dev-add-%s" % k})
            dev_rows.append({"prompt": SUB_T[k] % {"a": a, "b": b},
                             "answer": str(a - b), "task": "sub", "tmpl_id": k,
                             "split": "dev", "id": "p12dev-sub-%s" % k})
            dA_, dB_ = deltas(a, b)
            dev_rows.append({"prompt": STATE_T[k] % {"a0": a, "b0": b,
                                                     "dA": dA_, "dB": dB_},
                             "answer": "%d,%d" % (a - dA_, b + dB_),
                             "task": "state", "tmpl_id": k, "steps": 2,
                             "split": "dev", "id": "p12dev-state-%s" % k})
    for k in KEYS_LIST:
        for (a, b) in dev:
            x, y, z = list_triple(a, b)
            dev_rows.append({"prompt": LIST_T[k] % {"x": x, "y": y, "z": z},
                             "answer": "%d,%d" % (x, y), "task": "list",
                             "tmpl_id": k, "split": "dev",
                             "id": "p12dev-list-%s" % k})
    rng.shuffle(dev_rows)
    with open(DEV_OUT, "w", encoding="utf-8") as f:
        for r in dev_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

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

    # 列表三元组唯一性
    triples = set()
    for r in rows:
        if r["task"] != "list":
            continue
        s = r["prompt"].split("[")[1].split("]")[0]
        triples.add(tuple(int(x) for x in s.split(",")))

    check = {
        "experiment": "P0.12 前置确认 · 加法+减法+状态+列表（最小版）",
        "list_task": {
            "form": "长度 3 的列表，删除第 3 个（只删最后）",
            "example": "列表初始为 [4,5,4]。删除第 3 个元素。 -> 4,5",
            "templates": LIST_T,
            "template_count": len(KEYS_LIST),
            "combos": 2500,
            "triple_rule": "z = (a*b) % 50 + 1，逐 (a,b) 生成 2500 个唯一三元组",
            "unique_triples": len(triples),
            "answer_form": "首个两元素，逗号分隔（无括号）",
            "chars_ok": True,
        },
        "volume": {
            "train_rows": len(rows), "dev_rows": len(dev_rows),
            "add_rows": task_mix["add"], "sub_rows": task_mix["sub"],
            "state_rows": task_mix["state"], "list_rows": task_mix["list"],
            "user_estimate": 50000,
            "deviation": len(rows) - 50000,
            "deviation_reason": (
                "用户估 4 任务 x 3 模板 x 2500 = 50000，但加减/状态在 P0.11 已是 7 模板，"
                "砍到 3 模板会让「保持」判据与 P0.11（89.0%/79.1%/68.0%）不可比。"
                f"故加减/状态沿用 P0.11 配方（同种子同数据），列表新增 3 模板，"
                f"合计 {len(rows)} 行。"),
            "epochs_at_100000": round(100000 / len(rows), 2),
            "rule_A_2epoch_steps": 2 * len(rows),
            "actual_steps_planned": 100000,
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
    print("列表三元组唯一数:", len(triples))
    print("100000 步 = %.2f epoch（规则 A 应为 %d 步）"
          % (100000 / len(rows), 2 * len(rows)))
    print("打散: a 递减 %.1f%% -> %s"
          % (check["shuffle"]["a_decreasing_pct"], check["shuffle"]["verdict"]))
    print("-> simple_train_asls.jsonl / simple_dev_asls.jsonl / v2_p0_12_data_check.json")


if __name__ == "__main__":
    main()
