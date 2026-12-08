"""P0.14 数据生成：列表「位置-模板解耦」+ 措辞变体（add/sub/state 保持 P0.13）

设计（用户 2026-12-01 定）：
  维度 操作：删除 / 插入            2 种
       位置：第 1 / 2 / 3 个         每个操作承载全部 3 个位置（打破位置-模板共线）
       措辞：4 种输出指令            含 P0.13 失败的「完整列表 + 元素用逗号分隔」组合
  组合 2 x 3 x 4 = 24 种，每种 300 条 -> 列表 7200 条

★ 合法三元组：x=a, y=b, z=(a*b)%50+1, w=(a+b)%50+1，(a,b) ∈ 1..50^2。
  固定列表/测试列表一律从生成器产出，不手工指定（P0.13 的 [4,5,4] z=4 是非法的）。

★ L7 第 5 种留出措辞（不参与训练）：
  用户原文「把操作后的列表列出来，用逗号分开」含 `把` `来` `开` —— 均不在词表。
  约束「不换 BPE」-> 改用词表内字符的等价措辞：
      T5 = "输出操作后的列表，用逗号分隔。"        （比 T2 少了「完整」）
      T6 = "操作后的列表是什么？用逗号分隔。"     （换句式，备用）
  两者都与 T1–T4 不同，可作未见措辞测点。

总数据量：add 20300 + sub 20300 + state 17500 + list 7200 = 65300 条

输出：
  runs/simple_train_p14.jsonl
  runs/simple_dev_p14.jsonl
  runs/v2_p0_14_data_check.json
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter
from math import gcd

RUNS = r"D:\SeaCoT\runs"
VOCAB = os.path.join(RUNS, "sod_v1_vocab.json")
TRAIN_OUT = os.path.join(RUNS, "simple_train_p14.jsonl")
DEV_OUT = os.path.join(RUNS, "simple_dev_p14.jsonl")
CHECK_OUT = os.path.join(RUNS, "v2_p0_14_data_check.json")

N_DEV = 200
LO, HI = 1, 50
SEED = 20261205      # 与 P0.11/P0.12/P0.13 相同 -> add/sub/state 数据一致
SMALL_EXTRA = 4
N_PER_LIST_COMBO = 300

KEYS7 = ["V0", "V1", "V2", "V3", "H1", "H3", "H4"]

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

# ---- 4 种训练措辞（只变输出指令，操作与位置独立变化）----
TAILS = {
    "T1": "输出完整列表，用逗号分隔。",
    "T2": "输出操作后的完整列表，元素用逗号分隔。",
    "T3": "输出完整列表。",
    "T4": "元素用逗号分隔。",
}
# ---- L7 留出措辞（不参与训练）----
HELDOUT_TAILS = {
    "T5": "输出操作后的列表，用逗号分隔。",
    "T6": "操作后的列表是什么？用逗号分隔。",
}
OPS = ["del", "ins"]
POSITIONS = [1, 2, 3]

H2 = {
    "add": ("计算 %(a)d + %(b)d 是多少", {"a": 38, "b": 44}),
    "sub": ("计算 %(a)d - %(b)d 是多少", {"a": 38, "b": 44}),
    "state": ("计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。"
              "第一步 A 减 %(dA)d，第二步 B 加 %(dB)d。最后 A 和 B 分别是多少",
              {"a0": 38, "b0": 44}),
    "list": ("列表初始为 [%(x)d,%(y)d,%(z)d]。删除第 %(pos)d 个元素。"
             "输出列表，用逗号分隔。", {"x": 16, "y": 28, "z": 49, "pos": 2}),
}


def is_small(pair):
    return max(pair) <= 10


def deltas(a0, b0):
    return (a0 + b0) % (a0 + 1), (a0 * b0) % 6


def legal(a, b):
    """生成器产出的合法 (x, y, z, w)"""
    return a, b, (a * b) % HI + 1, (a + b) % HI + 1


def list_prompt(op, pos, tail, x, y, z, w):
    if op == "del":
        head = "列表初始为 [%d,%d,%d]。删除第 %d 个元素。" % (x, y, z, pos)
    else:
        head = "列表初始为 [%d,%d,%d]。插入 %d 作为第 %d 个元素。" % (x, y, z, w, pos)
    return head + tail


def list_answer(op, pos, x, y, z, w):
    if op == "del":
        rest = [v for i, v in enumerate([x, y, z], start=1) if i != pos]
    else:
        rest = [x, y, z]
        rest.insert(pos - 1, w)
    return ",".join(str(v) for v in rest), len(rest)


def main():
    vocab = set(json.load(open(VOCAB, encoding="utf-8"))["tokens"])

    # ---- 字符断言（含留出措辞）----
    probes = []
    for op in OPS:
        for pos in POSITIONS:
            for tk, tail in {**TAILS, **HELDOUT_TAILS}.items():
                prompts = list_prompt(op, pos, tail, 16, 28, 49, 44)
                probes.append((op, pos, tk, prompts))
    missing = {}
    for op, pos, tk, s in probes:
        miss = sorted(c for c in set(s) if c not in vocab)
        if miss:
            missing["%s_%d_%s" % (op, pos, tk)] = miss
    if missing:
        raise SystemExit("缺字: %s" % missing)
    print("字符断言: 6 种措辞 x 2 操作 x 3 位置 = %d 个提示全部可编码"
          % len(probes))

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
    assert len(dev) == N_DEV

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
                             "id": "p14-%s-%s-%06d" % (task, k, i)})

    for k in KEYS7:
        order = interleave(list(all_pairs))
        for i, (a0, b0) in enumerate(order):
            dA, dB = deltas(a0, b0)
            rows.append({"prompt": STATE_T[k] % {"a0": a0, "b0": b0,
                                                 "dA": dA, "dB": dB},
                         "answer": "%d,%d" % (a0 - dA, b0 + dB),
                         "task": "state", "tmpl_id": k, "steps": 2,
                         "split": "train",
                         "id": "p14-state-%s-%06d" % (k, i)})

    # ---- 列表：2 操作 x 3 位置 x 4 措辞 = 24 组合 x 300 ----
    combo_stats = {}
    for op in OPS:
        for pos in POSITIONS:
            for tk, tail in TAILS.items():
                sample = rng.sample(all_pairs, N_PER_LIST_COMBO)
                ck = "%s_p%d_%s" % (op, pos, tk)
                lens = Counter()
                ans_lens = Counter()
                for i, (a, b) in enumerate(sample):
                    x, y, z, w = legal(a, b)
                    ans, alen = list_answer(op, pos, x, y, z, w)
                    ans_lens[alen] += 1
                    rows.append({"prompt": list_prompt(op, pos, tail, x, y, z, w),
                                 "answer": ans, "task": "list", "tmpl_id": ck,
                                 "op": op, "pos": pos, "tail": tk,
                                 "steps": 1, "split": "train",
                                 "id": "p14-list-%s-%06d" % (ck, i)})
                combo_stats[ck] = {"n": len(sample),
                                   "answer_len": dict(ans_lens),
                                   "example": (list_prompt(op, pos, tail, *legal(*sample[0])),
                                               list_answer(op, pos, *legal(*sample[0]))[0])}

    rng.shuffle(rows)
    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- dev（add/sub/state 7 模板 x 200；list 24 组合 x 20）----
    dev_rows = []
    for k in KEYS7:
        for (a, b) in dev:
            dev_rows.append({"prompt": ADD_T[k] % {"a": a, "b": b},
                             "answer": str(a + b), "task": "add", "tmpl_id": k,
                             "split": "dev", "id": "p14dev-add-%s" % k})
            dev_rows.append({"prompt": SUB_T[k] % {"a": a, "b": b},
                             "answer": str(a - b), "task": "sub", "tmpl_id": k,
                             "split": "dev", "id": "p14dev-sub-%s" % k})
            dA, dB = deltas(a, b)
            dev_rows.append({"prompt": STATE_T[k] % {"a0": a, "b0": b,
                                                     "dA": dA, "dB": dB},
                             "answer": "%d,%d" % (a - dA, b + dB),
                             "task": "state", "tmpl_id": k, "steps": 2,
                             "split": "dev", "id": "p14dev-state-%s" % k})
    dev_list = rng.sample(all_pairs, 20)
    for op in OPS:
        for pos in POSITIONS:
            for tk, tail in TAILS.items():
                ck = "%s_p%d_%s" % (op, pos, tk)
                for i, (a, b) in enumerate(dev_list):
                    x, y, z, w = legal(a, b)
                    ans, _ = list_answer(op, pos, x, y, z, w)
                    dev_rows.append({"prompt": list_prompt(op, pos, tail, x, y, z, w),
                                     "answer": ans, "task": "list", "tmpl_id": ck,
                                     "op": op, "pos": pos, "tail": tk,
                                     "split": "dev", "id": "p14dev-list-%s" % ck})
    rng.shuffle(dev_rows)
    with open(DEV_OUT, "w", encoding="utf-8") as f:
        for r in dev_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    task_mix = Counter(r["task"] for r in rows)

    # ---- 合法性检查：所有列表输入都必须是生成器产出 ----
    legal_map = {}
    for a, b in all_pairs:
        x, y, z, w = legal(a, b)
        legal_map[(x, y, z)] = w
    bad = 0
    for r in rows:
        if r["task"] != "list":
            continue
        seg = r["prompt"].split("[")[1].split("]")[0]
        t = tuple(int(v) for v in seg.split(","))
        if t not in legal_map:
            bad += 1
    print("非法三元组条数（应为 0）:", bad)

    def first_int(prompt):
        digits = []
        for ch in prompt:
            if ch.isdigit():
                digits.append(ch)
            elif digits:
                break
        return int("".join(digits)) if digits else None
    a_vals = [v for v in (first_int(r["prompt"]) for r in rows) if v is not None]
    desc = sum(1 for i in range(1, len(a_vals)) if a_vals[i] < a_vals[i - 1])

    check = {
        "experiment": "P0.14 数据 · 列表位置-模板解耦 + 措辞变体",
        "design": {
            "ops": OPS, "positions": POSITIONS,
            "train_tails": TAILS, "heldout_tails": HELDOUT_TAILS,
            "combos": len(OPS) * len(POSITIONS) * len(TAILS),
            "per_combo": N_PER_LIST_COMBO,
            "list_rows": sum(1 for r in rows if r["task"] == "list"),
            "key_point": ("位置与措辞**交叉组合**（每个操作承载全部 3 个位置 x 4 种措辞），"
                          "打破 P0.13 的「位置-模板共线」"),
        },
        "heldout_tail_conflict": {
            "user_text": "把操作后的列表列出来，用逗号分开",
            "missing_chars": ["把", "来", "开"],
            "resolution": ("词表无这三字且约束为不换 BPE -> 改用词表内等价措辞 T5/T6"),
        },
        "legality": {
            "generator": "x=a, y=b, z=(a*b)%50+1, w=(a+b)%50+1, (a,b) in 1..50^2",
            "illegal_rows": bad,
            "verdict": "全部合法" if bad == 0 else "存在非法三元组",
        },
        "volume": {
            "train_rows": len(rows), "dev_rows": len(dev_rows),
            "add_rows": task_mix["add"], "sub_rows": task_mix["sub"],
            "state_rows": task_mix["state"], "list_rows": task_mix["list"],
            "epochs_at_100000": round(100000 / len(rows), 2),
            "rule_A_2epoch": 2 * len(rows),
            "note": ("用户指定 100000 步（1.53 epoch）以控过拟合；"
                     "规则 A 的 2 epoch 对应 130600 步，本轮有意不取满"),
        },
        "combo_stats": combo_stats,
        "shuffle": {"first_20_a": a_vals[:20], "a_decreasing": desc,
                    "a_decreasing_pct": round(100 * desc / max(1, len(a_vals) - 1), 1),
                    "verdict": ("已打散" if desc > 0.2 * (len(a_vals) - 1)
                                else "警告：疑似升序")},
        "heldout_H2": {t: v[0] for t, v in H2.items()},
    }
    json.dump(check, open(CHECK_OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("train %d (add %d + sub %d + state %d + list %d) | dev %d"
          % (len(rows), task_mix["add"], task_mix["sub"],
             task_mix["state"], task_mix["list"], len(dev_rows)))
    print("100000 步 = %.2f epoch" % (100000 / len(rows)))
    print("打散: a 递减 %.1f%% -> %s"
          % (check["shuffle"]["a_decreasing_pct"], check["shuffle"]["verdict"]))
    print("示例:", combo_stats["del_p2_T2"]["example"])
    print("-> simple_train_p14.jsonl / simple_dev_p14.jsonl / v2_p0_14_data_check.json")


if __name__ == "__main__":
    main()
