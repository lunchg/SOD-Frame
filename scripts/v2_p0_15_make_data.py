"""P0.15 数据生成：插入类「位置显式监督」（删除/add/sub/state 与 P0.14 一模一样）

设计（用户 2026-12-02 定）：
  唯一改动 = 插入类的答案格式：
      P0.14: "4,9,5,4"
      P0.15: "插入第 2 个，4,9,5,4"     <- 先显式说出插入到第几个，再给 4 元素列表
  用户原文为「插入到第 N 个，」，但 `到` 不在 108 token 词表（且约束不换 BPE/不动词表），
  这里按 P0.14 处理 T5/T6 的同一先例，改成词表内等价措辞「插入第 N 个，」。

  ★ 只重生成插入那 12 个组合（3 位置 x 4 措辞 x 300 条 = 3600 行），
    删除 12 组合、add/sub/state 全部沿用 P0.14（同 SEED=20261205、同一 rng 消耗顺序）。
    因此除插入行的 answer 外，本文件应与 simple_train_p14.jsonl **逐行逐字段一致**；
    脚本内置断言，不一致直接报错退出。

总数据量：add 20300 + sub 20300 + state 17500 + list 7200 = 65300 条

输出：
  runs/simple_train_p15.jsonl
  runs/v2_p0_15_data_check.json
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter
from math import gcd

RUNS = r"D:\SeaCoT\runs"
VOCAB = os.path.join(RUNS, "sod_v1_vocab.json")
TRAIN_OUT = os.path.join(RUNS, "simple_train_p15.jsonl")
CHECK_OUT = os.path.join(RUNS, "v2_p0_15_data_check.json")
REF_P14 = os.path.join(RUNS, "simple_train_p14.jsonl")

LO, HI = 1, 50
SEED = 20261205          # 与 P0.11/P0.12/P0.13/P0.14 相同 -> add/sub/state 数据一致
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

TAILS = {
    "T1": "输出完整列表，用逗号分隔。",
    "T2": "输出操作后的完整列表，元素用逗号分隔。",
    "T3": "输出完整列表。",
    "T4": "元素用逗号分隔。",
}
HELDOUT_TAILS = {
    "T5": "输出操作后的列表，用逗号分隔。",
    "T6": "操作后的列表是什么？用逗号分隔。",
}
OPS = ["del", "ins"]
POSITIONS = [1, 2, 3]

INS_PREFIX = "插入第 %d 个，"      # 用户原文「插入到第 N 个，」缺 `到`（不在词表）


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
    """返回 (整串答案, 列表部分元素数)。

    插入类整串 = "插入第 N 个，" + 4 元素列表（P0.15 唯一改动）。
    """
    if op == "del":
        rest = [v for i, v in enumerate([x, y, z], start=1) if i != pos]
        return ",".join(str(v) for v in rest), len(rest)
    rest = [x, y, z]
    rest.insert(pos - 1, w)
    lst = ",".join(str(v) for v in rest)
    return (INS_PREFIX % pos) + lst, len(rest)


def main():
    vocab = set(json.load(open(VOCAB, encoding="utf-8"))["tokens"])

    # ---- 字符断言：6 种措辞 x 2 操作 x 3 位置 + 插入答案前缀 ----
    probes = []
    for op in OPS:
        for pos in POSITIONS:
            for tk, tail in {**TAILS, **HELDOUT_TAILS}.items():
                probes.append((op, pos, tk, list_prompt(op, pos, tail, 16, 28, 49, 45)))
    for pos in POSITIONS:
        probes.append(("ins", pos, "ANSWER_PREFIX", INS_PREFIX % pos))
    missing = {}
    for op, pos, tk, s in probes:
        miss = sorted(c for c in set(s) if c not in vocab)
        if miss:
            missing["%s_%d_%s" % (op, pos, tk)] = miss
    if missing:
        raise SystemExit("缺字: %s" % missing)
    print("字符断言: %d 个测点（含插入答案前缀）全部可编码" % len(probes))

    all_pairs = [(a, b) for a in range(LO, HI + 1) for b in range(LO, HI + 1)]
    rng = random.Random(SEED)

    # ★ 与 P0.14 相同的 rng 消耗顺序：先抽 dev 配对（本脚本不使用，但必须消耗，
    #   否则后面的 add/sub/state/列表抽样与 P0.14 不同，逐行比对会失败）。
    small_pairs = [p for p in all_pairs if is_small(p)]
    _dev = []
    _taken = set()
    for p in rng.sample(small_pairs, 30):
        _dev.append(p)
        _taken.add(p)
    _rest = [p for p in all_pairs if p not in _taken]
    _dev += rng.sample(_rest, 200 - len(_dev))

    def interleave(seq):
        rng.shuffle(seq)
        n = len(seq)
        st = n // 7 if n % 7 else 7
        while gcd(st, n) != 1:
            st += 1
        return [seq[(i * st) % n] for i in range(n)]

    rows = []
    n_small = 0

    # ---- add/sub/state：与 P0.14 完全相同的 rng 消耗顺序 ----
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

    # ---- 列表：2 操作 x 3 位置 x 4 措辞 = 24 组合 x 300（rng 顺序与 P0.14 相同）----
    combo_stats = {}
    for op in OPS:
        for pos in POSITIONS:
            for tk, tail in TAILS.items():
                sample = rng.sample(all_pairs, N_PER_LIST_COMBO)
                ck = "%s_p%d_%s" % (op, pos, tk)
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
                x0, y0, z0, w0 = legal(*sample[0])
                combo_stats[ck] = {"n": len(sample),
                                   "answer_len": dict(ans_lens),
                                   "example": (list_prompt(op, pos, tail, x0, y0, z0, w0),
                                               list_answer(op, pos, x0, y0, z0, w0)[0])}

    rng.shuffle(rows)
    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 与 P0.14 逐行比对（同种子应完全一致，除插入 answer）----
    ref = [json.loads(x) for x in open(REF_P14, encoding="utf-8")]
    if len(ref) != len(rows):
        raise SystemExit("行数不一致: p14=%d p15=%d" % (len(ref), len(rows)))
    id_mismatch = sum(1 for a, b in zip(ref, rows) if a["id"] != b["id"])
    changed_non_ins = 0
    ins_changed = 0
    prefix_bad = 0
    for a, b in zip(ref, rows):
        if a["task"] == "list" and a.get("op") == "ins":
            if b["answer"] == a["answer"]:
                changed_non_ins += 1          # 插入行答案未变 -> 异常
            elif not b["answer"].startswith(INS_PREFIX % a["pos"]):
                prefix_bad += 1
            else:
                ins_changed += 1
            # 除 answer 外其它字段必须一致
            if {k: v for k, v in a.items() if k != "answer"} != \
                    {k: v for k, v in b.items() if k != "answer"}:
                changed_non_ins += 1
        else:
            if a != b:
                changed_non_ins += 1
    if id_mismatch or changed_non_ins or prefix_bad or ins_changed != 3600:
        raise SystemExit("与 P0.14 不一致: id_mismatch=%d non_ins_changed=%d "
                         "prefix_bad=%d ins_changed=%d"
                         % (id_mismatch, changed_non_ins, prefix_bad, ins_changed))
    print("与 P0.14 逐行比对: id 全同, 非插入行 100%% 相同, 插入行 %d 条改为前缀格式"
          % ins_changed)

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

    ins_ans = [r["answer"] for r in rows if r.get("op") == "ins"]
    ans_len_stats = Counter(len(r["answer"]) for r in rows if r["task"] == "list")

    check = {
        "experiment": "P0.15 数据 · 插入位置显式监督（删除/add/sub/state 沿用 P0.14）",
        "design": {
            "ops": OPS, "positions": POSITIONS,
            "train_tails": TAILS, "heldout_tails": HELDOUT_TAILS,
            "combos": len(OPS) * len(POSITIONS) * len(TAILS),
            "per_combo": N_PER_LIST_COMBO,
            "list_rows": task_mix["list"],
            "insertion_answer_format": "插入第 N 个，<4 元素列表>",
            "deletion_answer_format": "<剩余元素列表>（与 P0.14 相同）",
            "only_change": ("插入行的 answer 增加显式位置前缀；"
                            "删除 12 组合与 add/sub/state 全部沿用 P0.14（同 SEED）"),
        },
        "prefix_wording_conflict": {
            "user_text": "插入到第 N 个，",
            "missing_chars": sorted(c for c in "插入到第 个，" if c not in vocab),
            "resolution": "`到` 不在 108 token 词表且约束不换 BPE -> 用词表内等价措辞「插入第 N 个，」",
        },
        "legality": {
            "generator": "x=a, y=b, z=(a*b)%50+1, w=(a+b)%50+1, (a,b) in 1..50^2",
            "illegal_rows": bad,
            "verdict": "全部合法" if bad == 0 else "存在非法三元组",
        },
        "volume": {
            "train_rows": len(rows),
            "add_rows": task_mix["add"], "sub_rows": task_mix["sub"],
            "state_rows": task_mix["state"], "list_rows": task_mix["list"],
            "ins_rows": sum(1 for r in rows if r.get("op") == "ins"),
            "epochs_at_100000": round(100000 / len(rows), 2),
            "epochs_at_180000_total": round(180000 / len(rows), 2),
            "note": ("从 P0.14 总 80000 步续训 100000 步（相对），"
                     "即总 180000 步 = 2.76 epoch；用 L7 早停曲线选步数"),
        },
        "comparison_with_p14": {
            "row_count_same": len(ref) == len(rows),
            "id_order_identical": id_mismatch == 0,
            "non_ins_rows_identical": changed_non_ins == 0,
            "ins_rows_reformatted": ins_changed,
            "verdict": "与 P0.14 逐行一致（仅插入 answer 变）",
        },
        "answer_length_chars": dict(sorted(ans_len_stats.items())),
        "insertion_examples": ins_ans[:5],
        "combo_stats": combo_stats,
        "shuffle": {"first_20_a": a_vals[:20], "a_decreasing": desc,
                    "a_decreasing_pct": round(100 * desc / max(1, len(a_vals) - 1), 1),
                    "verdict": ("已打散" if desc > 0.2 * (len(a_vals) - 1)
                                else "警告：疑似升序")},
    }
    json.dump(check, open(CHECK_OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("train %d (add %d + sub %d + state %d + list %d) | ins %d"
          % (len(rows), task_mix["add"], task_mix["sub"],
             task_mix["state"], task_mix["list"], check["volume"]["ins_rows"]))
    print("100000 步 = %.2f epoch" % (100000 / len(rows)))
    print("打散: a 递减 %.1f%% -> %s"
          % (check["shuffle"]["a_decreasing_pct"], check["shuffle"]["verdict"]))
    print("插入示例:", ins_ans[:3])
    print("-> simple_train_p15.jsonl / v2_p0_15_data_check.json")


if __name__ == "__main__":
    main()
