"""Synthetic multi-step task generator. All numeric ranges live in CONFIG (no magic numbers).

Tasks: arithmetic chains, 3-entity state tracking, short list operations.
Every item is deterministic given (seed, index) and carries its own CoT for distillation.
"""
from __future__ import annotations

import random

CONFIG = {
    "steps_choices": [2, 3, 4],
    "arith": {"operand_min": 1, "operand_max": 100,
              "intermediate_min": 0, "intermediate_max": 500},
    "state": {"entities": ["甲", "乙", "丙"],
              "init_min": 0, "init_max": 20,
              "transfer_min": 1, "transfer_max": 5},
    "list": {"len_min": 3, "len_max": 5, "value_min": 1, "value_max": 9,
             "ops": ["append", "pop_first", "reverse"]},
    "en_state_entities": ["A", "B", "C"],
}

EN_STATE = {"甲": "A", "乙": "B", "丙": "C"}


def _fmt_list(xs):
    return "[" + ", ".join(str(x) for x in xs) + "]"


# ---------------- arithmetic ----------------
def gen_arith(rng, steps, lang="zh"):
    cfg = CONFIG["arith"]
    cur = rng.randint(cfg["operand_min"], cfg["operand_max"])
    expr = [str(cur)]
    cot = []
    for _ in range(steps):
        chosen = None
        for _try in range(80):
            op = rng.choice(["+", "-"])
            b = rng.randint(cfg["operand_min"], cfg["operand_max"])
            new = cur + b if op == "+" else cur - b
            if cfg["intermediate_min"] <= new <= cfg["intermediate_max"]:
                chosen = (op, b, new)
                break
        if chosen is None:
            return None
        op, b, new = chosen
        expr.append("%s%d" % (op, b))
        cot.append("%d%s%d=%d" % (cur, op, b, new))
        cur = new
    if lang == "zh":
        prompt = "计算：%s。只回答最终数字。" % "".join(expr)
    else:
        prompt = "Compute: %s. Answer with the final number only." % " ".join(expr)
    return {"task": "arith", "steps": steps, "prompt": prompt,
            "cot": "；".join(cot) if lang == "zh" else "; ".join(cot),
            "answer": str(cur), "lang": lang}


# ---------------- state tracking ----------------
def gen_state(rng, steps, lang="zh"):
    cfg = CONFIG["state"]
    ents = cfg["entities"] if lang == "zh" else CONFIG["en_state_entities"]
    counts = [rng.randint(cfg["init_min"], cfg["init_max"]) for _ in ents]
    moves = []
    for _ in range(steps):
        for _try in range(80):
            g = rng.randrange(len(ents))
            r = rng.randrange(len(ents))
            if g == r or counts[g] == 0:
                continue
            amt = rng.randint(cfg["transfer_min"], min(cfg["transfer_max"], counts[g]))
            counts[g] -= amt
            counts[r] += amt
            moves.append((g, r, amt))
            break
        else:
            return None
    if lang == "zh":
        init = "，".join("%s有%d个" % (e, c) for e, c in zip(
            ents, [m for m in _initial(counts, moves)]))
        seq = "；".join("%s给%s%d个" % (ents[g], ents[r], a) for g, r, a in moves)
        prompt = "%s。%s。最后%s各有多少个？只回答三个数字，用逗号分隔。" % (
            init, seq, "、".join(ents))
        cot = "；".join("%s给%s%d个" % (ents[g], ents[r], a) for g, r, a in moves)
    else:
        init = ", ".join("%s has %d" % (e, c) for e, c in zip(
            ents, [m for m in _initial(counts, moves)]))
        seq = "; ".join("%s gives %s %d" % (ents[g], ents[r], a) for g, r, a in moves)
        prompt = "%s. %s. How many does each have at the end? Answer with three numbers separated by commas." % (init, seq)
        cot = "; ".join("%s gives %s %d" % (ents[g], ents[r], a) for g, r, a in moves)
    return {"task": "state", "steps": steps, "prompt": prompt, "cot": cot,
            "answer": ",".join(str(c) for c in counts), "lang": lang}


def _initial(final_counts, moves):
    init = list(final_counts)
    for g, r, a in reversed(moves):
        init[g] += a
        init[r] -= a
    return init


# ---------------- list operations ----------------
def gen_list(rng, steps, lang="zh"):
    cfg = CONFIG["list"]
    xs = [rng.randint(cfg["value_min"], cfg["value_max"])
          for _ in range(rng.randint(cfg["len_min"], cfg["len_max"]))]
    start = list(xs)
    ops = []
    for _ in range(steps):
        for _try in range(40):
            op = rng.choice(cfg["ops"])
            if op == "pop_first" and len(xs) <= 1:
                continue
            if op == "append":
                v = rng.randint(cfg["value_min"], cfg["value_max"])
                xs.append(v)
                ops.append(("append", v))
            elif op == "pop_first":
                xs.pop(0)
                ops.append(("pop_first", None))
            else:
                xs.reverse()
                ops.append(("reverse", None))
            break
        else:
            return None
    if lang == "zh":
        steps_txt = "；".join(
            ("在末尾加入%d" % v) if o == "append" else
            ("移除第一个元素") if o == "pop_first" else "反转列表"
            for o, v in ops)
        prompt = "列表 %s。%s。最后列表是什么？只回答列表。" % (_fmt_list(start), steps_txt)
        parts = []
        for i, (o, v) in enumerate(ops):
            after = _fmt_list(_apply(start, ops[:i + 1]))
            if o == "append":
                parts.append("加入%d→%s" % (v, after))
            elif o == "pop_first":
                parts.append("移除第一个→%s" % after)
            else:
                parts.append("反转→%s" % after)
        cot = "初始%s；%s" % (_fmt_list(start), "；".join(parts))
    else:
        steps_txt = "; ".join(
            ("append %d" % v) if o == "append" else
            ("remove the first element") if o == "pop_first" else "reverse the list"
            for o, v in ops)
        prompt = "List %s. %s. What is the final list? Answer with the list only." % (
            _fmt_list(start), steps_txt)
        parts = []
        for i, (o, v) in enumerate(ops):
            after = _fmt_list(_apply(start, ops[:i + 1]))
            if o == "append":
                parts.append("append %d -> %s" % (v, after))
            elif o == "pop_first":
                parts.append("remove first -> %s" % after)
            else:
                parts.append("reverse -> %s" % after)
        cot = "start %s; %s" % (_fmt_list(start), "; ".join(parts))
    return {"task": "list", "steps": steps, "prompt": prompt, "cot": cot,
            "answer": _fmt_list(xs), "lang": lang}


def _apply(start, ops):
    xs = list(start)
    for o, v in ops:
        if o == "append":
            xs.append(v)
        elif o == "pop_first":
            xs.pop(0)
        else:
            xs.reverse()
    return xs


GENERATORS = {"arith": gen_arith, "state": gen_state, "list": gen_list}


def generate(seed, n_total, lang="zh", min_steps=2, max_steps=4):
    """Stratified by (task, steps); deterministic given seed."""
    rng = random.Random(seed)
    steps_pool = [s for s in CONFIG["steps_choices"] if min_steps <= s <= max_steps]
    per = -(-n_total // (len(GENERATORS) * len(steps_pool)))  # ceil
    items = []
    idx = 0
    for task, fn in GENERATORS.items():
        for st in steps_pool:
            made = 0
            guard = 0
            while made < per and guard < per * 40:
                guard += 1
                it = fn(rng, st, lang)
                if it is None:
                    continue
                it["id"] = "%s_%s_%d_%d" % (lang, task, st, idx)
                idx += 1
                items.append(it)
                made += 1
            if made < per:
                raise RuntimeError("generator stalled for %s steps=%d" % (task, st))
    rng.shuffle(items)
    return items[:n_total]
