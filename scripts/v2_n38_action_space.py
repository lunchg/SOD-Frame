"""n38: what actions do the REAL tasks actually need?

n37 measured that today's 8-action space matches the real task prompts as read_max /
count / add -- all wrong. The tasks are:

    arith   "计算：16+46-47+16+66。只回答最终数字。"       4 chained additions
    list    "列表 [9,2,5]。在末尾加入2；移除第一个；反转。"  4 chained list ops
    state   (need to look at what this one is)

So before inventing actions, the task's actual instruction vocabulary has to be read out
of the data. This probe does that: it extracts the operation words from all 2,400 items
and counts them, which is the empirical answer to "what should the action space be".

Then it checks the second question the user asked: how far is the model from usable?
That is answered on the real data by measuring what a correct answer requires -- here,
the number of REASONING STEPS per item, which the data already labels.
"""
import io
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n38_action_space.json")


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    items = []
    with open(os.path.join(ROOT, "data", "train.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            items.append(json.loads(line))

    say("== n38: what actions do the real tasks need? ==")
    say("items: %d" % len(items))

    by_task = defaultdict(list)
    for x in items:
        by_task[x["task"]].append(x)

    # ---- extract the operation vocabulary per task ----
    # the prompts are Chinese instructions joined by '；', so the separators already
    # delimit the operations; that is structure the data gives us for free
    say("\n-- operation vocabulary per task --")
    ops = {}
    for task, xs in sorted(by_task.items()):
        # the instruction part is everything before the final question
        op_counter = Counter()
        for x in xs:
            p = x["prompt"]
            # split on the Chinese semicolon: each piece is one operation
            pieces = [s.strip() for s in re.split("[；;]", p) if s.strip()]
            for piece in pieces:
                # drop the leading fixed phrase of the task
                for pref in ("计算：", "列表", "。最后列表是什么？只回答列表。",
                             "。只回答最终数字。", "。只回答数字。"):
                    piece = piece.replace(pref, "")
                piece = piece.strip("。 ")
                if piece:
                    op_counter[piece] += 1
        ops[task] = op_counter
        say("\n   task=%s (%d items), top operations:" % (task, len(xs)))
        for op, c in op_counter.most_common(10):
            say("      %-30s %d" % (op[:30], c))

    # ---- the distinct operation KINDS, which is what an action space needs ----
    say("\n-- distinct operation kinds across tasks --")
    KINDS = {
        "add": ["加入", "+", "加"],
        "remove": ["移除", "删除", "-"],
        "reverse": ["反转"],
        "sort": ["排序"],
        "count": ["几个", "多少"],
        "value_at": ["第", "项的值"],
        "max": ["最大"],
    }
    kind_hits = Counter()
    per_task_kinds = defaultdict(set)
    for task, xs in by_task.items():
        for x in xs:
            p = x["prompt"]
            for kind, kws in KINDS.items():
                if any(k in p for k in kws):
                    kind_hits[kind] += 1
                    per_task_kinds[task].add(kind)
    for kind, c in kind_hits.most_common():
        say("   %-10s %d items" % (kind, c))
    say("\n   kinds needed per task:")
    for task, ks in sorted(per_task_kinds.items()):
        say("      %-8s %s" % (task, sorted(ks)))
    union = set()
    for ks in per_task_kinds.values():
        union |= ks
    say("   union of kinds needed: %s (%d)" % (sorted(union), len(union)))

    # ---- what today's action space covers ----
    say("\n-- coverage by today's 8 actions --")
    import oc_pipeline as OC
    covered = 0
    for x in items:
        hits = OC.lex_actions(x["prompt"])
        covered += (len(hits) == 1)
    say("   items where exactly one action matched: %d/%d = %.3f"
        % (covered, len(items), covered / len(items)))
    say("   -> that is the mismatch: the actions match, the SEMANTICS do not")

    # ---- how far from usable, in reasoning steps ----
    say("\n-- distance from usable, by reasoning depth --")
    depth = Counter(int(x["steps"]) for x in items)
    for d in sorted(depth):
        say("   %d-step items: %d" % (d, depth[d]))
    say("   the model must chain %s operations per answer" % sorted(depth))

    # the project's own measured curve (DANGER D6), for reference
    say("\n   project's own measured accuracy vs steps (DANGER D6):")
    say("      4k   -> 0.060")
    say("      10k  -> 0.429")
    say("      100k -> 0.896")

    out = {"items": len(items),
           "tasks": {t: len(x) for t, x in by_task.items()},
           "operation_vocab": {t: dict(c.most_common(10)) for t, c in ops.items()},
           "kind_hits": dict(kind_hits),
           "kinds_needed_per_task": {t: sorted(k) for t, k in per_task_kinds.items()},
           "kinds_union": sorted(union),
           "today_action_coverage": round(covered / len(items), 3),
           "depth_distribution": dict(sorted(depth.items()))}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
