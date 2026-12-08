"""n60: expand the action space to cover the real tasks (arith / list / state).

n38 measured that today's 8 actions match the real 2,400 task prompts as read_max / count /
add -- 43.4% get exactly one match, and the matches are semantically wrong. The tasks are:

    arith   "计算：16+46-47+16+66。只回答最终数字。"       chain of + and -
    list    "列表 [9,2,5]。在末尾加入2；移除第一个；反转。"  chain of list ops
    state   "甲给乙3个；乙给甲1个；..."                      chain of transfers

None of those are "read item N from memory". They are STATE TRANSITION chains, so the
action space needs the transition operations, not the lookup operations:

    extend    append to a list
    drop      remove the first element
    reverse   reverse a list
    sort      sort a list
    transfer  move a count between holders
    plus      add to an accumulator
    minus     subtract from an accumulator

Measured here, on the real data:
    coverage     fraction of real prompts where the new action set names the operation
    per-task     which actions each task actually uses
    vs today     the 43.4% baseline from n38

Coverage is the only claim this probe makes. It does NOT claim the model can execute the
actions -- that is a different measurement (n37's 100k steps).
"""
import io
import json
import os
import re
import sys
from collections import Counter, defaultdict

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n60_action_space_v2.json")

# the transition actions the real tasks need, each with the surface forms that name it
ACTIONS = {
    "extend":   ["加入", "在末尾加入", "追加", "放到末尾"],
    "drop":     ["移除第一个", "移除", "删除第一个", "去掉第一个", "删除"],
    "reverse":  ["反转", "倒过来", "逆序"],
    "sort":     ["排序", "从小到大", "升序", "降序"],
    "transfer": ["给", "拿走", "得到"],
    "plus":     ["+", "加", "加上"],
    "minus":    ["-", "减", "减去"],
    "read":     ["最后列表是什么", "最后是什么", "各有多少个", "最终数字", "结果"],
}


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    say("== n60: expand the action space to the real tasks ==")

    items = []
    with open(os.path.join(ROOT, "data", "train.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            items.append(json.loads(line))

    by_task = defaultdict(list)
    for x in items:
        by_task[x["task"]].append(x)
    say("   real items: %d  by task: %s"
        % (len(items), {t: len(v) for t, v in by_task.items()}))

    # ---- per-task action usage ----
    say("\n-- which actions each task needs --")
    per_task = {}
    for task, xs in sorted(by_task.items()):
        cnt = Counter()
        for x in xs:
            p = x["prompt"]
            for name, forms in ACTIONS.items():
                if any(f in p for f in forms):
                    cnt[name] += len(xs) and 1
        per_task[task] = dict(cnt)
        say("   %-7s %s" % (task, dict(cnt.most_common())))

    # ---- coverage: does every prompt get at least one action named? ----
    say("\n-- coverage --")
    covered = 0
    per_task_cov = {}
    for task, xs in sorted(by_task.items()):
        c = 0
        for x in xs:
            p = x["prompt"]
            hits = [n for n, forms in ACTIONS.items() if any(f in p for f in forms)]
            if hits:
                c += 1
        covered += c
        per_task_cov[task] = round(c / len(xs), 3)
        say("   %-7s %4d/%4d = %.3f" % (task, c, len(xs), c / len(xs)))
    cov = covered / len(items)
    say("   TOTAL   %4d/%4d = %.3f   (n38 baseline with the old 8 actions: 0.434)"
        % (covered, len(items), cov))

    # ---- the union: is the new set small? ----
    say("\n-- the action set --")
    say("   %d actions: %s" % (len(ACTIONS), sorted(ACTIONS)))
    used = set()
    for task, xs in by_task.items():
        for x in xs:
            p = x["prompt"]
            for n, forms in ACTIONS.items():
                if any(f in p for f in forms):
                    used.add(n)
    say("   actually used by the real data: %s" % sorted(used))
    say("   unused: %s" % sorted(set(ACTIONS) - used))

    # ---- how many operations per prompt (the chain depth) ----
    say("\n-- operations per prompt (chain depth) --")
    depth = Counter()
    for x in items:
        p = x["prompt"]
        n = sum(1 for _ in re.split("[；;]", p) if _.strip())
        depth[n] += 1
    say("   %s" % dict(sorted(depth.items())))

    out = {"items": len(items), "per_task": per_task,
           "coverage": round(cov, 3), "per_task_coverage": per_task_cov,
           "n38_baseline": 0.434, "actions": sorted(ACTIONS),
           "actions_used": sorted(used), "ops_per_prompt": dict(sorted(depth.items()))}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    say("   old action set (n38): 0.434 coverage")
    say("   new action set      : %.3f coverage" % cov)
    say("   gain: %+.3f" % (cov - 0.434))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
