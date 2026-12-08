"""Generate the P5d3c8 simple-task distribution (train/dev/test).

Four templates (all deterministic, answers unambiguous):
  add       a+b, a,b in [1,50]                       (steps=1)
  sub       a-b, a,b in [1,50], negatives allowed    (steps=1)
  state     2 counters A,B init [1,50]; step1 changes A by +-(1..3),
            step2 changes B by +-(1..3); clip to [-10,60]   (steps=2)
  list      start length 3; one insert (->4) or delete (->2);
            answer = full list, comma separated      (steps=1)

Split by seed: train / dev (300) / test (500), balanced across templates.
"""
from __future__ import annotations

import json
import os
import random

ROOT = r"D:\SeaCoT"
DATA = os.environ.get("SEACOT_DATA") or os.path.join(ROOT, "data")
N_TRAIN, N_DEV, N_TEST = 2400, 300, 500
TEMPLATES = ("add", "sub", "state", "list")


def make_add(rng):
    a, b = rng.randint(1, 50), rng.randint(1, 50)
    return {"prompt": "计算 %d + %d。只输出数字。" % (a, b),
            "answer": str(a + b), "template": "add", "steps": 1}


def make_sub(rng):
    a, b = rng.randint(1, 50), rng.randint(1, 50)
    return {"prompt": ("计算 %d - %d。减法结果可能为负，负数带负号。只输出数字。"
                       % (a, b)),
            "answer": str(a - b), "template": "sub", "steps": 1}


def make_state(rng):
    a, b = rng.randint(1, 50), rng.randint(1, 50)
    d1 = rng.choice([-3, -2, -1, 1, 2, 3])
    d2 = rng.choice([-3, -2, -1, 1, 2, 3])
    a2 = max(-10, min(60, a + d1))
    b2 = max(-10, min(60, b + d2))
    s1 = "加" if d1 > 0 else "减"
    s2 = "加" if d2 > 0 else "减"
    prompt = ("两个计数器 A 和 B 的初始值分别是 %d 和 %d。执行以下两步操作："
              "第一步，A %s %d；第二步，B %s %d。最后 A 和 B 分别是多少？"
              "只输出两个数字，用逗号分隔（A,B）。"
              % (a, b, s1, abs(d1), s2, abs(d2)))
    return {"prompt": prompt, "answer": "%d,%d" % (a2, b2), "template": "state", "steps": 2}


def make_list(rng):
    xs = [rng.randint(1, 20) for _ in range(3)]
    if rng.random() < 0.5:
        pos = rng.randint(0, 2)          # insert after position pos (0-based)
        v = rng.randint(1, 20)
        out = xs[:pos + 1] + [v] + xs[pos + 1:]
        prompt = ("列表初始为 [%s]。在第 %d 个元素之后插入 %d。"
                  "输出操作后的完整列表，元素用逗号分隔，例如 3,7,1 或 3,7,1,5。"
                  % (",".join(map(str, xs)), pos + 1, v))
    else:
        pos = rng.randint(0, 2)
        out = xs[:pos] + xs[pos + 1:]
        prompt = ("列表初始为 [%s]。删除第 %d 个元素。"
                  "输出操作后的完整列表，元素用逗号分隔，例如 3,7,1 或 3,7,1,5。"
                  % (",".join(map(str, xs)), pos + 1))
    return {"prompt": prompt, "answer": ",".join(map(str, out)),
            "template": "list", "steps": 1}


MAKERS = {"add": make_add, "sub": make_sub, "state": make_state, "list": make_list}


def gen(split, n, seed):
    rng = random.Random(seed)
    per = n // len(TEMPLATES)
    items = []
    for t in TEMPLATES:
        for _ in range(per):
            it = MAKERS[t](rng)
            it["split"] = split
            items.append(it)
    # top up to n with extra rounds over templates
    while len(items) < n:
        t = TEMPLATES[len(items) % len(TEMPLATES)]
        it = MAKERS[t](rng)
        it["split"] = split
        items.append(it)
    rng.shuffle(items)
    for i, it in enumerate(items):
        it["id"] = "%s-%05d" % (split, i)
    return items


def main():
    os.makedirs(DATA, exist_ok=True)
    for split, n, seed in (("train", N_TRAIN, 11), ("dev", N_DEV, 22), ("test", N_TEST, 33)):
        items = gen(split, n, seed)
        p = os.path.join(DATA, "simple_%s.jsonl" % split)
        with open(p, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        from collections import Counter
        c = Counter(i["template"] for i in items)
        print("%s: %d items -> %s  %s" % (split, len(items), p, dict(c)), flush=True)
    # sanity: show two examples per template
    dev = [json.loads(x) for x in open(os.path.join(DATA, "simple_dev.jsonl"),
                                       encoding="utf-8")]
    seen = {}
    for it in dev:
        seen.setdefault(it["template"], []).append(it)
    for t in TEMPLATES:
        for it in seen[t][:2]:
            print("[%s] %s => %s" % (t, it["prompt"], it["answer"]), flush=True)


if __name__ == "__main__":
    main()
