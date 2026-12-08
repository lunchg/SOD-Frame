"""Generate train/dev/test (zh) + English mini-set; template+seed split; no duplicate prompts."""
import hashlib
import json
import os
import sys

sys.path.insert(0, r"D:\SeaCoT")
from seacot.tasks import CONFIG, generate  # noqa: E402

ROOT = r"D:\SeaCoT"
DATA = os.path.join(ROOT, "data")


def dedupe_across(splits):
    seen = set()
    for name, items in splits.items():
        keep = []
        for it in items:
            if it["prompt"] in seen:
                continue
            seen.add(it["prompt"])
            keep.append(it)
        splits[name] = keep
    return splits


def main():
    os.makedirs(DATA, exist_ok=True)
    splits = {
        "train": generate(seed=1001, n_total=2400, lang="zh"),
        "dev": generate(seed=2002, n_total=300, lang="zh"),
        "test": generate(seed=3003, n_total=500, lang="zh"),
        "en_mini": generate(seed=4004, n_total=100, lang="en"),
    }
    splits = dedupe_across(splits)
    meta = {"generated": "2026-11-29 (Asia/Shanghai) P2", "config": CONFIG, "splits": {}}
    for name, items in splits.items():
        path = os.path.join(DATA, name + ".jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        blob = open(path, "rb").read()
        from collections import Counter
        meta["splits"][name] = {
            "path": path, "n": len(items), "sha256": hashlib.sha256(blob).hexdigest(),
            "by_steps": dict(sorted(Counter(i["steps"] for i in items).items())),
            "by_task": dict(sorted(Counter(i["task"] for i in items).items())),
        }
    meta["dedupe"] = {"across_splits": True,
                       "unique_prompts": len({i["prompt"] for s in splits.values() for i in s})}
    with open(os.path.join(DATA, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta["splits"], ensure_ascii=False, indent=2))
    print("dedupe:", meta["dedupe"])
    for name in ("train", "dev"):
        it = splits[name][0]
        print("---", name, it["id"], "steps", it["steps"])
        print(it["prompt"])
        print("cot:", it["cot"])
        print("ans:", it["answer"])


if __name__ == "__main__":
    main()
