"""V2.0 · 输出质量检查（纯推理）：exact-match / 空输出 / 退化串。

用途：swap 判据的**前置校验**。swap 测的是「换状态后输出是否改变」，
如果模型本来就输出退化串（空、'2,2'、'1,1,1,1,'），swap 会虚高。
所以每个 swap 结果都必须配 exact-match。

写 runs/v2_quality_check.json。
usage: python v2_quality_check.py [n_dev]
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

OUT = os.path.join(RUNS, "v2_quality_check.json")

CKS = {
    "10oc_d9600": "v2_10oc_d9600_last.pt",
    "10oc_d4800": "v2_10oc_4800_d4800_last.pt",
    "05oc_lr2e5_4800": "v2_05oc_lr2e5_4800_last.pt",
}

N_DEV = 100


def degenerate(out):
    """退化串：空、单字符重复、全同 token。"""
    if out == "":
        return "empty"
    if len(set(out.replace(",", ""))) <= 1 and len(out) > 1:
        return "single_char_repeat"
    return None


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_DEV
    dev = D.load(os.path.join(RUNS, "simple_dev.jsonl"))[:n]
    out = {"experiment": "V2.0 · 输出质量检查（swap 判据的前置校验）",
           "n_dev": n, "cks": {}}

    for tag, name in CKS.items():
        path = os.path.join(RUNS, name)
        if not os.path.exists(path):
            continue
        eng = D.Engine(path)
        hit, empty = 0, 0
        by_t, ok_t = Counter(), Counter()
        degen = Counter()
        samples = []
        for r in dev:
            pred, _ = eng.greedy(r["prompt"])
            by_t[r["template"]] += 1
            if pred == "":
                empty += 1
            d = degenerate(pred)
            if d:
                degen[d] += 1
            if pred == r["answer"]:
                hit += 1
                ok_t[r["template"]] += 1
            if len(samples) < 6:
                samples.append({"prompt": r["prompt"][:40], "gold": r["answer"],
                                "pred": pred, "template": r["template"]})
        out["cks"][tag] = {
            "ckpt": name, "step": eng.step, "n": n,
            "exact_match": hit, "exact_match_rate": round(hit / n, 4),
            "empty": empty, "degenerate": dict(degen),
            "by_template": {t: "%d/%d" % (ok_t[t], by_t[t]) for t in sorted(by_t)},
            "samples": samples,
        }
        print("%-16s exact %d/%d = %.1f%% | empty %d | degen %s"
              % (tag, hit, n, 100 * hit / n, empty, dict(degen)), flush=True)

    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("written", OUT)


if __name__ == "__main__":
    main()
