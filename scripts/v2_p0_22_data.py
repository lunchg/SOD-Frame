"""P0.22 数据：跨 chunk 训练集 + 跨 chunk 电池（因果写入下，S 逐 chunk 传递）。

训练集 20k 行：50% repeat（锚点 + N 干扰 + 原题）/ 50% firststep（锚点 + N 干扰 + "第一步结果是多少？"），
N∈[2,10] -> 长度 60–190 token（chunk=50 下 2–4 个 chunk），答案必须依赖跨 chunk 的 S。
电池：100 锚点 × N∈{2,4,8} × {firststep, repeat}。
"""
from __future__ import annotations

import json
import os
import random
import sys

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")
from sod_v1_vocab import encode   # noqa: E402

ADD_T = "计算 %d + %d。只输出数字。"
ASK = "第一步结果是多少？"
SEED = 20261225
N_TRAIN = 20000
TIERS = [2, 4, 8]


def main():
    pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    rng = random.Random(SEED)
    rows = []
    for i in range(N_TRAIN):
        a, b = pairs[rng.randrange(len(pairs))]
        n = rng.randint(2, 10)
        fill = [ADD_T % p for p in rng.sample(
            [p for p in pairs if p != (a, b)], n)]
        kind = "repeat" if i % 2 == 0 else "firststep"
        tail = ADD_T % (a, b) if kind == "repeat" else ASK
        prompt = "".join([ADD_T % (a, b)] + fill + [tail])
        rows.append({"prompt": prompt, "answer": str(a + b),
                     "kind": kind, "n_fillers": n})
    rng.shuffle(rows)
    with open(os.path.join(RUNS, "v2_p0_22_crosschunk_train.jsonl"), "w",
              encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"prompt": r["prompt"], "answer": r["answer"]},
                               ensure_ascii=False) + "\n")
    lens = sorted(len(encode(r["prompt"], {})) + len(r["answer"]) + 2 for r in rows)

    # 电池
    anchors = [pairs[rng.randrange(len(pairs))] for _ in range(100)]
    samples = []
    for i, (a, b) in enumerate(anchors):
        fill = [ADD_T % p for p in rng.sample(
            [p for p in pairs if p != (a, b)], max(TIERS))]
        for n in TIERS:
            for kind in ("firststep", "repeat"):
                tail = ASK if kind == "firststep" else (ADD_T % (a, b))
                prompt = "".join([ADD_T % (a, b)] + fill[:n] + [tail])
                samples.append({"id": "p022-%03d-N%d-%s" % (i, n, kind),
                                "tier": n, "kind": kind, "prompt": prompt,
                                "gold": str(a + b),
                                "n_chars": len(encode(prompt, {}))})
    tiers = {}
    for n in TIERS:
        for kind in ("firststep", "repeat"):
            v = [s["n_chars"] for s in samples if s["tier"] == n and s["kind"] == kind]
            tiers["%d_%s" % (n, kind)] = {"mean": round(sum(v) / len(v), 1),
                                          "min": min(v), "max": max(v)}
    json.dump({"experiment": "P0.22 跨 chunk 电池（因果写入）",
               "seed": SEED, "n_anchors": 100, "tiers": TIERS,
               "token_lengths": tiers, "samples": samples},
              open(os.path.join(RUNS, "v2_p0_22_crosschunk_battery.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"train_rows": len(rows),
                      "train_len": {"min": lens[0], "p50": lens[len(lens)//2],
                                    "p90": lens[int(0.9*(len(lens)-1))], "max": lens[-1]},
                      "kinds": {k: sum(1 for r in rows if r["kind"] == k)
                                for k in ("repeat", "firststep")},
                      "battery": tiers}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
