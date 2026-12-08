"""P0.68 状态唯一通路：KV 查找任务数据生成（词汇全部在 108 字符级词表内）。

格式： [k1 v1；][k2 v2；]...[kT vT；]<查询 kj？>  →  vj
  - 词表里没有「键/查/询/=/于/案」，所以用「数字 + 空格 + ；」表示一对，「数字 + ？」表示查询
  - 键在 1..99 内唯一；值 1..99（1–2 位数字）
  - token 长度：T=16 ≈ 99、T=32 ≈ 195、T=64 ≈ 387 → chunk=50 下分别约 2/4/8 个 chunk
    （保证答案与所有 (k,v) 不在同一 chunk；配合 --answer-tokenwise 时答案只能经状态读到）

产物：runs/v2_p0_68_kv_train.jsonl（prompt/answer）、runs/v2_p0_68_kv_eval.json（三档各 200 条，留出）
"""
from __future__ import annotations

import json
import os
import random
import sys

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

from sod_v1_vocab import encode   # noqa: E402

SEED = 20261204
T_CHOICES = [16, 32, 64]
N_TRAIN = 20000
N_EVAL = 200
OUT_TRAIN = os.path.join(RUNS, "v2_p0_68_kv_train.jsonl")
OUT_EVAL = os.path.join(RUNS, "v2_p0_68_kv_eval.json")

PAIR = "%d %d；"
Q = "%d？"


def make_sample(rng, T, keys_pool):
    keys = rng.sample(keys_pool, T)
    vals = [rng.randint(1, 99) for _ in range(T)]
    parts = [PAIR % (k, v) for k, v in zip(keys, vals)]
    j = rng.randrange(T)                       # 随机选一对做查询（位置不固定）
    prompt = "".join(parts) + (Q % keys[j])
    return {"prompt": prompt, "answer": str(vals[j]),
            "T": T, "query_index": j, "query_key": keys[j], "gold_value": vals[j]}


def main():
    vocab = set(json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"),
                               encoding="utf-8"))["tokens"])
    rng = random.Random(SEED)
    keys_pool = list(range(1, 100))

    rows = []
    for i in range(N_TRAIN):
        T = T_CHOICES[i % len(T_CHOICES)]
        rows.append(make_sample(rng, T, keys_pool))
    rng.shuffle(rows)

    # 词表校验
    bad = {}
    for i, r in enumerate(rows):
        miss = sorted({c for c in r["prompt"] + r["answer"] if c not in vocab})
        if miss:
            bad[i] = miss
    if bad:
        raise SystemExit("缺字: %s" % list(bad.items())[:3])

    with open(OUT_TRAIN, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"prompt": r["prompt"], "answer": r["answer"]},
                               ensure_ascii=False) + "\n")

    evals = {}
    for T in T_CHOICES:
        evals[str(T)] = [make_sample(rng, T, keys_pool) for _ in range(N_EVAL)]
    json.dump({"experiment": "P0.68 KV 查找（状态唯一通路）",
               "seed": SEED, "n_train": N_TRAIN, "T_list": T_CHOICES,
               "format": PAIR + " × T + " + Q, "samples": evals},
              open(OUT_EVAL, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    lens = {}
    for T in T_CHOICES:
        ls = [len(encode(r["prompt"], {})) for r in evals[str(T)]]
        lens[str(T)] = {"min": min(ls), "max": max(ls), "mean": round(sum(ls) / len(ls), 1),
                        "chunks_at_50": -(-(max(ls) + 3) // 50)}
    print("train rows:", len(rows), "->", OUT_TRAIN)
    print("token lengths:", json.dumps(lens, ensure_ascii=False))
    print("example T=16:", evals["16"][0]["prompt"][:80], "->", evals["16"][0]["answer"])


if __name__ == "__main__":
    main()
