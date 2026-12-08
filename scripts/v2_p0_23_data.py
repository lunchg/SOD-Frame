"""P0.23 训练数据：长锚点式（跨 4~11 chunk）+ 跨 chunk 2-chunk 易档（1 位 gold）

背景：P0.22 证明「长锚点 166/299/499 与跨 chunk 的 0%」不是读出取不到（P0.21 短锚点 33 tok 能到 0.30），
     而是状态跨 chunk 把信息衰减掉了。a/τ_eff 从没被训上去（P0.20 τ_eff=1.40 ≪ 目标）。
P0.23 只训 a_logit（8 个参数），因此训练数据必须**要求跨 chunk 保持**：

  ① 锚点式长序列（10,000 条）：锚点题 + N 个干扰题 + 同一锚点题；gold = 锚点答案。
     N ∈ {8,16,28}（≈166/299/499 token → chunk=50 下 4/7/11 chunk）。
     与 16A 测试集**不相交**（不同 seed、不同锚点/干扰组合；逐条 prompt 比对校验）。
  ② 跨 chunk 2-chunk 易档（10,000 条，难度降级）：3 道加法 + 「第一步结果是多少？」，
     第一步答案限 1 位数；总长约 57 token → 恰好 2 chunk，锚点在 chunk1、问句在 chunk2。
     与 P0.22 电池**不相交**（逐条 prompt 比对校验）。

输出：
  runs/v2_p0_23_train.jsonl              训练集（已打散；prompt/answer）
  runs/v2_p0_23_cc2_easy_battery.json    「2 chunk + 1 位 gold」测点（训练分布同档，留出）
"""
from __future__ import annotations

import json
import math
import os
import random
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from sod_v1_vocab import encode   # noqa: E402

SEED = 20261231
TRAIN_OUT = os.path.join(RUNS, "v2_p0_23_train.jsonl")
BAT_OUT = os.path.join(RUNS, "v2_p0_23_cc2_easy_battery.json")

ADD_T = "计算 %d + %d。只输出数字。"
ASK_FIRST = "第一步结果是多少？"
N_ANCHOR_TRAIN = 10000
N_CC_TRAIN = 10000
TIER_W = [(8, 0.40), (16, 0.35), (28, 0.25)]
N_ANCHOR_BAT = 100
CHUNK = 50


def _chunks(n_chars):
    return math.ceil((n_chars + 1) / CHUNK)      # +1 = 追加的 <EOS>


def main():
    vocab = set(json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"),
                               encoding="utf-8"))["tokens"])
    rng = random.Random(SEED)
    pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]

    test16 = json.load(open(os.path.join(RUNS, "v2_p0_16a_anchor_testset.json"),
                            encoding="utf-8"))["samples"]
    test_prompts = {s["prompt"] for s in test16 if s["filler_count"] in (8, 16, 28)}
    cc22 = json.load(open(os.path.join(RUNS, "v2_p0_22_crosschunk_battery.json"),
                          encoding="utf-8"))["samples"]
    cc22_prompts = {s["prompt"] for s in cc22}

    # ---------------- ① 锚点式长序列 ----------------
    rows = []
    for _ in range(N_ANCHOR_TRAIN):
        r = rng.random()
        acc, tier = 0.0, TIER_W[-1][0]
        for t, w in TIER_W:
            acc += w
            if r < acc:
                tier = t
                break
        anchor = pairs[rng.randrange(len(pairs))]
        others = [p for p in pairs if p != anchor]
        fillers = rng.sample(others, tier)
        aq = ADD_T % anchor
        prompt = "".join([aq] + [ADD_T % p for p in fillers] + [aq])
        rows.append({"prompt": prompt, "answer": str(anchor[0] + anchor[1]),
                     "kind": "anchor", "tier": tier})

    # ---------------- ② 跨 chunk 2-chunk 易档 ----------------
    def easy(first, rest):
        parts = [ADD_T % p for p in [first] + rest]
        return "".join(parts) + ASK_FIRST

    for _ in range(N_CC_TRAIN):
        # 第一步必须 1 位 gold（和 ≤ 9）；其余两步不限，只为把问句推到第 2 个 chunk
        a1 = rng.randint(1, 8)
        b1 = rng.randint(1, 9 - a1)
        rest = [pairs[rng.randrange(len(pairs))] for _ in range(2)]
        rows.append({"prompt": easy((a1, b1), rest), "answer": str(a1 + b1),
                     "kind": "cc2", "tier": 2})

    rng.shuffle(rows)

    # ---------------- 校验 ----------------
    bad_vocab = {}
    for i, r in enumerate(rows):
        miss = sorted(c for c in set(r["prompt"]) if c not in vocab)
        if miss:
            bad_vocab[i] = miss
    if bad_vocab:
        raise SystemExit("缺字: %s" % list(bad_vocab.items())[:3])

    leak16 = sum(1 for r in rows if r["kind"] == "anchor" and r["prompt"] in test_prompts)
    leak22 = sum(1 for r in rows if r["kind"] == "cc2" and r["prompt"] in cc22_prompts)
    if leak16 or leak22:
        raise SystemExit("与官方电池相交: anchor=%d cc22=%d" % (leak16, leak22))

    # 1 位 gold 校验 + chunk 数分布
    cc = [r for r in rows if r["kind"] == "cc2"]
    assert all(len(r["answer"]) == 1 for r in cc), "cc2 存在非 1 位 gold"
    ck = {}
    for r in rows:
        c = _chunks(len(r["prompt"]))
        ck.setdefault("%s_t%d" % (r["kind"], r["tier"]), []).append(c)

    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"prompt": r["prompt"], "answer": r["answer"]},
                               ensure_ascii=False) + "\n")

    # ---------------- ③ 易档测点（留出） ----------------
    bats = []
    seen = set()
    for i in range(N_ANCHOR_BAT):
        while True:
            a1 = rng.randint(1, 8)
            b1 = rng.randint(1, 9 - a1)
            rest = [pairs[rng.randrange(len(pairs))] for _ in range(2)]
            pr = easy((a1, b1), rest)
            if pr not in seen and pr not in cc22_prompts:
                seen.add(pr)
                break
        bats.append({"id": "p023-cc2-%03d" % i, "tier": 2, "kind": "easy2",
                     "prompt": pr, "gold": str(a1 + b1),
                     "n_chars": len(encode(pr, {})),
                     "chunks": _chunks(len(encode(pr, {})))})
    json.dump({"experiment": "P0.23 跨 chunk 2-chunk 易档（1 位 gold，留出）",
               "seed": SEED, "n_anchors": len(bats),
               "construction": "3 道加法 + 「第一步结果是多少？」；第一步 gold 为 1 位数；"
                               "chunk=50 下恰好 2 chunk，锚点在 chunk1、问句在 chunk2",
               "samples": bats},
              open(BAT_OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    stat = {k: {"n": len(v), "mean_chunks": round(sum(v) / len(v), 2)}
            for k, v in sorted(ck.items())}
    lens = {}
    for k in stat:
        kind, t = k.split("_t")
        sel = [len(r["prompt"]) for r in rows
               if r["kind"] == kind and r["tier"] == int(t)]
        lens[k] = {"mean": round(sum(sel) / len(sel), 1),
                   "min": min(sel), "max": max(sel)}
    print("train rows", len(rows), "->", TRAIN_OUT)
    print("chunk 分布:", stat)
    print("字符长度均值:", lens)
    print("与 16A 电池相交 %d | 与 P0.22 电池相交 %d" % (leak16, leak22))
    print("易档电池:", len(bats), "条 | chunk 数", sorted({b["chunks"] for b in bats}),
          "| 长度", min(b["n_chars"] for b in bats), "-", max(b["n_chars"] for b in bats))
    print("gold 位数检查: cc2 全 1 位 OK")


if __name__ == "__main__":
    main()
