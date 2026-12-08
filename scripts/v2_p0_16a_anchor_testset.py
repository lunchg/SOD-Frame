"""P0.16A 最小锚点测试集：512 token 量级的「锚点 + 干扰 + 问句」

任务（全部由生成器产出，字符全在 108 词表）：
  prompt = 锚点算术题 + N 个干扰算术题 + 锚点算术题（问句）
  gold   = 锚点题的答案

- 锚点 = "计算 a + b。只输出数字。"
- 干扰 = 其它 (a,b) 的同类题（数字不同、题面不同）
- 问句 = 重复锚点题（模型必须回到最早那条，而不是答最近一条）
- 长度档 N ∈ {0, 4, 8, 16, 28}：N=0 约 34 token（训练分布内），N=28 约 500 token（外推）

同时记录「最近一条干扰的答案」，用于测「是否只是答最近一条」（recency）。

输出 runs/v2_p0_16a_anchor_testset.json
"""
from __future__ import annotations

import json
import os
import random
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from sod_v1_vocab import encode   # noqa: E402

OUT = os.path.join(RUNS, "v2_p0_16a_anchor_testset.json")
N_ANCHOR = 100
FILLER_COUNTS = [0, 4, 8, 16, 28]
SEED = 20261207

ADD_T = "计算 %d + %d。只输出数字。"


def main():
    vocab = set(json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"),
                               encoding="utf-8"))["tokens"])
    rng = random.Random(SEED)
    pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]

    samples = []
    lengths = {str(k): [] for k in FILLER_COUNTS}
    for i in range(N_ANCHOR):
        anchor = pairs[rng.randrange(len(pairs))]
        others = [p for p in pairs if p != anchor]
        fillers = rng.sample(others, max(FILLER_COUNTS))
        a, b = anchor
        anchor_q = ADD_T % (a, b)
        gold = str(a + b)
        for k in FILLER_COUNTS:
            parts = [anchor_q] + [ADD_T % p for p in fillers[:k]] + [anchor_q]
            prompt = "".join(parts)
            ntok = len(encode(prompt, {}))   # 字符数 = token 数（字符级）
            last = fillers[k - 1] if k > 0 else None
            recency_gold = str(last[0] + last[1]) if last else None
            samples.append({
                "id": "anchor-%03d-N%d" % (i, k),
                "filler_count": k,
                "prompt": prompt,
                "gold": gold,
                "recency_gold": recency_gold,
                "anchor_pair": list(anchor),
                "last_filler_pair": list(last) if last else None,
                "n_chars": ntok,
            })
            lengths[str(k)].append(ntok)

    # 测点有效性：字符全在词表
    missing = {}
    for s in samples:
        miss = sorted(c for c in set(s["prompt"]) if c not in vocab)
        if miss:
            missing[s["id"]] = miss
    if missing:
        raise SystemExit("缺字: %s" % list(missing.items())[:3])

    # 干扰题与锚点答案冲突检查（避免「答最近一条」与「答锚点」同值）
    collisions = sum(1 for s in samples
                     if s["recency_gold"] is not None and s["recency_gold"] == s["gold"])
    # 锚点题在 prompt 中出现两次，且与任何干扰题都不同（题面唯一）
    dup_prompt = 0
    for s in samples:
        if s["filler_count"] == 0:
            continue
        parts = s["prompt"].split("。")
        # 每题含 2 个句子（"计算 a + b。" + "只输出数字。"），共 2*(N+2) 句 + 末尾空串
        if len(parts) != 2 * (s["filler_count"] + 2) + 1:
            dup_prompt += 1

    lens = {k: {"min": min(v), "max": max(v), "mean": round(sum(v) / len(v), 1)}
            for k, v in lengths.items()}
    out = {
        "experiment": "P0.16A 最小锚点测试集（锚点 + 干扰 + 问句）",
        "seed": SEED, "n_anchors": N_ANCHOR,
        "filler_counts": FILLER_COUNTS,
        "template": ADD_T,
        "construction": "锚点题 + N 个干扰题 + 同一锚点题；gold = 锚点答案；"
                        "recency_gold = 最后一条干扰的答案（对照：模型是否只答最近一条）",
        "token_lengths": lens,
        "vocab_check": {"all_chars_in_vocab": not missing,
                        "vocab_size": len(vocab)},
        "validity": {
            "recency_equals_gold_collisions": collisions,
            "malformed_prompt_rows": dup_prompt,
            "note": "collisions 越少越好：它衡量「答最近一条」与「答锚点」是否可区分",
        },
        "samples": samples,
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("samples", len(samples), "| token lengths", lens)
    print("缺字", len(missing), "| recency==gold", collisions, "| malformed", dup_prompt)


if __name__ == "__main__":
    main()
