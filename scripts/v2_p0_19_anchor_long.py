"""P0.19 长锚点测试集：512–4096 token（锚点 + 干扰 + 重复问/问句式 + 噪声填充）。

与 P0.16A 的 33/100/166/299/499 同构，只换长度与问句措辞：
  repeat : 锚点题 + N 干扰题 + 同一锚点题          （gold = 锚点答案）
  interr : 锚点题 + N 干扰题 + "第一个题结果是多少？"（held-out 问句式）
  noise  : 锚点题 + N 噪声串 + 同一锚点题          （低价值填充，验「灌噪声 acc 不降」）

产物 runs/v2_p0_19_anchor_long.json（只读输入，不训练）。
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

OUT = os.path.join(RUNS, "v2_p0_19_anchor_long.json")
ADD_T = "计算 %d + %d。只输出数字。"
INTERR = "最初结果是多少？"
# 目标档：约 600 / 1150 / 2300 / 3500 / 4000 token（均 < 4096）
TIERS = [0, 34, 68, 137, 210, 240]
SEED = 20261207


def main():
    vocab = set(json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"),
                               encoding="utf-8"))["tokens"])
    # 与 P0.16A 同一批锚点题（同 seed、同抽样顺序），保证档间可比
    rng = random.Random(SEED)
    pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    anchors = [pairs[rng.randrange(len(pairs))] for _ in range(100)]
    others_all = [p for p in pairs]

    noise_rng = random.Random(20261208)
    samples, lengths = [], {str(n): {"repeat": [], "interr": [], "noise": []} for n in TIERS}
    for i, (a, b) in enumerate(anchors):
        anchor_q = ADD_T % (a, b)
        gold = str(a + b)
        fillers = [p for p in others_all if p != (a, b)]
        noise = [("".join(noise_rng.choice("0123456789") for _ in range(noise_rng.randint(10, 14)))
                   + "，") for _ in range(max(TIERS))]
        for n in TIERS:
            for kind in ("repeat", "interr", "noise"):
                if kind == "repeat":
                    body = [ADD_T % p for p in fillers[:n]]
                    tail = anchor_q
                elif kind == "interr":
                    body = [ADD_T % p for p in fillers[:n]]
                    tail = INTERR
                else:
                    body = noise[:n]
                    tail = anchor_q
                prompt = "".join([anchor_q] + body + [tail])
                nt = len(encode(prompt, {}))
                last = fillers[n - 1] if n > 0 else None
                samples.append({
                    "id": "p019-%03d-N%d-%s" % (i, n, kind),
                    "tier": n, "kind": kind,
                    "prompt": prompt, "gold": gold,
                    "recency_gold": (str(last[0] + last[1])
                                     if (kind != "noise" and last is not None) else None),
                    "anchor_pair": [a, b], "n_chars": nt,
                })
                lengths[str(n)][kind].append(nt)

    missing = {}
    for s in samples:
        miss = sorted(c for c in set(s["prompt"]) if c not in vocab)
        if miss:
            missing[s["id"]] = miss
    if missing:
        raise SystemExit("缺字: %s" % list(missing.items())[:3])

    # 有效性：目标档实际长度、recency 与 gold 冲突数、问句式与重复式的 gold 一致性
    tier_stats = {}
    for n in TIERS:
        st = {}
        for kind in ("repeat", "interr", "noise"):
            v = lengths[str(n)][kind]
            st[kind] = {"min": min(v), "max": max(v), "mean": round(sum(v) / len(v), 1)}
        tier_stats[str(n)] = st
    collisions = sum(1 for s in samples
                     if s["recency_gold"] is not None and s["recency_gold"] == s["gold"])
    over4096 = sum(1 for s in samples if s["n_chars"] > 4096)

    out = {
        "experiment": "P0.19 长锚点测试集（512–4096：干扰 + 问句式 + 噪声）",
        "seed": SEED, "n_anchors": 100, "tiers_filler_count": TIERS,
        "templates": {"repeat": ADD_T + " … + " + ADD_T,
                      "interr": ADD_T + " … + " + INTERR,
                      "noise": ADD_T + " … 噪声串 … + " + ADD_T},
        "construction": "锚点题在最前；repeat=末尾重复原题；interr=末尾换成 held-out 问句"
                        "（'第一个题结果是多少？'）；noise=干扰题换成同长度数字噪声串",
        "token_lengths": tier_stats,
        "validity": {"all_chars_in_vocab": not missing,
                     "recency_equals_gold_collisions": collisions,
                     "rows_over_4096_tokens": over4096,
                     "note": "字符级 token；长度=字符数"},
        "samples": samples,
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("samples", len(samples), "| over4096", over4096, "| collisions", collisions)
    for k, v in tier_stats.items():
        print(" tier N=%s" % k, {kk: vv["mean"] for kk, vv in v.items()})


if __name__ == "__main__":
    main()
