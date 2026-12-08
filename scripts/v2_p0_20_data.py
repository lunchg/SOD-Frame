"""P0.20 数据层：拆掉 P0.19 的两处混杂。

1) 训练集 v2_p0_20_train.jsonl（20,000 行 = 10,000 原有 + 10,000 跨 chunk 监督）
   跨 chunk 模板：锚点题（chunk 1）+ N 个干扰题 + "第一步结果是多少？"（末 chunk）
   N>=2 时 prompt+answer > 50 token -> 至少一次 carry；答案只能在 state 里找到。
   （末端不重复原题；repeat 可局部重算的问题被移除。）
2) 评测集 v2_p0_20_anchor_crosschunk.json
   tiers（filler 数）[0,2,4,8,29,64,129,198,226] -> token 26/60/94/162/519/1114/2219/3392/3868
   kinds: "firststep"（主判据，跨 chunk 必需）与 "noise"（灌噪声，低价值填充）
   另保留 P0.19 的 repeat/interr 集作对照（repeat 可局部重算、interr 语言 OOD，均不进主判据）。

输出：runs/v2_p0_20_train.jsonl、runs/v2_p0_20_anchor_crosschunk.json、
      runs/v2_p0_20_long_context_data.md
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

ADD_T = "计算 %d + %d。只输出数字。"
ASK = "第一步结果是多少？"
SEED = 20261220
N_TRAIN = 4000
N_NEW = 16000
TIERS = [0, 2, 4, 8, 29, 64, 129, 198, 226]


def main():
    vocab = set(json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"),
                               encoding="utf-8"))["tokens"])
    pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    rng = random.Random(SEED)
    nz = random.Random(SEED + 1)

    # ---------- 训练集 ----------
    old = [json.loads(x) for x in open(os.path.join(RUNS, "simple_train_p15.jsonl"),
                                       encoding="utf-8")]
    old_s = rng.sample(old, N_TRAIN)
    new = []
    for i in range(N_NEW):
        a, b = pairs[rng.randrange(len(pairs))]
        n = rng.choices([0, 1, 2, 3, 4], weights=[2, 8, 40, 30, 20])[0]
        others = [p for p in pairs if p != (a, b)]
        fill = [ADD_T % p for p in rng.sample(others, n)]
        prompt = "".join([ADD_T % (a, b)] + fill + [ASK])
        new.append({"prompt": prompt, "answer": str(a + b),
                    "source": "crosschunk", "n_fillers": n})
    merged = old_s + new
    rng.shuffle(merged)
    with open(os.path.join(RUNS, "v2_p0_20_train.jsonl"), "w", encoding="utf-8") as f:
        for it in merged:
            f.write(json.dumps({"prompt": it["prompt"], "answer": it["answer"]},
                               ensure_ascii=False) + "\n")

    # 长度分布（含 prompt+answer+2 EOS）
    def seqlen(d):
        return len(encode(d["prompt"], {})) + len(encode(d["answer"], {})) + 2

    lens = sorted(seqlen(d) for d in merged)
    n_cross = sum(1 for d in new if seqlen(d) > 50)
    train_stats = {"rows": len(merged), "old": len(old_s), "new": len(new),
                   "new_over_50_tok": n_cross,
                   "len_min": lens[0], "len_max": lens[-1],
                   "len_p50": lens[len(lens) // 2],
                   "len_p90": lens[int(0.9 * (len(lens) - 1))],
                   "len_p99": lens[int(0.99 * (len(lens) - 1))]}

    # ---------- 评测集 ----------
    anchors = [pairs[rng.randrange(len(pairs))] for _ in range(100)]
    noise_pool = [("".join(nz.choice("0123456789") for _ in range(nz.randint(10, 14))) + "，")
                  for _ in range(max(TIERS))]
    samples, lens_by = [], {str(n): {"firststep": [], "noise": []} for n in TIERS}
    for i, (a, b) in enumerate(anchors):
        others = [p for p in pairs if p != (a, b)]
        fill = [ADD_T % p for p in rng.sample(others, max(TIERS))]
        for n in TIERS:
            for kind in ("firststep", "noise"):
                body = fill[:n] if kind == "firststep" else noise_pool[:n]
                prompt = "".join([ADD_T % (a, b)] + body + [ASK])
                nt = len(encode(prompt, {}))
                samples.append({"id": "p020-%03d-N%d-%s" % (i, n, kind),
                                "tier": n, "kind": kind, "prompt": prompt,
                                "gold": str(a + b), "anchor_pair": [a, b],
                                "n_chars": nt})
                lens_by[str(n)][kind].append(nt)

    missing = {}
    for s in samples:
        miss = sorted(c for c in set(s["prompt"]) if c not in vocab)
        if miss:
            missing[s["id"]] = miss
    if missing:
        raise SystemExit("缺字: %s" % list(missing.items())[:3])

    tiers = {}
    for n in TIERS:
        tiers[str(n)] = {k: {"min": min(v), "max": max(v),
                             "mean": round(sum(v) / len(v), 1)}
                         for k, v in lens_by[str(n)].items()}
    out = {"experiment": "P0.20 跨 chunk 长锚点（问句式在训练分布内）",
           "seed": SEED, "n_anchors": 100, "tiers_filler_count": TIERS,
           "template": {"anchor": ADD_T, "ask": ASK,
                        "construction": "锚点题 + N 干扰 + '第一步结果是多少？'；gold=锚点答案；"
                                        "末端不重复原题 -> 只能靠跨 chunk state"},
           "token_lengths": tiers,
           "validity": {"all_chars_in_vocab": not missing,
                        "over_4096": sum(1 for s in samples if s["n_chars"] > 4096)},
           "samples": samples}
    json.dump(out, open(os.path.join(RUNS, "v2_p0_20_anchor_crosschunk.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

    md = """# P0.20 长上下文数据（拆 P0.19 两处混杂）

## 训练集 `v2_p0_20_train.jsonl`

- 组成：%d 行 = %d 原有算术 + %d 跨 chunk 监督（seed %d，打散）。
- 跨 chunk 模板：`计算 a + b。只输出数字。` → N 个干扰题 → `第一步结果是多少？`
  - **末端不重复原题**：P0.19 的 repeat 档可局部重算，本轮移除该形态。
  - `--chunk-len 50` 下 N≥2（prompt+answer > 50 token）必须跨 chunk；
    模型若不用 state，末 chunk 看不到锚点，CE 无法下降。
- 长度：min %d / p50 %d / p90 %d / p99 %d / max %d；新样本中 >50 token 的有 %d 条。

## 评测集 `v2_p0_20_anchor_crosschunk.json`

| filler N | 0 | 2 | 4 | 8 | 29 | 64 | 129 | 198 | 226 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 平均 token（firststep） | %s |

- `firststep`：主判据（问题在末 chunk、锚点在 chunk 1，跨 chunk 必需）。
- `noise`：低价值填充（同长度数字噪声串），验「灌填充 acc 不降」。
- `interr`/`repeat`（P0.19 集）仍同表报，但 repeat 可局部重算、interr 语言 OOD，**均不进主判据**。

## 饱和度

- 短档 N=0（约 26 token，单 chunk）为天花板对照；N=2（约 60 token）是第一次 carry。
- 长档 519–3868 token 若与 N=0 同高 -> 机制成立；若全 0 -> 地板，标 INCONCLUSIVE_*，
  不得据此单独判机制失败（同表报 a 分布与 τ_eff）。
""" % (train_stats["rows"], train_stats["old"], train_stats["new"], SEED,
       train_stats["len_min"], train_stats["len_p50"], train_stats["len_p90"],
       train_stats["len_p99"], train_stats["len_max"],
       train_stats["new_over_50_tok"],
       " | ".join(str(tiers[str(n)]["firststep"]["mean"]) for n in TIERS))
    open(os.path.join(RUNS, "v2_p0_20_long_context_data.md"), "w",
         encoding="utf-8").write(md)
    print(json.dumps({"train": train_stats, "tiers": {k: v["firststep"]["mean"]
                                                     for k, v in tiers.items()},
                      "over4096": out["validity"]["over_4096"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
