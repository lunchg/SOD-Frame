"""P3b specialist vocab for SOD V1.0 0.25OC.

Rules (per spec):
  - digits 0-9 are single tokens (multi-digit numbers are digit sequences)
  - keep <BOS> <EOS> <PAD> <UNK>
  - every other character keeps its corpus frequency order, capped so vocab < 1500
Character-level so OOV is measurable and the embedding stays tiny.
"""
from __future__ import annotations

import json
import os
from collections import Counter

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")

SPECIALS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
DIGITS = [str(d) for d in range(10)]
VOCAB_CAP = 1500


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def build(cap=VOCAB_CAP):
    corpora = load_jsonl(os.path.join(RUNS, "simple_train.jsonl")) + \
        load_jsonl(os.path.join(DATA, "train.jsonl"))
    cnt = Counter()
    for it in corpora:
        cnt.update(it["prompt"])
        cnt.update(it["answer"])
    chars = [c for c, _ in cnt.most_common() if c not in DIGITS]
    keep = chars[: max(0, cap - len(SPECIALS) - len(DIGITS))]
    toks = SPECIALS + DIGITS + keep
    return toks, cnt


def encode(text, stoi, unk=3):
    return [stoi.get(ch, unk) for ch in text]


def oov_rate(items, stoi):
    tot = oov = 0
    for it in items:
        for t in (it["prompt"], it["answer"]):
            for ch in t:
                tot += 1
                if ch not in stoi:
                    oov += 1
    return oov / max(1, tot), oov, tot


def main():
    toks, cnt = build()
    stoi = {t: i for i, t in enumerate(toks)}
    out = {"vocab_size": len(toks), "cap": VOCAB_CAP, "n_specials": len(SPECIALS),
           "digits_single_token": True, "tie_word_embeddings": True,
           "distinct_chars_in_corpus": len(cnt),
           "top_chars": [c for c, _ in cnt.most_common(30)]}
    for split, path in (("simple_dev", os.path.join(RUNS, "simple_dev.jsonl")),
                        ("simple_test", os.path.join(RUNS, "simple_test.jsonl")),
                        ("arith_dev", os.path.join(DATA, "dev.jsonl")),
                        ("arith_test", os.path.join(DATA, "test.jsonl"))):
        if not os.path.exists(path):
            continue
        r, oov, tot = oov_rate(load_jsonl(path), stoi)
        out[split] = {"oov_rate": round(r, 6), "oov_tokens": oov, "tokens": tot}
    json.dump({"tokens": toks, **{k: v for k, v in out.items() if k != "top_chars"}},
              open(os.path.join(RUNS, "sod_v1_vocab.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
