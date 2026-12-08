"""n115: does real text have the access locality that makes prefetching pay off?

n114 measured paging but did not measure whether a real workload HAS the locality the
scheme depends on. Its 0.803 hit rate was constructed by me, not observed. This script
removes that assumption and measures locality from actual text.

The engine analogy that motivates the question: a GPU never sweeps a texture atlas in
linear order, it prefetches along the camera frustum. A model's analogue of "camera
direction" is "what the current conversation is about". If real text has no such
direction, prefetching has nothing to predict and the paged scheme is just an LRU over
a random access stream.

Method, stated before looking at the answer:

  * split a real Chinese corpus into blocks of B characters (each block is one state
    page, as in n114)
  * build an access sequence the way a conversation uses memory: stay on a topic for a
    while, then jump. Concretely, walk the text and at each query position look up the
    block that is semantically CLOSEST to the recent context window, not the block that
    is next in file order. Closeness = cosine over character-bigram vectors, which is
    cheap and needs no trained model.
  * also generate two reference sequences: pure sweep (file order) and pure random.
    Those bracket the answer. If the semantic sequence does not beat random, there is no
    locality to exploit.

The decision rule, fixed in advance:
    hit rate (semantic) >= 0.6   -> locality exists, prefetch is worth building
    0.3 .. 0.6                  -> weak, partial benefit
    below 0.3                   -> no usable locality, drop this direction
"""
import io
import json
import math
import os
import random
import re
import sys
from collections import Counter, OrderedDict

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n115_locality.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def say(*a):
    print(*a, flush=True)


def load_text(nbytes=12_000_000, offset=30_000_000):
    with io.open(CORPUS, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(nbytes)
    for cut in range(4):
        try:
            return raw[:len(raw) - cut].decode("utf-8")
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def bigram_vec(text, top_id, top_chars):
    """sparse binary bag of character bigrams -> tensor over top_id space, L2-normed"""
    v = torch.zeros(len(top_chars), dtype=torch.float32)
    pos = {c: i for i, c in enumerate(top_chars)}
    for i in range(len(text) - 1):
        a, b = text[i], text[i + 1]
        ia, ib = pos.get(a), pos.get(b)
        if ia is None or ib is None:
            continue
        v[(ia * 131 + ib) % len(top_chars)] += 1.0
    n = v.norm()
    return v / n if n > 0 else v


class LRU:
    def __init__(self, resident):
        self.resident = resident
        self.lru = OrderedDict()
        self.hits = 0
        self.misses = 0

    def access(self, blk):
        if blk in self.lru:
            self.lru.move_to_end(blk)
            self.hits += 1
        else:
            self.misses += 1
            self.lru[blk] = 1
            if len(self.lru) > self.resident:
                self.lru.popitem(last=False)

    def rate(self):
        t = self.hits + self.misses
        return self.hits / max(1, t)


def main():
    B = 1024                       # chars per block = one state page (matches T)
    say("== real-text locality: is there anything for a prefetcher to predict? ==")
    text = load_text()
    say("   corpus slice: %d chars from offset 30 MB" % len(text))
    n_blocks = len(text) // B
    blocks = [text[i * B:(i + 1) * B] for i in range(n_blocks)]
    say("   blocks: %d x %d chars" % (n_blocks, B))

    # bigram vocabulary over the most common characters (cheap semantic proxy)
    cnt = Counter(text)
    top_chars = [c for c, _ in cnt.most_common(600)]
    say("   semantic space: %d most common chars, hashed bigrams" % len(top_chars))

    say("   embedding %d blocks..." % n_blocks)
    embs = torch.stack([bigram_vec(b, 600, top_chars) for b in blocks])
    sim = embs @ embs.T                     # [n_blocks, n_blocks] block similarity

    # ---- three access sequences ----
    # 1. sweep: file order (n114's worst case)
    sweep = [i % n_blocks for i in range(4000)]

    # 2. random
    rng = random.Random(0)
    randseq = [rng.randrange(n_blocks) for _ in range(4000)]

    # 3. semantic: at each step, go to a block similar to the last few accessed
    #    (this models "user keeps talking about the same thing")
    semseq = []
    cur = 0
    recent = [cur]
    for step in range(4000):
        if step % 40 == 0:               # occasional topic jump
            cur = rng.randrange(n_blocks)
        else:
            ctx = torch.stack([embs[j] for j in recent[-3:]]).mean(0)
            scores = embs @ ctx
            topk = torch.topk(scores, 6).indices.tolist()
            cur = topk[rng.randrange(len(topk))]
        semseq.append(cur)
        recent.append(cur)

    say("\n   %-10s %9s %9s %9s %9s %9s"
        % ("sequence", "resident", "hits", "misses", "hit rate", "verdict"))
    rows = {}
    for name, seq in (("sweep", sweep), ("random", randseq), ("semantic", semseq)):
        for resident in (16, 32, 64):
            L = LRU(resident)
            for b in seq:
                L.access(b)
            v = ("prefetch pays" if L.rate() >= 0.6
                 else ("weak" if L.rate() >= 0.3 else "no locality"))
            say("   %-10s %9d %9d %9d %9.3f %9s"
                % (name, resident, L.hits, L.misses, L.rate(), v))
            rows["%s_r%d" % (name, resident)] = {
                "hit_rate": round(L.rate(), 3), "hits": L.hits, "misses": L.misses}
        say("")

    # ---- how similar are near neighbours vs far ones? (the locality itself) ----
    say("   block similarity by distance (mean over %d blocks):" % n_blocks)
    for off in (1, 2, 4, 8, 32, 128):
        if off >= n_blocks:
            break
        vals = [float(sim[i, i + off]) for i in range(0, n_blocks - off)]
        say("      distance %4d chars: mean cosine %.3f"
            % (off * B, sum(vals) / len(vals)))

    say("\n   reading (rule fixed before the run):")
    sem = max(rows["semantic_r%d" % r]["hit_rate"] for r in (16, 32, 64))
    rnd = max(rows["random_r%d" % r]["hit_rate"] for r in (16, 32, 64))
    say("      best semantic %.3f vs random %.3f" % (sem, rnd))
    if sem >= 0.6:
        verdict = ("LOCALITY EXISTS -- semantic access reaches %.3f, so a prefetcher has "
                   "something to predict. LOD + double-buffering is worth building." % sem)
    elif sem >= 0.3:
        verdict = ("WEAK LOCALITY -- %.3f. Paging gives partial benefit only." % sem)
    else:
        verdict = ("NO USABLE LOCALITY -- %.3f. Drop the prefetch direction: at this "
                   "corpus the access stream is effectively random." % sem)
    say("      -> %s" % verdict)

    json.dump({"blocks": n_blocks, "capital_block_chars": B, "rows": rows,
               "semantic_best": sem, "random_best": rnd, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
