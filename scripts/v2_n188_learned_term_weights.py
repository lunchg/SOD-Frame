"""v2_n188_learned_term_weights.py -- learn which characters matter, instead of hard-coding.

n187 measured four hand-written extraction rules and none won everywhere:

    rule           name   span   paraphrase
    all_chars      .260  1.000  1.000
    idf_weighted   .360  1.000  1.000
    bigram_first   .860  1.000  0.041
    rare_chars     .080   .140   .878

The pattern is that a fixed rule cannot tell 请问 from 沈门券, because both are characters and
both have a document frequency. What separates them is not their frequency but their
PREDICTIVE ROLE: 请问 appears wherever a question appears, 沈门券 appears where that person
appears. That distinction is learnable, and the training signal is free -- the index itself
knows which page each question is about, so every (question, gold page) pair is a label.

So this learns one number per character: a query-side weight w[c] saying how much c should
contribute when ranking. Training is a simple ranking objective:

    score(page | q) = sum over c in q of w[c] * idf(c) * (c occurs in page)
    loss = softmax cross-entropy over pages, computed on a shortlist to keep it cheap

Why a shortlist: scoring all 2147 pages for every training question is wasteful, and the
negatives that matter are the ones the current ranker almost gets wrong. The shortlist is the
top 20 by unweighted idf plus the gold page, which is where the learning signal lives.

Reported honestly:

    the held-out split is by PAGE, so a question about a page never trained on
    the baseline is the hand-written idf rule, trained under identical conditions
    the learned weights are printed, because "请问 has weight ~0" is a checkable claim
"""
import io
import json
import math
import os
import random
import re
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n188_learned_weights.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def say(*a):
    print(*a, flush=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - s) / d, (c + s) / d)


def load_chars(n_chars, seed=1):
    rng = random.Random(seed)
    size = os.path.getsize(CORPUS)
    off = rng.randrange(100_000_000, size - n_chars * 4 - 1_000_000)
    with io.open(CORPUS, "rb") as fh:
        fh.seek(off)
        raw = fh.read(int(n_chars * 3.5))
    text = raw.decode("utf-8", errors="ignore")
    cut = text.find("\n")
    if 0 < cut < 400:
        text = text[cut + 1:]
    return text[:n_chars]


def split_pages(text, page_chars=500):
    pages, buf = [], ""
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        while len(para) > page_chars:
            pages.append(para[:page_chars])
            para = para[page_chars:]
        if len(buf) + len(para) <= page_chars:
            buf += para
        else:
            if buf:
                pages.append(buf)
            buf = para
    if buf:
        pages.append(buf)
    return [p for p in pages if len(p) >= 120]


NAME_RE = re.compile(r"[\u4e00-\u9fff]{2,3}(?=(?:说|道|问|想|看|笑|站|走|坐|拿))")


class Store:
    def __init__(self, pages, vocab):
        self.pages = pages
        self.n = len(pages)
        self.c2i = {c: i for i, c in enumerate(vocab)}
        self.uni = {}
        for pid, p in enumerate(pages):
            for c in set(p):
                self.uni.setdefault(c, []).append(pid)
        # per-page char set as index tensors, for fast shortlist scoring
        self.page_chars = []
        for p in pages:
            self.page_chars.append({self.c2i[c] for c in set(p) if c in self.c2i})

    def idf(self, c):
        df = len(self.uni.get(c, ()))
        if df == 0:
            return 0.0
        return math.log(1.0 + self.n / df)

    def idf_vec(self):
        v = torch.zeros(len(self.c2i))
        for c, i in self.c2i.items():
            v[i] = self.idf(c)
        return v

    def shortlist(self, q, idf, k=20):
        """top-k pages by unweighted idf, plus nothing else -- negatives that matter."""
        qc = {self.c2i[c] for c in set(q) if c in self.c2i}
        if not qc:
            return []
        score = {}
        for i in qc:
            for pid in self.uni.get(list(self.c2i)[i], ()):
                score[pid] = score.get(pid, 0.0) + float(idf[i])
        return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def main():
    text = load_chars(1_000_000, seed=1)
    pages = split_pages(text)
    chars = set()
    for p in pages:
        chars |= set(p)
    vocab = sorted(chars)
    st = Store(pages, vocab)
    idf = st.idf_vec()
    say("== %s chars, %d pages, %d chars in vocabulary =="
        % (f"{len(text):,}", len(pages), len(vocab)))

    # ---- build (question, gold page) pairs from the index itself ----------------------
    rng = random.Random(9)
    occ = {}
    for pid, p in enumerate(pages):
        for m in set(NAME_RE.findall(p)):
            occ.setdefault(m, []).append(pid)
    names = [(m, pids[0]) for m, pids in occ.items()
             if len(pids) == 1 and sum(1 for p in pages if m in p) == 1]
    rng.shuffle(names)

    span_pids = rng.sample(range(len(pages)), 400)
    pairs = []
    for m, pid in names[:200]:
        pairs.append(("请问%s是什么人？" % m, pid))
    for pid in span_pids[:200]:
        pairs.append((pages[pid][20:40] + "这句话是谁说的？", pid))
    # paraphrase-shaped questions: rare characters scattered, which is what n187 measured
    for pid in span_pids[200:350]:
        p = pages[pid]
        cs = [c for c in p if c not in "，。！？、；：“”‘’\n\t 　"]
        if len(cs) < 10:
            continue
        r = random.Random(pid)
        pairs.append(("".join(r.sample(cs, 5)) + "是怎么回事", pid))
    rng.shuffle(pairs)
    say("  %d (question, gold page) pairs built from the index itself" % len(pairs))

    # held-out split BY PAGE: a question about a page never trained on
    train_pages = set()
    rng2 = random.Random(3)
    all_pids = list({pid for _, pid in pairs})
    held = set(rng2.sample(all_pids, max(1, len(all_pids) // 5)))
    train = [x for x in pairs if x[1] not in held]
    test = [x for x in pairs if x[1] in held]
    say("  split by page: %d train / %d test (%d held-out pages)"
        % (len(train), len(test), len(held)))

    # ---- train one weight per character ---------------------------------------------
    w = torch.nn.Parameter(torch.ones(len(vocab)))
    opt = torch.optim.Adam([w], lr=0.05)
    say("\n== training: learn a query-side weight per character ==")
    BATCH = 32
    for ep in range(12):
        rng3 = random.Random(100 + ep)
        rng3.shuffle(train)
        tot = 0.0
        nb = 0
        for i in range(0, len(train) - BATCH, BATCH):
            batch = train[i:i + BATCH]
            # score each candidate page in the shortlist
            # Build the whole batch as tensors FIRST, then take one differentiable score.
            # The first version accumulated floats per page (float((w*hit*idf).sum())), which
            # detaches the graph, so loss.backward() had nothing to differentiate.
            rows, targets = [], []
            for q, gold in batch:
                cand = st.shortlist(q, idf, k=20)
                if gold not in cand:
                    cand = cand[:-1] + [gold]
                qc = [st.c2i[c] for c in set(q) if c in st.c2i]
                if not qc:
                    continue
                # [n_cand, vocab] indicator of which query chars each candidate contains
                H = torch.zeros(len(cand), len(vocab))
                for r, pid in enumerate(cand):
                    pc = st.page_chars[pid]
                    for i2 in qc:
                        if i2 in pc:
                            H[r, i2] = 1.0
                rows.append(H)
                targets.append(cand.index(gold))
            if len(rows) < 2:
                continue
            L = max(h.shape[0] for h in rows)
            H = torch.zeros(len(rows), L, len(vocab))
            for r, h in enumerate(rows):
                H[r, :h.shape[0]] = h
            # score[r, c] = sum over query chars present in candidate c of w * idf
            score = (H * (w * idf).unsqueeze(0).unsqueeze(0)).sum(-1)
            mask = torch.zeros(len(rows), L)
            for r, h in enumerate(rows):
                mask[r, :h.shape[0]] = 1.0
            score = score.masked_fill(mask == 0, -1e9)
            loss = torch.nn.functional.cross_entropy(score, torch.tensor(targets))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
        if nb and ep % 3 == 0:
            say("  epoch %2d  loss %.4f" % (ep, tot / nb))

    wf = w.detach()

    # ---- evaluate: learned vs hand-written idf ---------------------------------------
    say("\n== evaluation on held-out pages ==")

    def score_rule(q, gold, use_learned, k=5):
        cand = st.shortlist(q, idf, k=50)
        if gold not in cand:
            cand = cand + [gold]
        qc = [st.c2i[c] for c in set(q) if c in st.c2i]
        if not qc:
            return -1
        s = []
        for pid in cand:
            pc = st.page_chars[pid]
            tot_w = 0.0
            for i2 in qc:
                if i2 in pc:
                    tot_w += float(wf[i2] * idf[i2]) if use_learned else float(idf[i2])
            s.append((tot_w, pid))
        s.sort(key=lambda kv: -kv[0])
        order = [p for _, p in s[:k]]
        return order.index(gold) if gold in order else -1

    for use_learned in (False, True):
        hits = {1: 0, 5: 0}
        n = 0
        for q, gold in test:
            r = score_rule(q, gold, use_learned)
            if r < 0:
                n += 1
                continue
            hits[1] += int(r < 1)
            hits[5] += int(r < 5)
            n += 1
        lo, hi = wilson(hits[1], n)
        say("  %-12s top1 %.3f [%.3f,%.3f] top5 %.3f  (n=%d)"
            % ("learned" if use_learned else "idf baseline",
               hits[1] / n, lo, hi, hits[5] / n, n))

    # ---- what did it learn? ----------------------------------------------------------
    say("\n== what the learned weights say about specific characters ==")
    probe = ["请", "问", "什", "么", "是", "人", "的", "了", "在", "他",
             "说", "道", "谁", "哪", "里", "多", "少", "怎", "回", "事"]
    for c in probe:
        if c in st.c2i:
            i = st.c2i[c]
            say("  %s  learned %.4f  idf %.4f" % (c, float(wf[i]), float(idf[i])))
    top = sorted(range(len(vocab)), key=lambda i: -float(wf[i] * idf[i]))[:12]
    say("  highest learned contribution: %s"
        % " ".join(vocab[i] for i in top))
    bot = sorted(range(len(vocab)), key=lambda i: float(wf[i] * idf[i]))[:12]
    say("  lowest  learned contribution: %s"
        % " ".join(vocab[i] for i in bot))

    # ---------------- verdict ----------------
    say("\n== reading ==")
    say("  the question was whether the precise-word extractor can LEARN which characters")
    say("  matter, instead of a hand-written stop list. Training signal is the index itself:")
    say("  every question's gold page is a free label.")
    json.dump({"vocab": len(vocab), "pairs": len(pairs),
               "train": len(train), "test": len(test)},
              io.open(OUT.replace(".json", "_meta.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT.replace(".json", "_meta.json"))


if __name__ == "__main__":
    main()
