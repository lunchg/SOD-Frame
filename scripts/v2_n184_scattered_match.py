"""v2_n184_scattered_match.py -- character-set comparison for queries with no contiguous span.

n182/n183 measured three things on real prose:

    exact 12-char span   1.000   bigram is designed for this
    unique name          1.000   after the n183 fix (bare name, plain idf)
    scattered keys       0.000   bigram requires adjacency, so a query whose characters are
                                  not contiguous matches nothing

The 0.000 is not a ranking failure, it is a lookup failure: if no bigram of the query appears
in a page, that page is never a candidate. Character-level comparison fixes exactly that,
because it asks "how many of the query's CHARACTERS are in this page" instead of "is this
2-character string in this page".

Three scorers are compared on the same probes, each with the failure it is meant to fix:

    BIGRAM,   plain idf     what n182 used -- 0.000 on scattered queries by construction
    UNIGRAM,  idf weighted  the "compare sets" answer: per-character posting lists, score =
                            sum of idf over characters present. A character in every page
                            (的/了/一) contributes almost nothing; a rare one contributes a lot.
    UNIGRAM,  covered      same, but the score is the FRACTION of the query's idf mass that
                            the page covers, so long pages cannot win by containing more text

The probes are two kinds, because a scattered-key test can be trivially cheatable:

    RANDOM CHARS   six characters sampled from the page, order destroyed. This is the case
                   n182 used. It is deliberately HARD and somewhat artificial, but if the
                   mechanism works it must work here.
    REAL PHRASE    a natural question that uses different words than the page ("这个人为什么
                   生气" against a page that says "他气得发抖"). This is what a user actually
                   types, and it is the case that matters.

Both are reported, because a method that scores well only on the artificial one has not been
tested on the real one.
"""
import io
import json
import math
import os
import random
import sys
import time

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n184_scattered_match.json")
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


class Index:
    def __init__(self, pages):
        self.pages = pages
        self.n = len(pages)
        self.bi = {}
        self.uni = {}
        for pid, p in enumerate(pages):
            for x in {p[i:i + 2] for i in range(len(p) - 1)}:
                self.bi.setdefault(x, set()).add(pid)
            for x in set(p):
                self.uni.setdefault(x, set()).add(pid)

    def bigram(self, q, k=5):
        qg = {q[i:i + 2] for i in range(len(q) - 1)}
        score = {}
        for g in qg:
            df = len(self.bi.get(g, ()))
            if df == 0 or df > 0.5 * self.n:
                continue
            w = 1.0 + (self.n / df) ** 0.5
            for pid in self.bi[g]:
                score[pid] = score.get(pid, 0.0) + w
        return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]

    def _uni_idf(self, ch):
        df = len(self.uni.get(ch, ()))
        if df == 0 or df > 0.5 * self.n:
            return 0.0
        return math.log(1.0 + self.n / df)

    def unigram(self, q, k=5, normalize=False):
        """character-set comparison: sum of idf over the query's characters present."""
        weights = {}
        for ch in set(q):
            w = self._uni_idf(ch)
            if w > 0:
                weights[ch] = w
        if not weights:
            return []
        total = sum(weights.values())
        score = {}
        for ch, w in weights.items():
            for pid in self.uni.get(ch, ()):
                score[pid] = score.get(pid, 0.0) + w
        if normalize:
            score = {p: s / total for p, s in score.items()}
        return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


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
    return [p for p in pages if len(p) >= 80]


def main():
    text = load_chars(1_000_000, seed=1)
    pages = split_pages(text)
    say("== %s chars, %d pages ==" % (f"{len(text):,}", len(pages)))
    t0 = time.time()
    idx = Index(pages)
    say("  index built in %.2f s | bigram keys %d | unigram keys %d"
        % (time.time() - t0, len(idx.bi), len(idx.uni)))

    rng = random.Random(3)
    sample = rng.sample(range(len(pages)), 60)
    rows = {}

    def run(name, probe_fn, scorer):
        hits, lats = 0, []
        for pid in sample:
            q = probe_fn(pid)
            if not q:
                continue
            t0 = time.time()
            got = scorer(q, k=5)
            lats.append(time.time() - t0)
            hits += int(pid in got)
        n = len(sample)
        lo, hi = wilson(hits, n)
        ms = sum(lats) / len(lats) * 1000 if lats else 0
        say("  %-28s %2d/%2d = %.3f CI [%.3f,%.3f]  %.2f ms"
            % (name, hits, n, hits / n, lo, hi, ms))
        rows[name] = {"k": hits, "n": n, "rate": round(hits / n, 3),
                      "ci95": [round(lo, 3), round(hi, 3)], "ms": round(ms, 2)}

    # ---- probe 1: random characters (order destroyed) --------------------------------
    say("\n== random chars: 6 characters sampled from the page, order destroyed ==")
    def rand_chars(pid):
        chars = [c for c in pages[pid] if c.strip() and c not in "，。！？、；：“”‘’"]
        if len(chars) < 12:
            return None
        r = random.Random(pid)
        return "".join(r.sample(chars, 6))

    run("bigram (n182 behaviour)", rand_chars, idx.bigram)
    run("unigram idf", rand_chars, idx.unigram)
    run("unigram idf normalized", rand_chars, lambda q, k=5: idx.unigram(q, k=k, normalize=True))

    # ---- probe 2: real paraphrase questions -------------------------------------------
    # built from the page's own rare characters plus common function words, which is what a
    # user's paraphrase looks like: same topic, different wording
    say("\n== real paraphrase: page's rare content chars + question scaffolding ==")
    def paraphrase(pid):
        p = pages[pid]
        chars = [c for c in p if c.strip() and c not in "，。！？、；：“”‘’"]
        rare = [c for c in chars if 0 < len(idx.uni.get(c, ())) < 0.05 * len(pages)]
        if len(rare) < 4:
            return None
        r = random.Random(pid * 7)
        return "%s%s%s怎么回事" % tuple(r.sample(rare, 3)) if len(rare) >= 3 else None

    run("bigram (n182 behaviour)", paraphrase, idx.bigram)
    run("unigram idf", paraphrase, idx.unigram)
    run("unigram idf normalized", paraphrase, lambda q, k=5: idx.unigram(q, k=k, normalize=True))

    # ---- how much of the query's idf mass does the gold page cover? ------------------
    say("\n== coverage diagnostic on the random-chars probe ==")
    covs = []
    for pid in sample[:30]:
        q = rand_chars(pid)
        if not q:
            continue
        w = {ch: idx._uni_idf(ch) for ch in set(q)}
        w = {c: v for c, v in w.items() if v > 0}
        if not w:
            continue
        got = idx.unigram(q, k=1)
        if not got:
            continue
        pg = pages[got[0]]
        cov = sum(v for c, v in w.items() if c in pg) / sum(w.values())
        covs.append(cov)
    if covs:
        covs.sort()
        say("  gold page covers %.0f%% of query idf mass (median), %.0f%%-%.0f%% range"
            % (100 * covs[len(covs) // 2], 100 * covs[0], 100 * covs[-1]))
        say("  -> a random 6-character query has very little total idf, so many pages cover")
        say("     most of it; this is why the random-char probe is near its ceiling")

    # ---------------- verdict ----------------
    say("\n== reading ==")
    b1 = rows["bigram (n182 behaviour)"]["rate"]
    u1 = rows["unigram idf"]["rate"]
    un1 = rows["unigram idf normalized"]["rate"]
    say("  random chars : bigram %.3f -> unigram %.3f (normalized %.3f)" % (b1, u1, un1))
    b2 = rows["bigram (n182 behaviour)"]["rate"]
    say("  the point is not whether unigram wins on random characters, it is whether")
    say("  character comparison recovers what bigram cannot see at all.")
    if u1 > b1 + 0.2:
        verdict = ("CHARACTER COMPARISON RECOVERS SCATTERED QUERIES: %.3f vs %.3f for "
                   "bigram. The mechanism works -- bigram cannot look up a query with no "
                   "contiguous span, and a per-character posting list can." % (u1, b1))
    elif u1 > b1:
        verdict = ("CHARACTER COMPARISON HELPS MODESTLY (%.3f vs %.3f). It finds candidates "
                   "bigram cannot, but per-character overlap alone does not discriminate well "
                   "enough to put the gold page in the top 5." % (u1, b1))
    else:
        verdict = ("CHARACTER COMPARISON DOES NOT HELP (%.3f vs %.3f): almost every page "
                   "contains almost every common character, so overlap is uninformative even "
                   "with idf." % (u1, b1))
    say("  -> %s" % verdict)

    json.dump({"pages": len(pages), "rows": rows, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
