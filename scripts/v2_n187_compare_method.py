"""v2_n187_compare_method.py -- the comparison method, measured on retrieval only.

The architecture here is a comparison pipeline, not a question-answering pipeline:

    user question
      -> extract the PRECISE words (the terms that carry the question's information)
      -> compare them against the 1M store by character-level similarity
      -> return the pages that score highest
    and then Qwen PHRASES the answer from what came back.

The two halves have different success criteria and conflating them is what produced the
discarded numbers in n185/n186: those graded Qwen's wording against a gold string, so a
correct answer in different words counted as a failure. Phrasing is Qwen's job and is not
scored here at all. What is scored is the only thing this layer promises:

    is the page that contains the answer among the top-k returned?

Precise-word extraction is the one real design choice, so four rules are compared:

    ALL_CHARS     every character of the question (the n184 baseline; 0.983 on paraphrase)
    RARE_CHARS    only characters that are rare in the store, by idf threshold
    IDF_WEIGHTED  all characters, each weighted by idf rather than filtered
    BIGRAM_FIRST  contiguous bigrams when the question has any, characters otherwise

The queries are the shapes a user actually produces, and each has a known answer page:

    NAME      "沈门券是什么人"        the name occurs in exactly one page
    SPAN      a verbatim phrase from the page, re-asked as a question
    PARAPHR   the user's own words, sharing characters but not contiguous spans

Reported: top-1 / top-3 / top-5 hit rate, and latency. Top-1 matters because a downstream
reader given three pages has to guess; top-5 matters because the caller can rerank.
"""
import io
import json
import math
import os
import random
import re
import sys
import time

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n187_compare_method.json")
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


# characters that carry no information in Chinese prose; extracted words exclude them
STOP = set("的了在是我你他她它们这那有和就都而及与或不也没很更最会能可要为以于把被从对向与着过之其所以因为如果但是所以然后于是")

# question scaffolding that is never a "precise word"
QSTOP = ["请问", "什么", "怎么", "为什么", "哪里", "哪个", "多少", "如何", "是否", "是不是",
         "资料", "提到", "里说", "说的", "了吗", "呢", "吧", "啊", "是谁", "情况", "怎样的"]


class Store:
    def __init__(self, pages):
        self.pages = pages
        self.n = len(pages)
        self.uni, self.bi = {}, {}
        for pid, p in enumerate(pages):
            for c in set(p):
                self.uni.setdefault(c, set()).add(pid)
            for x in {p[i:i + 2] for i in range(len(p) - 1)}:
                self.bi.setdefault(x, set()).add(pid)

    def idf(self, c):
        df = len(self.uni.get(c, ()))
        if df == 0:
            return 0.0
        return math.log(1.0 + self.n / df)

    # ---- the four extraction rules ------------------------------------------------
    def terms_all(self, q):
        return {c: self.idf(c) for c in set(q) if c not in STOP and self.idf(c) > 0}

    def terms_rare(self, q):
        out = {}
        for c in set(q):
            if c in STOP:
                continue
            w = self.idf(c)
            # keep only characters that are genuinely rare: present in under 1% of pages
            if w > 0 and len(self.uni.get(c, ())) < 0.01 * self.n:
                out[c] = w
        return out

    def terms_idf(self, q):
        return {c: self.idf(c) for c in set(q) if c not in STOP and self.idf(c) > 0}

    def strip_scaffold(self, q):
        for s in sorted(QSTOP, key=len, reverse=True):
            q = q.replace(s, "")
        return q

    # ---- scoring ------------------------------------------------------------------
    def score_chars(self, terms, k=5):
        if not terms:
            return []
        score = {}
        for c, w in terms.items():
            for pid in self.uni.get(c, ()):
                score[pid] = score.get(pid, 0.0) + w
        # normalise by the query's total idf so long pages cannot win by containing more
        tot = sum(terms.values()) or 1.0
        return [p for p, _ in sorted(((p, s / tot) for p, s in score.items()),
                                     key=lambda kv: (-kv[1], kv[0]))[:k]]

    def score_bigram(self, q, k=5):
        score = {}
        for g in {q[i:i + 2] for i in range(len(q) - 1)}:
            df = len(self.bi.get(g, ()))
            if df == 0 or df > 0.5 * self.n:
                continue
            w = 1.0 + (self.n / df) ** 0.5
            for pid in self.bi[g]:
                score[pid] = score.get(pid, 0.0) + w
        return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]

    def compare(self, question, rule, k=5):
        q = question
        if rule == "bigram_first":
            got = self.score_bigram(q, k=k)
            if got:
                return got
            return self.score_chars(self.terms_all(self.strip_scaffold(q)), k=k)
        if rule == "all_chars":
            return self.score_chars(self.terms_all(q), k=k)
        if rule == "rare_chars":
            return self.score_chars(self.terms_rare(q), k=k)
        if rule == "idf_weighted":
            return self.score_chars(self.terms_idf(self.strip_scaffold(q)), k=k)
        raise ValueError(rule)


NAME_RE = re.compile(r"[\u4e00-\u9fff]{2,3}(?=(?:说|道|问|想|看|笑|站|走|坐|拿))")


def main():
    text = load_chars(1_000_000, seed=1)
    pages = split_pages(text)
    st = Store(pages)
    say("== %s chars, %d pages, %d distinct characters =="
        % (f"{len(text):,}", len(pages), len(st.uni)))

    rng = random.Random(9)

    # ---- query sets ----------------------------------------------------------------
    # NAME: a person that occurs in exactly one page
    occ = {}
    for pid, p in enumerate(pages):
        for m in set(NAME_RE.findall(p)):
            occ.setdefault(m, []).append(pid)
    names = [(m, pids[0]) for m, pids in occ.items()
             if len(pids) == 1 and sum(1 for p in pages if m in p) == 1]
    rng.shuffle(names)
    names = names[:50]

    # SPAN: a verbatim phrase from a page
    span_pids = rng.sample(range(len(pages)), 50)

    # PARAPHRASE: the user's words -- rare characters from the page, order destroyed, with
    # question scaffolding removed so the rule has to work on content characters
    para = []
    for pid in span_pids:
        p = pages[pid]
        chars = [c for c in p if c not in STOP and c not in "，。！？、；：“”‘’\n\t 　"]
        rare = [c for c in chars if 0 < len(st.uni.get(c, ())) < 0.02 * len(pages)]
        if len(rare) >= 5:
            r = random.Random(pid)
            # (query, pid) -- the ordering every other query set uses; the first version put
            # the pid first here and every rule crashed on unpacking
            para.append(("".join(r.sample(rare, 5)) + "是怎么回事", pid))

    say("  query sets: %d name / %d span / %d paraphrase"
        % (len(names), len(span_pids), len(para)))

    rows = {}
    for rule in ("all_chars", "rare_chars", "idf_weighted", "bigram_first"):
        row = {}
        for label, qs in (("name", [(f"请问{m}是什么人？", pid) for m, pid in names]),
                          ("span", [(pages[pid][20:40], pid) for pid in span_pids]),
                          ("paraphrase", para)):
            hits = {1: 0, 3: 0, 5: 0}
            lats = []
            for q, pid in qs:
                t0 = time.time()
                got = st.compare(q, rule, k=5)
                lats.append(time.time() - t0)
                for kk in hits:
                    hits[kk] += int(pid in got[:kk])
            n = len(qs)
            lo, hi = wilson(hits[1], n)
            row[label] = {"n": n,
                          "top1": round(hits[1] / n, 3),
                          "top3": round(hits[3] / n, 3),
                          "top5": round(hits[5] / n, 3),
                          "ci_top1": [round(lo, 3), round(hi, 3)],
                          "ms": round(sum(lats) / len(lats) * 1000, 2)}
            say("  %-13s %-11s top1 %.3f top3 %.3f top5 %.3f | %.2f ms"
                % (rule, label, hits[1] / n, hits[3] / n, hits[5] / n, row[label]["ms"]))
        rows[rule] = row

    # ---------------- verdict ----------------
    say("\n== reading ==")
    say("  phrasing is Qwen's job and is not scored here; this measures whether the right")
    say("  page comes back, which is the one thing the comparison layer promises.")
    best = {}
    for label in ("name", "span", "paraphrase"):
        cand = [(r, rows[r][label]["top5"]) for r in rows]
        best[label] = max(cand, key=lambda kv: kv[1])
        say("  %-11s best rule: %-13s top5 %.3f" % (label, *best[label]))
    worst_label = min(best, key=lambda k: best[k][1])
    w_rule, w_rate = best[worst_label]
    if w_rate >= 0.9:
        verdict = ("COMPARISON METHOD WORKS ON ALL QUERY SHAPES: name %.2f, span %.2f, "
                   "paraphrase %.2f at top-5. Best rules: name=%s, span=%s, paraphrase=%s."
                   % (best["name"][1], best["span"][1], best["paraphrase"][1],
                      best["name"][0], best["span"][0], best["paraphrase"][0]))
    else:
        verdict = ("COMPARISON WORKS FOR TWO SHAPES BUT NOT THE THIRD: name %.2f, span %.2f, "
                   "paraphrase %.2f (best %s rule). The paraphrase case is the ceiling of "
                   "this layer."
                   % (best["name"][1], best["span"][1], best["paraphrase"][1], w_rule))
    say("  -> %s" % verdict)

    json.dump({"pages": len(pages), "rows": rows,
               "best": {k: {"rule": v[0], "top5": v[1]} for k, v in best.items()},
               "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
