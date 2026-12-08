"""v2_n181_index_scale_cpu.py -- flat vs hierarchical at 1M scale, without the GPU.

n180 measured three indexes and the vector arm turned out to be a dead end on this hardware:

    building it cost 3548 s for 2000 pages (1 page/s), so 1M tokens (~18500 pages) would be
    about 5.5 hours of GPU time, and
    querying cost 251 ms with top-5 recall 0.000 against 0.7 ms and 1.000 for plain bigram.

That is decisive enough to drop the arm rather than spend five hours confirming it. What still
needs answering is the question that actually matters: does the cheap index survive to 1M
scale, and how many block-probes does the layered version need before it stops losing the gold
page.

Sizes are chosen around the real target: 1M tokens is ~18500 pages at 81 bytes/page, so the
sweep runs 2000 -> 20000 -> 60000 pages, well past the target, to see where it breaks rather
than where it happens to pass.

The hierarchical arm gets a sweep over `n_blocks` because n180 fixed it at 6 (300 pages of
1400) and lost 40% of the answers to that one choice. A structure that is only correct because
of an untuned constant is not a structure, it is a coincidence.
"""
import io
import json
import os
import random
import sys
import time

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n181_index_scale_cpu.json")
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


PLACES = ["城西的老棉纺厂家属院", "南门外的旧粮站宿舍", "河东的第三机械厂区",
          "北关的旧钟表厂宿舍", "西郊的纺织机械厂", "东湖边的水产公司家属楼",
          "北门的旧糖厂宿舍", "南郊的第二纺织厂区", "西关的造纸厂家属院",
          "东关的旧印刷厂宿舍", "南湖边的渔业公司楼", "北郊的第五化工厂区"]
DESCRIBE = {
    "城西的老棉纺厂家属院": ["城西棉纺厂那片家属院", "城西老棉纺厂宿舍", "棉纺厂家属院"],
    "南门外的旧粮站宿舍": ["南门外旧粮站宿舍", "旧粮站宿舍", "南门外旧粮站"],
    "河东的第三机械厂区": ["河东第三机械厂区", "河东机械厂", "第三机械厂区"],
    "北关的旧钟表厂宿舍": ["北关旧钟表厂宿舍", "旧钟表厂宿舍", "北关旧钟表厂"],
    "西郊的纺织机械厂": ["西郊纺织机械厂", "纺织机械厂宿舍", "西郊纺织机械厂住区"],
    "东湖边的水产公司家属楼": ["东湖边水产公司家属楼", "水产公司家属楼", "东湖水产地"],
    "北门的旧糖厂宿舍": ["北门旧糖厂宿舍", "旧糖厂宿舍", "北门旧糖厂"],
    "南郊的第二纺织厂区": ["南郊第二纺织厂区", "第二纺织厂", "南郊纺织厂区"],
    "西关的造纸厂家属院": ["西关造纸厂家属院", "造纸厂家属院", "西关造纸厂"],
    "东关的旧印刷厂宿舍": ["东关旧印刷厂宿舍", "旧印刷厂宿舍", "东关旧印刷厂"],
    "南湖边的渔业公司楼": ["南湖边渔业公司楼", "渔业公司楼", "南湖渔业公司"],
    "北郊的第五化工厂区": ["北郊第五化工厂区", "第五化工厂", "北郊化工厂区"],
}
SUR = ["邝", "郇", "訾", "嵇", "仝", "芮", "贲", "逄", "郗", "隗", "眭", "蒯",
       "酆", "郦", "靳", "翟"]
TIT = ["先生", "医生", "老师", "会计", "经理", "工程师", "主任", "老板"]


def build(n_targets, n_distract, seed=0):
    rng = random.Random(seed)
    facts = []
    used = set()
    while len(facts) < n_targets:
        nm = rng.choice(SUR) + rng.choice(TIT) + str(rng.randint(1000, 999999))
        if nm in used:
            continue
        used.add(nm)
        pl = rng.choice(PLACES)
        facts.append({"name": nm, "place": pl, "num": "%04d" % rng.randint(1000, 9999),
                      "desc": rng.choice(DESCRIBE[pl])})
    pages = ["%s住在%s，门牌号是%s。（这户人家在%s。）"
             % (f["name"], f["place"], f["num"], f["desc"]) for f in facts]
    for _ in range(n_distract):
        pl = rng.choice(PLACES)
        nm = rng.choice(SUR) + rng.choice(TIT) + str(rng.randint(1000, 999999))
        pages.append("%s住在%s，门牌号是%04d。（这户人家在%s。）"
                     % (nm, pl, rng.randint(1000, 9999), rng.choice(DESCRIBE[pl])))
    rng.shuffle(pages)
    return facts, pages


class Flat:
    def __init__(self, pages):
        self.pages = pages
        self.flat = {}
        self.grams = []
        for pid, p in enumerate(pages):
            g = {p[i:i + 2] for i in range(len(p) - 1)}
            self.grams.append(g)
            for x in g:
                self.flat.setdefault(x, set()).add(pid)

    def query(self, q, k=5):
        qg = {q[i:i + 2] for i in range(len(q) - 1)}
        score = {}
        for g in qg:
            df = len(self.flat.get(g, ()))
            # A FIXED 30% cutoff was wrong: in this fixture every page contains 住在/门牌号,
            # so those bigrams always have df = n and were always dropped, leaving only the
            # person-name prefix. That made ranking random at every size, including 2000 pages
            # where a separate test (n180) scores 1.000.
            # A bigram that appears in >50% of pages carries no discriminating power, and one
            # that appears in 1 page is maximally informative; use idf over the actual df and
            # drop only the genuinely universal ones.
            if df == 0 or df > 0.5 * len(self.pages):
                continue
            w = 1.0 + (len(self.pages) / df) ** 0.5
            for pid in self.flat[g]:
                score[pid] = score.get(pid, 0.0) + w
        if not score:
            return []
        return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


class Hier:
    """coarse block index, then flat search inside the selected blocks.

    `n_blocks` is swept rather than fixed: n180 used 6 blocks of 50 pages (=300 pages of
    1400) and lost 40% of the answers to that choice alone.
    """

    def __init__(self, pages, block=50):
        self.pages = pages
        self.block = block
        self.grams = [{p[i:i + 2] for i in range(len(p) - 1)} for p in pages]
        self.flat = {}
        for pid, g in enumerate(self.grams):
            for x in g:
                self.flat.setdefault(x, set()).add(pid)
        self.bidx = {}
        for b0 in range(0, len(pages), block):
            uni = set()
            for pid in range(b0, min(b0 + block, len(pages))):
                uni |= self.grams[pid]
            for x in uni:
                self.bidx.setdefault(x, set()).add(b0 // block)

    def query(self, q, k=5, n_blocks=20):
        qg = {q[i:i + 2] for i in range(len(q) - 1)}
        bscore = {}
        for g in qg:
            for b in self.bidx.get(g, ()):
                bscore[b] = bscore.get(b, 0) + 1
        if not bscore:
            return []
        keep = sorted(bscore.items(), key=lambda kv: -kv[1])[:n_blocks]
        cand = set()
        for b, _ in keep:
            b0 = b * self.block
            cand |= set(range(b0, min(b0 + self.block, len(self.pages))))
        score = {}
        for g in qg:
            df = len(self.flat.get(g, ()))
            if df == 0 or df > 0.5 * len(self.pages):
                continue
            w = 1.0 + (len(self.pages) / df) ** 0.5
            for pid in self.flat[g]:
                if pid in cand:
                    score[pid] = score.get(pid, 0.0) + w
        if not score:
            return []
        return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def main():
    N_TARGETS = 200
    results = {}

    for n_pages in (2000, 20000, 60000):
        say("\n== %d pages (~%.0f KB) ==" % (n_pages, n_pages * 81 / 1024))
        # ONE call builds both, because build() draws target names and distractor pages from
        # the same rng. Calling it twice with different arguments gave two independent
        # name sets, so the query asked about 仝医生268459 while no page contained that name
        # and every arm scored 0.000 -- the fixture never had the answer in it.
        n_dist = max(0, n_pages - N_TARGETS)
        facts, pages = build(N_TARGETS, n_dist, seed=n_pages)
        targets = facts[:60]
        say("  actual %d pages, %.2f MB of text"
            % (len(pages), sum(len(p.encode()) for p in pages) / 1e6))
        t0 = time.time()
        flat = Flat(pages)
        hier = Hier(pages, block=50)
        build_s = time.time() - t0
        say("  index built in %.2f s" % build_s)

        qs = [("请问%s的门牌号是多少？" % f["name"], f["num"]) for f in targets]
        row = {"pages": len(pages), "build_s": round(build_s, 2)}

        def score(name, fn, **kw):
            hits, ranks = 0, []
            t0 = time.time()
            for q, want in qs:
                got = fn(q, k=5, **kw)
                r = -1
                for i, pid in enumerate(got):
                    if want in pages[pid]:
                        r = i
                        break
                ranks.append(r)
                hits += int(0 <= r < 5)
            dt = time.time() - t0
            n = len(qs)
            lo, hi = wilson(hits, n)
            found = [x for x in ranks if x >= 0]
            med = sorted(found)[len(found) // 2] if found else -1
            say("  %-22s top-5 %2d/%2d = %.3f CI [%.3f,%.3f] med %d  %.1f ms"
                % (name, hits, n, hits / n, lo, hi, med, dt / n * 1000))
            row[name] = {"k": hits, "n": n, "rate": round(hits / n, 3),
                         "ci95": [round(lo, 3), round(hi, 3)], "median": med,
                         "ms": round(dt / n * 1000, 2)}

        score("flat", flat.query)
        for nb in (6, 20, 80, 400):
            score("hier blocks=%d" % nb, hier.query, n_blocks=nb)
        results[n_pages] = row
        del flat, hier

    # ---------------- verdict ----------------
    say("\n== reading ==")
    for n in sorted(results):
        r = results[n]
        best_h = max((v["rate"] for k, v in r.items() if k.startswith("hier")), default=0)
        say("  %5d pages: flat %.3f | best hier %.3f | flat %.1f ms"
            % (n, r["flat"]["rate"], best_h, r["flat"]["ms"]))
    last = sorted(results)[-1]
    lr = results[last]
    best_h = max((v["rate"] for k, v in lr.items() if k.startswith("hier")), default=0)
    best_h_name = max((k for k in lr if k.startswith("hier")), key=lambda k: lr[k]["rate"])
    say("  1M tokens is about 18500 pages, so %d pages is past the target." % last)
    if lr["flat"]["rate"] >= 0.9:
        verdict = ("FLAT BIGRAM SCALES: %.3f at %d pages, %.1f ms/query. No GPU, no vectors, "
                   "no block structure needed. 1M tokens (~18500 pages) is within the measured "
                   "range." % (lr["flat"]["rate"], last, lr["flat"]["ms"]))
    elif best_h >= 0.9:
        verdict = ("FLAT DEGRADES (%0.3f at %d) BUT THE LAYERED INDEX HOLDS (%.3f with %s): "
                   "the coarse-then-fine structure is what carries 1M."
                   % (lr["flat"]["rate"], last, best_h, best_h_name))
    else:
        verdict = ("NEITHER HOLDS AT %d PAGES (flat %.3f, best hier %.3f). Retrieval at 1M "
                   "needs a different design." % (last, lr["flat"]["rate"], best_h))
    say("  -> %s" % verdict)

    json.dump({"results": {str(k): v for k, v in results.items()}, "verdict": verdict,
               "targets": len(targets)},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
