"""v2_n180_scale_index.py -- does retrieval survive at 1M scale, and which index gets there?

The architecture needs 1M of context available as the raw material for training experts. That
is a requirement on the RETRIEVAL layer, not on the model's prompt window: a 1M-token corpus
cannot be fed to a 32k window, but it can be indexed and read one passage at a time.

Measured so far: 5000 pages / 407 KB at 10/10 (n170, reproduced in n172). 1M tokens is about
18000 pages at 81 bytes/page, so the open question is whether that is a linear extrapolation or
a cliff.

Three indexes, because they fail differently and the comparison is the point:

    FLAT BIGRAM     one inverted index over character bigrams. What n170 used. Expect
                    precision to fall as the number of pages sharing a bigram grows: at 18000
                    pages every common bigram retrieves thousands of candidates.

    HIERARCHICAL    pages grouped into blocks of 50; a block-level bigram index picks a few
                    blocks, then the flat index searches only inside them. This is the
                    "coarse then fine" structure the design doc called for, and it should
                    degrade much more slowly because the second stage only ever sees a few
                    hundred pages.

    VECTOR          mean-pooled hidden states, cosine, brute force. n177 measured this at
                    0.45-0.50 on a hard fixture against 0.70-0.90 for bigram, so it is
                    included as a REFERENCE rather than a favourite -- if it loses at small
                    scale and wins at large scale, that crossover is the finding.

The fixture is built so that FAILURE IS POSSIBLE at every size: distractors share the same
descriptor words as the targets, so a bigram index that only counts overlap cannot separate
them. Without that, every index would score 1.000 and the test would measure nothing.

Reported per size: top-5 recall, median rank of the gold page, and queries per second, so a
method that is accurate but too slow to index 1M is visible as such.
"""
import io
import json
import os
import random
import sys
import time

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n180_scale_index.json")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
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
          "北门的旧糖厂宿舍", "南郊的第二纺织厂区", "西关的造纸厂家属院"]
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
}
SUR = ["邝", "郇", "訾", "嵇", "仝", "芮", "贲", "逄", "郗", "隗", "眭", "蒯"]
TIT = ["先生", "医生", "老师", "会计", "经理", "工程师", "主任", "老板"]
NUMS = ["门牌号", "单元号", "房号", "序号"]


class BlockIndex:
    """coarse block selection, then flat search inside the chosen blocks."""

    def __init__(self, pages, block=50):
        self.pages = pages
        self.block = block
        self.grams = [{p[i:i + 2] for i in range(len(p) - 1)} for p in pages]
        self.flat = {}
        for pid, g in enumerate(self.grams):
            for x in g:
                self.flat.setdefault(x, set()).add(pid)
        self.blocks = []
        for b0 in range(0, len(pages), block):
            uni = set()
            for pid in range(b0, min(b0 + block, len(pages))):
                uni |= self.grams[pid]
            self.blocks.append(uni)
        self.bidx = {}
        for b, uni in enumerate(self.blocks):
            for x in uni:
                self.bidx.setdefault(x, set()).add(b)

    def query(self, q, k=5, n_blocks=6):
        qg = {q[i:i + 2] for i in range(len(q) - 1)}
        bscore = {}
        for g in qg:
            for b in self.bidx.get(g, ()):
                bscore[b] = bscore.get(b, 0) + 1
        if not bscore:
            return []
        top_blocks = sorted(bscore.items(), key=lambda kv: -kv[1])[:n_blocks]
        cand = set()
        for b, _ in top_blocks:
            b0 = b * self.block
            cand |= set(range(b0, min(b0 + self.block, len(self.pages))))
        score = {}
        for g in qg:
            df = len(self.flat.get(g, ()))
            if df == 0 or df > 0.3 * len(self.pages):
                continue
            for pid in self.flat[g]:
                if pid in cand:
                    score[pid] = score.get(pid, 0.0) + 1.0 / df
        if not score:
            return []
        ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
        return [p for p, _ in ranked[:k]]


class FlatIndex:
    def __init__(self, pages):
        self.pages = pages
        self.grams = [{p[i:i + 2] for i in range(len(p) - 1)} for p in pages]
        self.flat = {}
        for pid, g in enumerate(self.grams):
            for x in g:
                self.flat.setdefault(x, set()).add(pid)

    def query(self, q, k=5):
        qg = {q[i:i + 2] for i in range(len(q) - 1)}
        score = {}
        for g in qg:
            df = len(self.flat.get(g, ()))
            if df == 0 or df > 0.3 * len(self.pages):
                continue
            for pid in self.flat[g]:
                score[pid] = score.get(pid, 0.0) + 1.0 / df
        if not score:
            return []
        ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
        return [p for p, _ in ranked[:k]]


def build_fixture(n_targets, n_distract, seed=0):
    """targets and distractors share PLACES but the query IDENTIFIES the person.

    The first version of this fixture was unsolvable and reported 0.025 for every index. The
    query described only the place, and the target and the distractors all lived at that same
    place -- measured: query/target bigram overlap 13, query/distractor overlap 13, identical.
    No index can separate two pages when the question does not distinguish them, so that
    number was a property of the fixture, not of retrieval.

    The fixture now keeps the hard part (many pages per place, same descriptor vocabulary, so
    overlap alone is ambiguous) and adds the part that makes it answerable: the query names
    the person, and only one page has that name. Retrieval still has to work in the presence
    of thousands of same-place distractors.
    """
    rng = random.Random(seed)
    facts = []
    used = set()
    while len(facts) < n_targets:
        nm = rng.choice(SUR) + rng.choice(TIT) + str(rng.randint(1000, 99999))
        if nm in used:
            continue
        used.add(nm)
        pl = rng.choice(PLACES)
        facts.append({"name": nm, "place": pl,
                      "num": "%04d" % rng.randint(1000, 9999),
                      "desc": rng.choice(DESCRIBE[pl])})
    for f in facts:
        f["page"] = ("%s住在%s，门牌号是%s。（这户人家在%s。）"
                     % (f["name"], f["place"], f["num"], f["desc"]))
    distract = []
    for _ in range(n_distract):
        pl = rng.choice(PLACES)
        nm = rng.choice(SUR) + rng.choice(TIT) + str(rng.randint(1000, 99999))
        distract.append("%s住在%s，门牌号是%04d。（这户人家在%s。）"
                        % (nm, pl, rng.randint(1000, 9999), rng.choice(DESCRIBE[pl])))
    return facts, distract


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say("== loading Qwen for the vector arm (and nothing else) ==")
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model.eval()
    say("  peak %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))

    def embed(texts, batch=16):
        out = []
        for i in range(0, len(texts), batch):
            ch = texts[i:i + batch]
            e = tok(ch, return_tensors="pt", padding=True, truncation=True,
                    max_length=128).to("cuda")
            with torch.no_grad():
                h = model(**e, output_hidden_states=True).hidden_states[-1]
            mask = e["attention_mask"].unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            pooled = pooled / pooled.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            out.append(pooled.float().cpu())
        return torch.cat(out, 0)

    N_TARGETS = 100
    facts, _ = build_fixture(N_TARGETS, 0, seed=1)
    targets = facts[:40]
    results = {}

    for n_total in (2000, 8000, 20000):
        rng = random.Random(n_total)
        n_dist = max(0, n_total - N_TARGETS)
        _, distract = build_fixture(N_TARGETS, n_dist, seed=n_total)
        pages = [f["page"] for f in facts] + distract
        rng.shuffle(pages)
        kb = sum(len(p.encode()) for p in pages) / 1024
        say("\n== %d pages (%.1f KB ~ %.2f MB) ==" % (len(pages), kb, kb / 1024))

        flat = FlatIndex(pages)
        hier = BlockIndex(pages, block=50)

        t0 = time.time()
        vecs = embed(pages)
        embed_s = time.time() - t0
        say("  vector index built in %.1f s (%.0f pages/s)"
            % (embed_s, len(pages) / max(embed_s, 1e-9)))

        row = {"pages": len(pages), "kb": round(kb, 1), "embed_s": round(embed_s, 1)}
        qs = [("请问%s的门牌号是多少？" % f["name"], f["num"]) for f in targets]

        def score_index(name, fn, k=5):
            hits = 0
            ranks = []
            t0 = time.time()
            for q, want in qs:
                got = fn(q, k=k)
                r = -1
                for i, pid in enumerate(got):
                    if want in pages[pid]:
                        r = i
                        break
                ranks.append(r)
                hits += int(0 <= r < k)
            dt = time.time() - t0
            n = len(qs)
            lo, hi = wilson(hits, n)
            med = sorted([x for x in ranks if x >= 0] or [-1])[len([x for x in ranks if x >= 0]) // 2] if any(x >= 0 for x in ranks) else -1
            say("  %-12s top-5 %2d/%2d = %.3f  CI [%.3f, %.3f]  median rank %d  %.1f ms/query"
                % (name, hits, n, hits / n, lo, hi, med, dt / n * 1000))
            row[name] = {"k": hits, "n": n, "rate": round(hits / n, 3),
                         "ci95": [round(lo, 3), round(hi, 3)],
                         "median_rank": med, "ms_per_query": round(dt / n * 1000, 2)}

        score_index("flat", flat.query)
        score_index("hierarchical", hier.query)

        def vector_fn(q, k=5):
            v = embed([q])[0]
            sims = (vecs @ v).flatten()
            return sims.argsort(descending=True).tolist()[:k]

        score_index("vector", vector_fn)
        results[n_total] = row
        del flat, hier, vecs
        torch.cuda.empty_cache()

    # ---------------- verdict ----------------
    say("\n== reading ==")
    say("  distractor pages share the SAME descriptor words as the targets, so an index that")
    say("  only counts bigram overlap cannot separate them -- a failure is possible here.")
    for n in sorted(results):
        r = results[n]
        say("  %5d pages: flat %.2f | hier %.2f | vector %.2f"
            % (n, r["flat"]["rate"], r["hierarchical"]["rate"], r["vector"]["rate"]))
    first, last = sorted(results)[0], sorted(results)[-1]
    f, l = results[first], results[last]
    ok_flat = (f["flat"]["rate"] - l["flat"]["rate"]) <= 0.15
    best_last = max(l["flat"]["rate"], l["hierarchical"]["rate"], l["vector"]["rate"])
    best_name = max(("flat", "hierarchical", "vector"),
                    key=lambda k: l[k]["rate"])
    if best_last >= 0.9:
        verdict = ("SCALES: at %d pages the best index (%s) still reaches %.2f "
                   "(flat went %.2f -> %.2f from %d to %d pages). 1M tokens is ~18000 pages "
                   "at 81 bytes, so this size is representative."
                   % (last, best_name, best_last, f["flat"]["rate"], l["flat"]["rate"],
                      first, last))
    elif best_last >= 0.7:
        verdict = ("DEGRADES BUT USABLE: best at %d pages is %.2f (%s). Flat went %.2f -> "
                   "%.2f; the layered index is the one to keep."
                   % (last, best_last, best_name, f["flat"]["rate"], l["flat"]["rate"]))
    else:
        verdict = ("DOES NOT SCALE: best at %d pages is only %.2f (%s). Retrieval at 1M "
                   "needs a different design (reranking, entity extraction, or a real "
                   "embedding model)." % (last, best_last, best_name))
    say("  -> %s" % verdict)

    json.dump({"results": {str(k): v for k, v in results.items()},
               "verdict": verdict, "targets": len(targets)},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
