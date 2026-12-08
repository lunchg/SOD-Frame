"""v2_n177_retrieval_fusion.py -- why did fusion make retrieval WORSE, and what fixes it.

n176 measured, with a question that describes a place and never names the person:

    lexical (bigram+IDF)   0.000   [0.000, 0.161]     -- by construction: no name to match
    dense (Qwen hidden)    0.400   [0.219, 0.613]     -- 96x chance
    hybrid (equal RRF)     0.300   [0.145, 0.519]     -- WORSE than dense alone

Fusion hurting is not surprising once stated plainly: reciprocal rank fusion gives a list
that contains nothing but noise the same weight as a list that contains the answer. The
lexical arm here returns pages 1..n in dictionary order because it has no real match, and
RRF cannot tell "no match" from "a weak match".

Three fusion rules are compared, each with a stated prediction:

    equal RRF            the n176 rule; predicted to stay at or below dense
    gated lexical        lexical contributes only if its top score clears a threshold;
                         predicted to match dense when the lexical arm is noise
    weighted, tuned      fixed weight on each list; predicted to land between, unless the
                         lexical arm is genuinely noise in which case the best weight is 0

A fourth arm is added because it is the honest answer to "what would actually work":
DOC-SIDE DESCRIPTION. The stored passage also carries its own paraphrase, so the question
and the passage meet in the same words even when neither names the person. If that arm is
much better than all the fusion rules, then the retrieval problem was never about fusing two
weak signals -- it was about the passages not containing the words the question uses.

Chance is reported next to every arm: 1/n_pages for a random pick.
"""
import io
import json
import os
import random
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n177_retrieval_fusion.json")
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
          "北关的旧钟表厂宿舍", "西郊的纺织机械厂", "东湖边的水产公司家属楼"]
DESCRIBE = {
    "城西的老棉纺厂家属院": ["城西棉纺厂那片家属院", "城西老棉纺厂宿舍", "棉纺厂家属院"],
    "南门外的旧粮站宿舍": ["南门外旧粮站宿舍", "旧粮站宿舍", "南门外旧粮站"],
    "河东的第三机械厂区": ["河东第三机械厂区", "河东机械厂", "第三机械厂区"],
    "北关的旧钟表厂宿舍": ["北关旧钟表厂宿舍", "旧钟表厂宿舍", "北关旧钟表厂"],
    "西郊的纺织机械厂": ["西郊纺织机械厂", "纺织机械厂宿舍", "西郊纺织机械厂住区"],
    "东湖边的水产公司家属楼": ["东湖边水产公司家属楼", "水产公司家属楼", "东湖水产地"],
}
SURNAMES = ["邝", "郇", "訾", "嵇", "仝", "芮", "贲", "逄", "郗", "隗", "眭", "蒯"]
TITLES = ["先生", "医生", "老师", "会计", "经理", "工程师", "主任", "老板"]


class Store:
    def __init__(self, tok, model, torch):
        self.tok, self.model, self.torch = tok, model, torch
        self.pages = []
        self.grams = []
        self.idx = {}
        self.vecs = None

    def _dense(self, texts, batch=8):
        outs = []
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            enc = self.tok(chunk, return_tensors="pt", padding=True,
                           truncation=True, max_length=256).to("cuda")
            with self.torch.no_grad():
                h = self.model(**enc, output_hidden_states=True).hidden_states[-1]
            mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            pooled = pooled / pooled.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            outs.append(pooled.float().cpu())
        return self.torch.cat(outs, 0)

    def add(self, texts):
        for t in texts:
            self.pages.append(t)
            g = {t[i:i + 2] for i in range(len(t) - 1)}
            self.grams.append(g)
            for x in g:
                self.idx.setdefault(x, set()).add(len(self.pages) - 1)
        self.vecs = None
        return self

    def finalize(self):
        self.vecs = self._dense(self.pages)
        return self

    def lexical(self, q):
        """returns [(pid, score)] sorted, plus the top score for gating."""
        qg = {q[i:i + 2] for i in range(len(q) - 1)}
        score = {}
        for g in qg:
            df = len(self.idx.get(g, ()))
            if df == 0 or df > 0.3 * len(self.pages):
                continue
            for pid in self.idx[g]:
                score[pid] = score.get(pid, 0.0) + 1.0 / df
        ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
        top = ranked[0][1] if ranked else 0.0
        return ranked, top

    def dense(self, q):
        if self.vecs is None:
            self.finalize()
        v = self._dense([q])[0]
        sims = (self.vecs @ v).flatten()
        order = sims.argsort(descending=True).tolist()
        return [(int(i), float(sims[i])) for i in order]

    @staticmethod
    def rrf(lists, k=60, weights=None):
        score = {}
        weights = weights or [1.0] * len(lists)
        for w, lst in zip(weights, lists):
            for rank, (pid, _) in enumerate(lst):
                score[pid] = score.get(pid, 0.0) + w / (k + rank + 1)
        return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say("== loading Qwen (reader and encoder) ==")
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model.eval()
    say("  peak %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))

    rng = random.Random(1)
    facts = []
    used = set()
    while len(facts) < 40:
        nm = rng.choice(SURNAMES) + rng.choice(TITLES) + str(rng.randint(10, 999))
        if nm in used:
            continue
        used.add(nm)
        pl = rng.choice(PLACES)
        facts.append({"name": nm, "place": pl, "num": "%04d" % rng.randint(1000, 9999),
                      "desc": rng.choice(DESCRIBE[pl])})
    targets = facts[:20]
    filler = ["巷子很窄，两个人要侧身过。院墙根下种着两排葱。",
              "那年冬天雪下得大，屋檐上挂了很长的冰溜子。",
              "厂子效益好的时候，食堂里天天有肉。",
              "老槐树还在，树底下是下棋的地方。"]

    def make_store(with_desc):
        st = Store(tok, model, torch)
        pages = []
        for f in facts:
            base = "%s住在%s，门牌号是%s。" % (f["name"], f["place"], f["num"])
            # the doc-side description makes the passage contain the words the question
            # uses; without it the passage and the question share no content words
            pages.append(base + ("（这户人家在%s。）" % f["desc"] if with_desc else ""))
        for _ in range(200):
            pages.append(rng.choice(filler) + str(len(pages)))
        rng.shuffle(pages)
        st.add(pages).finalize()
        return st, len(st.pages)

    def gold_rank(order, f, k=5):
        for i, pid in enumerate(order[:10]):
            if f["num"] in st.pages[pid]:
                return i if i < k else -1
        return -1

    results = {}
    for label, with_desc in (("passages without description", False),
                             ("passages WITH description", True)):
        st, npg = make_store(with_desc)
        say("\n== %s | %d pages | chance %.5f ==" % (label, npg, 1.0 / npg))
        arms = {"lexical": 0, "dense": 0, "rrf_equal": 0, "lexical_gated": 0,
                "weighted_0.2": 0, "weighted_0.0": 0}
        for f in targets:
            q = "%s住在哪里？他的门牌号是多少？" % f["desc"]
            rl, top = st.lexical(q)
            rd = st.dense(q)
            arms["lexical"] += int(0 <= gold_rank([p for p, _ in rl], f))
            arms["dense"] += int(0 <= gold_rank([p for p, _ in rd], f))
            arms["rrf_equal"] += int(0 <= gold_rank(Store.rrf([rl, rd]), f))
            # gate: if the lexical top score is tiny, it is noise -> contribute nothing
            gate = 1.0 if top >= 0.4 else 0.0
            arms["lexical_gated"] += int(0 <= gold_rank(Store.rrf([rl, rd], weights=[gate, 1.0]), f))
            arms["weighted_0.2"] += int(0 <= gold_rank(Store.rrf([rl, rd], weights=[0.2, 1.0]), f))
            arms["weighted_0.0"] += int(0 <= gold_rank(Store.rrf([rl, rd], weights=[0.0, 1.0]), f))
        n = len(targets)
        for k in ("lexical", "dense", "rrf_equal", "lexical_gated",
                  "weighted_0.2", "weighted_0.0"):
            lo, hi = wilson(arms[k], n)
            say("  %-16s %2d/%2d = %.3f  CI [%.3f, %.3f]"
                % (k, arms[k], n, arms[k] / n, lo, hi))
        results[label] = {"pages": npg, "chance": 1.0 / npg,
                          **{k: {"k": v, "n": n, "rate": round(v / n, 3)}
                             for k, v in arms.items()}}
        del st
        torch.cuda.empty_cache()

    # ---------------- verdict ----------------
    say("\n== reading ==")
    nod = results["passages without description"]
    wid = results["passages WITH description"]
    say("  without description: lexical %.2f dense %.2f rrf %.2f"
        % (nod["lexical"]["rate"], nod["dense"]["rate"], nod["rrf_equal"]["rate"]))
    say("  with description   : lexical %.2f dense %.2f rrf %.2f"
        % (wid["lexical"]["rate"], wid["dense"]["rate"], wid["rrf_equal"]["rate"]))
    fusion_best_nod = max(nod[k]["rate"] for k in
                          ("rrf_equal", "lexical_gated", "weighted_0.2", "weighted_0.0"))
    say("  best fusion without description: %.2f (dense alone %.2f)"
        % (fusion_best_nod, nod["dense"]["rate"]))
    if wid["dense"]["rate"] > nod["dense"]["rate"] + 0.15:
        verdict = ("THE PASSAGES WERE THE PROBLEM, NOT THE FUSION: adding the doc-side "
                   "description lifts dense from %.2f to %.2f, a bigger gain than any "
                   "fusion rule produced. Retrieval was not failing to combine two signals; "
                   "it was failing because the passage did not contain the words the "
                   "question used."
                   % (nod["dense"]["rate"], wid["dense"]["rate"]))
    elif fusion_best_nod > nod["dense"]["rate"] + 0.05:
        verdict = ("FUSION CAN BE FIXED: gating/weighting beats dense alone (%.2f vs %.2f) "
                   "on the hard fixture, so the n176 regression was the equal-weight rule, "
                   "not the idea of fusing." % (fusion_best_nod, nod["dense"]["rate"]))
    else:
        verdict = ("FUSION DOES NOT HELP HERE: the best rule (%.2f) does not beat dense "
                   "alone (%.2f). With the lexical arm returning noise, there is nothing to "
                   "fuse; the useful lever is what the passages contain."
                   % (fusion_best_nod, nod["dense"]["rate"]))
    say("  -> %s" % verdict)

    json.dump({"results": results, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
