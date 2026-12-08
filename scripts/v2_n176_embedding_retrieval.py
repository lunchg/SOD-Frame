"""v2_n176_qwen_embedding_retrieval.py -- semantic retrieval without downloading a model.

The plan was multilingual-e5-small (471 MB) for the dense half of a hybrid retriever. Two
facts changed the plan:

    the machine has no network access (huggingface.co:443 unreachable), so nothing new can be
    downloaded
    Qwen2.5-1.5B is already resident at 1.17 GB and already doing the reading

So the dense retriever is Qwen's own hidden states. That is not a compromise for this
purpose -- it is arguably better than a separate embedding model, because the vectors live in
the SAME space the reader will attend from. A passage that Qwen considers similar to the
question is similar in the terms Qwen will actually use.

What this measures, and why each arm exists:

    LEXICAL ONLY      character bigram + IDF (the current system, n170)
    DENSE ONLY        mean-pooled last hidden state, cosine
    HYBRID            reciprocal rank fusion of the two

The question the numbers answer is specific: **does semantic retrieval find the right passage
when the question does NOT contain a verbatim entity string?** That is the case n170 could not
handle at all, because its exact-entity gate has nothing to match on.

A hard fixture is built for it:

    the question says "the person who lives in the old cotton mill housing estate" instead of
    naming them, so there is no name to index on
    the passage does contain the name, so a semantic match can bridge the gap
    the lexical arm should fail, the dense arm should have a chance, and the hybrid should
    not be worse than either

Floors: lexical is expected near 0 here (that is the point), dense is expected above chance,
and chance is 1/n_pages for a random pick. Reporting all three is what makes the comparison
readable.
"""
import io
import json
import math
import os
import random
import re
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n176_embedding_retrieval.json")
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
SURNAMES = ["邝", "郇", "訾", "嵇", "仝", "芮", "贲", "逄", "郗", "隗", "眭", "蒯"]
TITLES = ["先生", "医生", "老师", "会计", "经理", "工程师", "主任", "老板"]
# paraphrases that describe a place WITHOUT naming the person -- no name string to index on
DESCRIBE = {
    "城西的老棉纺厂家属院": ["住在城西棉纺厂那片家属院的人",
                            "城西老棉纺厂宿舍里的那位",
                            "棉纺厂家属院的那户人家"],
    "南门外的旧粮站宿舍": ["南门外旧粮站宿舍住着的那个人",
                          "粮站宿舍那位",
                          "南门外旧粮站里住的人"],
    "河东的第三机械厂区": ["河东第三机械厂区的那位",
                          "河东机械厂那边住的人",
                          "第三机械厂区里住着的人"],
    "北关的旧钟表厂宿舍": ["北关旧钟表厂宿舍的那个人",
                          "钟表厂宿舍那位",
                          "北关旧钟表厂里住的人"],
    "西郊的纺织机械厂": ["西郊纺织机械厂那边的人",
                        "纺织机械厂宿舍那位",
                        "西郊纺织机械厂住着的人"],
    "东湖边的水产公司家属楼": ["东湖边水产公司家属楼的那位",
                              "水产公司家属楼住的人",
                              "东湖水产地那边的人"],
}


def build_fixture(n, seed=0):
    rng = random.Random(seed)
    facts = []
    used = set()
    while len(facts) < n:
        name = rng.choice(SURNAMES) + rng.choice(TITLES) + str(rng.randint(10, 999))
        if name in used:
            continue
        used.add(name)
        place = rng.choice(PLACES)
        facts.append({"name": name, "place": place,
                      "num": "%04d" % rng.randint(1000, 9999),
                      "desc": rng.choice(DESCRIBE[place])})
    return facts


class HybridStore:
    """lexical bigram + Qwen hidden-state dense, fused by reciprocal rank."""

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
        self.pages.extend(texts)
        for t in texts:
            g = {t[i:i + 2] for i in range(len(t) - 1)}
            self.grams.append(g)
            for x in g:
                self.idx.setdefault(x, set()).add(len(self.pages) - 1)
        self.vecs = None
        return self

    def finalize(self):
        self.vecs = self._dense(self.pages)
        return self

    def lexical_rank(self, q):
        qg = {q[i:i + 2] for i in range(len(q) - 1)}
        score = {}
        for g in qg:
            df = len(self.idx.get(g, ()))
            if df == 0 or df > 0.3 * len(self.pages):
                continue
            for pid in self.idx[g]:
                score[pid] = score.get(pid, 0.0) + 1.0 / df
        return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))]

    def dense_rank(self, q):
        if self.vecs is None:
            self.finalize()
        v = self._dense([q])[0]
        sims = (self.vecs @ v).flatten()
        return [int(i) for i in sims.argsort(descending=True).tolist()]

    def rrf(self, q, k=60):
        rl = self.lexical_rank(q)
        rd = self.dense_rank(q)
        score = {}
        for rank, pid in enumerate(rl):
            score[pid] = score.get(pid, 0.0) + 1.0 / (k + rank + 1)
        for rank, pid in enumerate(rd):
            score[pid] = score.get(pid, 0.0) + 1.0 / (k + rank + 1)
        return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say("== loading Qwen (also used as the dense encoder) ==")
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0},
        attn_implementation="eager")
    model.eval()
    say("  peak %.2f GB / 4.29" % (torch.cuda.max_memory_allocated() / 1e9))

    rng = random.Random(1)
    facts = build_fixture(40, seed=1)
    targets = facts[:20]

    store = HybridStore(tok, model, torch)
    pages = ["%s住在%s，门牌号是%s。" % (f["name"], f["place"], f["num"]) for f in facts]
    filler = ["巷子很窄，两个人要侧身过。院墙根下种着两排葱。",
              "那年冬天雪下得大，屋檐上挂了很长的冰溜子。",
              "厂子效益好的时候，食堂里天天有肉。",
              "老槐树还在，树底下是下棋的地方。"]
    for _ in range(200):
        pages.append(rng.choice(filler) + str(len(pages)))
    rng.shuffle(pages)
    store.add(pages).finalize()
    say("  store: %d pages" % len(store.pages))
    chance = 1.0 / len(store.pages)
    say("  chance (random pick): %.5f" % chance)

    def gold_rank(rank_list, f):
        for i, pid in enumerate(rank_list[:10]):
            if f["num"] in store.pages[pid]:
                return i
        return -1

    arms = {"lexical": 0, "dense": 0, "hybrid": 0}
    samples = []
    for f in targets:
        # the question describes the PLACE, never names the person
        q = "%s住在哪里？他的门牌号是多少？" % f["desc"]
        for arm in arms:
            if arm == "lexical":
                r = store.lexical_rank(q)
            elif arm == "dense":
                r = store.dense_rank(q)
            else:
                r = store.rrf(q)
            rk = gold_rank(r, f)
            arms[arm] += int(0 <= rk < 5)
            if arm == "hybrid" and len(samples) < 3:
                samples.append({"q": q, "num": f["num"], "rank": rk,
                                "top": store.pages[r[0]][:34] if r else "-"})
    n = len(targets)
    say("\n== top-5 retrieval, question describes the place and never names the person ==")
    for arm in ("lexical", "dense", "hybrid"):
        lo, hi = wilson(arms[arm], n)
        say("  %-10s %2d/%2d = %.3f  CI [%.3f, %.3f]"
            % (arm, arms[arm], n, arms[arm] / n, lo, hi))
    for s in samples:
        say("     q=%-28s want %s rank=%d" % (s["q"][:28], s["num"], s["rank"]))
        say("        top: %s" % s["top"])

    # ---------------- verdict ----------------
    say("\n== reading ==")
    say("  lexical should be near 0 here BY CONSTRUCTION: the question contains no")
    say("  verbatim person-name string, which is exactly the case n170 could not handle.")
    lx = arms["lexical"] / n
    dn = arms["dense"] / n
    hy = arms["hybrid"] / n
    if hy >= max(lx, dn) and hy > lx + 0.1:
        verdict = ("SEMANTIC RETRIEVAL HELPS: hybrid %.2f vs lexical %.2f and dense %.2f. "
                   "The question had no name string to match, and the dense half still found "
                   "the passage, which is the capability n170 lacked." % (hy, lx, dn))
    elif dn <= lx + 0.05:
        verdict = ("DENSE ADDS NOTHING here (dense %.2f vs lexical %.2f). Either the "
                   "paraphrases are still lexically close, or mean-pooled hidden states are "
                   "not a usable embedding for this model." % (dn, lx))
    else:
        verdict = ("MIXED: lexical %.2f, dense %.2f, hybrid %.2f -- the first two disagree "
                   "enough that fusion is not a clear win." % (lx, dn, hy))
    say("  -> %s" % verdict)

    json.dump({"n_pages": len(store.pages), "chance": chance,
               "arms": {k: {"k": v, "n": n, "rate": round(v / n, 3)} for k, v in arms.items()},
               "samples": samples, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
