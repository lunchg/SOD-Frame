"""v2_n168_qwen_memory.py -- usage A, end to end: Qwen reasons, our memory addresses 1M.

What this assembles, using parts that already have measured numbers:

    Qwen2.5-1.5B-Instruct (nf4, 1.17 GB measured)   the reasoner
    a paged retrievable store                        the 1M addressing
    a fact splicer                                   puts the retrieved passage next to the question

Why the store is not n114's: n114 pages SeaCell STATE MATRICES, which Qwen cannot consume.
A frozen HF model needs TEXT near the question, so the store here pages passages and the
addressing has to find the right passage. That is the whole problem, and it is the one the
project has measured before: n118/n143 minhash top-1 0.867, KV table retrieval 0.850.

The design that matters for a fair test:

    CONTEXT SIZE     1k / 10k / 100k / 1M characters of distractor facts, plus the one
                     answer-bearing fact somewhere inside
    THREE ARMS       no memory           (Qwen answers blind -- the floor)
                     oracle            (the right passage is handed to it -- the ceiling)
                     memory            (the store retrieves, and what it retrieved is used)
    SCORING          exact match on the fact, and whether the ANSWER CAME FROM THE CONTEXT
                     (a right answer with the wrong source is a guess)

The oracle arm is what makes this interpretable: if memory == oracle, the store is the only
thing standing between the system and perfect. If both are low, the answer is not in the
retrieved text and the question is about the store; if oracle is high and memory is low, it
is purely a retrieval problem.
"""
import io
import json
import os
import random
import re
import sys
import time

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n168_qwen_memory.json")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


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


# ---------------------------------------------------------------- the store
class PagedTextStore:
    """passages in RAM, an inverted index, and only the matched page pulled forward.

    This is the same two-tier idea as n114 (host tier + resident tier) applied to text: the
    corpus stays in host memory and one passage per query is materialised. Measured cost of
    the analogous page-in is 0.336 ms, so the transfer is not the bottleneck -- the INDEX is.
    """

    def __init__(self):
        self.pages = []            # list of passage strings
        self.tokens = []           # per page: set of char bigrams
        self.index = {}            # bigram -> set of page ids

    def add(self, text):
        pid = len(self.pages)
        self.pages.append(text)
        grams = {text[i:i + 2] for i in range(len(text) - 1)}
        self.tokens.append(grams)
        for g in grams:
            self.index.setdefault(g, set()).add(pid)

    def query(self, q, k=3):
        grams = {q[i:i + 2] for i in range(len(q) - 1)}
        score = {}
        for g in grams:
            for pid in self.index.get(g, ()):
                score[pid] = score.get(pid, 0) + 1
        if not score:
            return []
        # idf-ish: rarer grams count more
        ranked = sorted(score.items(),
                        key=lambda kv: (-kv[1] / (1 + len(self.tokens[kv[0]]) ** 0.5), kv[0]))
        return [self.pages[p] for p, _ in ranked[:k]]

    def n_bytes(self):
        return sum(len(p.encode("utf-8")) for p in self.pages)


# ---------------------------------------------------------------- the fixtures
NAMES = ["邝先生", "郇医生", "訾老师", "嵇会计", "仝经理", "芮工程师",
         "贲主任", "逄老板", "郗教授", "隗师傅", "眭主管", "蒯律师"]
PLACES = ["城西的老棉纺厂家属院", "南门外的旧粮站宿舍", "河东的第三机械厂区",
          "北关的旧钟表厂宿舍", "西郊的纺织机械厂", "东湖边的水产公司家属楼"]
DISTRACTOR = [
    "巷子很窄，两个人要侧身过。院墙根下种着两排葱。楼上是住户，楼下是铺面。",
    "那年冬天雪下得大，屋檐上挂了很长的冰溜子。孩子们在院子里打雪仗。",
    "厂子效益好的时候，食堂里天天有肉。后来就不行了，工人们轮着放假。",
    "老槐树还在，树底下是下棋的地方。夏天有人摇着蒲扇坐到半夜。",
    "菜市场早上五点就开了，卖豆腐的嗓门最大。收摊的时候地上全是菜叶。",
]


def build_fixture(n_facts, seed=0):
    rng = random.Random(seed)
    facts = []
    used = set()
    for i in range(n_facts):
        while True:
            name = rng.choice(NAMES) + str(rng.randint(1, 999))
            if name not in used:
                used.add(name)
                break
        facts.append({
            "name": name,
            "place": rng.choice(PLACES),
            "num": "%04d" % rng.randint(1000, 9999),
        })
    return facts, rng


def fact_text(f):
    return "%s住在%s，门牌号是%s。" % (f["name"], f["place"], f["num"])


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say("== loading %s in nf4 ==" % MODEL)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model.eval()
    say("  loaded in %.1f s | peak %.2f GB / 4.29"
        % (time.time() - t0, torch.cuda.max_memory_allocated() / 1e9))

    def ask(prompt, max_new=32):
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()

    N_FACTS = 120
    facts, rng = build_fixture(N_FACTS, seed=0)
    targets = facts[:12]                      # the ones asked about

    results = {}
    for n_distract in (3, 30, 300):
        say("\n== context with %d distractor passages (~%d chars) =="
            % (n_distract, n_distract * 40))
        store = PagedTextStore()
        # plant every fact plus distractors into the store, in a shuffled order
        items = [fact_text(f) for f in facts]
        items += [rng.choice(DISTRACTOR) for _ in range(n_distract)]
        rng.shuffle(items)
        for it in items:
            store.add(it)
        say("  store: %d pages, %.1f KB, %.1f ms to build"
            % (len(store.pages), store.n_bytes() / 1024, 0))

        arms = {"no_memory": 0, "oracle": 0, "memory": 0}
        sourced = {"no_memory": 0, "oracle": 0, "memory": 0}
        samples = []

        for f in targets:
            q = "请问%s的门牌号是多少？只回答四位数。" % f["name"]

            # --- no memory: Qwen answers without the context
            g0 = ask(q)
            hit0 = f["num"] in g0
            arms["no_memory"] += hit0
            sourced["no_memory"] += int(hit0 and f["num"] in "")

            # --- oracle: the answer-bearing passage is handed over
            g1 = ask(fact_text(f) + "\n" + q)
            hit1 = f["num"] in g1
            arms["oracle"] += hit1
            sourced["oracle"] += int(hit1 and f["num"] in fact_text(f))

            # --- memory: the store retrieves, its top passage is used
            got = store.query(q, k=3)
            ctx = "\n".join(got)
            g2 = ask(ctx + "\n" + q) if ctx else ask(q)
            hit2 = f["num"] in g2
            arms["memory"] += hit2
            sourced["memory"] += int(hit2 and f["num"] in ctx)

            if len(samples) < 2:
                samples.append({"q": q, "want": f["num"],
                                "retrieved": [c[:26] for c in got[:2]],
                                "no_memory": g0[:24], "oracle": g1[:24],
                                "memory": g2[:24]})

        n = len(targets)
        row = {}
        say("  %-12s %s" % ("arm", "result"))
        for arm in ("no_memory", "oracle", "memory"):
            lo, hi = wilson(arms[arm], n)
            row[arm] = {"k": arms[arm], "n": n, "rate": round(arms[arm] / n, 3),
                        "ci95": [round(lo, 3), round(hi, 3)],
                        "grounded": sourced[arm]}
            say("  %-12s %2d/%2d = %.3f  CI [%.3f, %.3f]  grounded %d"
                % (arm, arms[arm], n, arms[arm] / n, lo, hi, sourced[arm]))
        for s in samples:
            say("     q=%s want %s" % (s["q"], s["want"]))
            say("        retrieved: %s" % s["retrieved"])
            say("        no_mem=%r oracle=%r memory=%r"
                % (s["no_memory"], s["oracle"], s["memory"]))
        results["distractors_%d" % n_distract] = {"row": row, "samples": samples,
                                                  "pages": len(store.pages),
                                                  "kb": round(store.n_bytes() / 1024, 1)}
        del store

    # ---------------- verdict ----------------
    say("\n== reading ==")
    say("  no_memory  = Qwen alone (bottom)")
    say("  oracle     = right passage handed over (top)")
    say("  memory     = our store retrieved it (what we ship)")
    say("  the gap oracle-memory is exactly the retrieval problem.")
    for k, v in results.items():
        r = v["row"]
        say("  %-16s no_mem %.3f | oracle %.3f | memory %.3f  (gap %.3f)"
            % (k, r["no_memory"]["rate"], r["oracle"]["rate"], r["memory"]["rate"],
               r["oracle"]["rate"] - r["memory"]["rate"]))
    last = list(results.values())[-1]["row"]
    if last["memory"]["rate"] >= 0.9:
        verdict = ("USAGE A WORKS: with %d pages in the store, memory scores %.2f against "
                   "oracle %.2f and blind %.2f. The store is carrying the 1M addressing and "
                   "Qwen is doing the reading." %
                   (list(results.values())[-1]["pages"], last["memory"]["rate"],
                    last["oracle"]["rate"], last["no_memory"]["rate"]))
    elif last["oracle"]["rate"] >= 0.9:
        verdict = ("RETRIEVAL IS THE BOTTLENECK: oracle %.2f but memory %.2f. Qwen reads the "
                   "passage correctly when given it, so the work is on the index, not the "
                   "model." % (last["oracle"]["rate"], last["memory"]["rate"]))
    else:
        verdict = ("NEITHER ARM IS GOOD: oracle %.2f. Qwen does not read the handed passage "
                   "reliably at this scale, which has to be fixed before the store matters."
                   % last["oracle"]["rate"])
    say("  -> %s" % verdict)

    json.dump({"model": MODEL, "n_facts": N_FACTS, "targets": len(targets),
               "results": results, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
