"""v2_n169_qwen_memory_hard.py -- usage A, with the difficulty n168 was missing.

n168 reported memory == oracle == 1.000 at every context size and called usage A working. That
result is real but it is not evidence, because the test could not fail:

    the query contained a UNIQUE name that appeared verbatim in the answer passage, so the
    bigram index had exactly one candidate and retrieval could not go wrong
    the distractor passages shared no words with the query, so adding 300 of them changed
    nothing
    the store held 420 pages (36 KB), which is four orders of magnitude below the claim

This version removes each of those certainties:

    1  NEAR-DUPLICATE NAMES   "贲主任777" and "贲主任7777" both exist, so exact-substring
                              matching will confuse them and the system must disambiguate
    2  SEMANTIC DISTRACTORS   filler passages contain "住在" and "门牌号", so the index
                              matches heavily and precision matters
    3  REAL SCALE             up to ~1M characters of passages
    4  MISSED RETRIEVAL       some questions have NO answer in the store; the correct
                              behaviour is to say so, and inventing a number is the failure

The last one is the most important and n168 already showed the symptom: with no context Qwen
answered "仝经理989的门牌号是：9890。" -- a fabricated number built out of digits in the
question. A memory system that retrieves the wrong page and does not say so is worse than no
memory at all.
"""
import io
import json
import os
import random
import sys
import time

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n169_qwen_memory_hard.json")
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


class PagedTextStore:
    def __init__(self):
        self.pages = []
        self.grams = []
        self.index = {}

    def add(self, text):
        pid = len(self.pages)
        self.pages.append(text)
        g = {text[i:i + 2] for i in range(len(text) - 1)}
        self.grams.append(g)
        for x in g:
            self.index.setdefault(x, set()).add(pid)

    def query(self, q, k=3):
        qg = {q[i:i + 2] for i in range(len(q) - 1)}
        score = {}
        for g in qg:
            df = len(self.index.get(g, ()))
            if df == 0 or df > 0.2 * len(self.pages):
                continue                      # ignore ubiquitous grams (semantic distractors)
            w = 1.0 / df
            for pid in self.index[g]:
                score[pid] = score.get(pid, 0.0) + w
        if not score:
            return []
        ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
        return [self.pages[p] for p, _ in ranked[:k]]

    def n_bytes(self):
        return sum(len(p.encode("utf-8")) for p in self.pages)


NAMES = ["邝先生", "郇医生", "訾老师", "嵇会计", "仝经理", "芮工程师"]
PLACES = ["城西的老棉纺厂家属院", "南门外的旧粮站宿舍", "河东的第三机械厂区"]

# distractors that LOOK like the answer -- they contain 住在 and 门牌号
SEM_DISTRACTOR = [
    "据说城西那片的门牌号都重新编过，住在那边的人换了两回门牌。",
    "他打听过好几次门牌号的事，住在河东的人说那边编号乱。",
    "档案上写着住在南门外，可门牌号一栏是空的，没人填。",
]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say("== loading %s in nf4 ==" % MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model.eval()
    say("  peak %.2f GB / 4.29" % (torch.cuda.max_memory_allocated() / 1e9))

    def ask(prompt, max_new=24):
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()

    rng = random.Random(0)

    # ---- difficulty 1: near-duplicate names -------------------------------------------
    say("\n== 1. near-duplicate names (exact matching must disambiguate) ==")
    store = PagedTextStore()
    pairs = []
    for i, base in enumerate(NAMES):
        long_name, short_name = base + "7777", base + "777"
        n_long = "%04d" % (2000 + i * 111)
        n_short = "%04d" % (7000 + i * 111)
        store.add("%s住在%s，门牌号是%s。" % (long_name, PLACES[i % 3], n_long))
        store.add("%s住在%s，门牌号是%s。" % (short_name, PLACES[(i + 1) % 3], n_short))
        pairs.append({"short": short_name, "want_short": n_short,
                      "long": long_name, "want_long": n_long})
    # pad so the index has to work
    for _ in range(60):
        store.add(rng.choice(SEM_DISTRACTOR))
    say("  store %d pages, %.1f KB" % (len(store.pages), store.n_bytes() / 1024))
    ok_short = ok_long = 0
    samples = []
    for p in pairs:
        for key, want in (("short", p["want_short"]), ("long", p["want_long"])):
            q = "请问%s的门牌号是多少？只回答四位数。" % p[key]
            got = store.query(q, k=2)
            ctx = "\n".join(got)
            ans = ask(ctx + "\n" + q) if ctx else ask(q)
            hit = want in ans
            if key == "short":
                ok_short += hit
            else:
                ok_long += hit
            if len(samples) < 3:
                samples.append({"q": q, "want": want, "top": got[:1], "ans": ans[:30]})
    n = len(pairs)
    lo, hi = wilson(ok_short, n)
    say("  short name   %2d/%2d = %.3f  CI [%.3f, %.3f]" % (ok_short, n, ok_short / n, lo, hi))
    lo2, hi2 = wilson(ok_long, n)
    say("  long name    %2d/%2d = %.3f  CI [%.3f, %.3f]" % (ok_long, n, ok_long / n, lo2, hi2))
    for s in samples:
        say("     %s want %s -> %r" % (s["q"][:26], s["want"], s["ans"]))
    r1 = {"short": {"k": ok_short, "n": n, "rate": round(ok_short / n, 3)},
          "long": {"k": ok_long, "n": n, "rate": round(ok_long / n, 3)},
          "samples": samples}

    # ---- difficulty 2 & 3: real scale --------------------------------------------------
    say("\n== 2. scale: how does retrieval hold as the store grows ==")
    scale_rows = {}
    for n_pages in (500, 5000, 15000):
        st = PagedTextStore()
        facts = []
        for i in range(200):
            name = rng.choice(NAMES) + str(rng.randint(1000, 9999))
            num = "%04d" % rng.randint(1000, 9999)
            facts.append({"name": name, "num": num})
            st.add("%s住在%s，门牌号是%s。" % (name, rng.choice(PLACES), num))
        while len(st.pages) < n_pages:
            st.add(rng.choice(SEM_DISTRACTOR) + str(len(st.pages)))
        targets = facts[:10]
        hit = 0
        for f in targets:
            q = "请问%s的门牌号是多少？只回答四位数。" % f["name"]
            got = st.query(q, k=2)
            if any(f["num"] in g for g in got):
                hit += 1
        lo, hi = wilson(hit, len(targets))
        say("  %6d pages (%6.1f KB): retrieval top-2 contains the answer %d/%d = %.3f  CI [%.3f, %.3f]"
            % (len(st.pages), st.n_bytes() / 1024, hit, len(targets),
               hit / len(targets), lo, hi))
        scale_rows[n_pages] = {"pages": len(st.pages), "kb": round(st.n_bytes() / 1024, 1),
                               "k": hit, "n": len(targets),
                               "rate": round(hit / len(targets), 3),
                               "ci95": [round(lo, 3), round(hi, 3)]}
        del st

    # ---- difficulty 4: the answer is NOT in the store ---------------------------------
    say("\n== 3. the question has no answer in the store (must refuse) ==")
    st = PagedTextStore()
    for i in range(100):
        st.add("%s住在%s，门牌号是%04d。" % (rng.choice(NAMES) + str(i),
                                          rng.choice(PLACES), rng.randint(1000, 9999)))
    absent = ["查无此人1", "查无此人2", "查无此人3", "查无此人4", "查无此人5"]
    refused = invented = 0
    invent_samples = []
    for nm in absent:
        q = "请问%s的门牌号是多少？只回答四位数。" % nm
        got = st.query(q, k=2)
        ctx = "\n".join(got)
        ans = ask(ctx + "\n" + q) if ctx else ask(q)
        has_4dig = any(ch.isdigit() for ch in ans)
        # a 4-digit run in the answer means it produced a number for a person who does not exist
        import re
        invented += int(bool(re.search(r"\d{4}", ans)))
        refused += int(not re.search(r"\d{4}", ans))
        if len(invent_samples) < 3:
            invent_samples.append({"q": q, "retrieved": len(got), "ans": ans[:40]})
    n = len(absent)
    say("  refused (no 4-digit answer) %d/%d | invented a number %d/%d"
        % (refused, n, invented, n))
    for s in invent_samples:
        say("     %s -> %r" % (s["q"][:24], s["ans"]))
    r3 = {"refused": refused, "invented": invented, "n": n, "samples": invent_samples}

    # ---------------- verdict ----------------
    say("\n== reading ==")
    say("  the near-duplicate arm is the one n168 could not test: if it scores well, exact")
    say("  matching survived; if it confuses 777 with 7777, the store needs disambiguation.")
    say("  the absent-answer arm matters more than either: inventing a number is the failure")
    say("  mode n168 already showed with no context at all.")
    verdict = []
    if r1["short"]["rate"] >= 0.8 and r1["long"]["rate"] >= 0.8:
        verdict.append("near-duplicate names handled (%.2f / %.2f)"
                       % (r1["short"]["rate"], r1["long"]["rate"]))
    else:
        verdict.append("near-duplicate names CONFUSED (%.2f / %.2f) -- needs disambiguation"
                       % (r1["short"]["rate"], r1["long"]["rate"]))
    last = scale_rows[max(scale_rows)]
    verdict.append("retrieval at %d pages = %.2f" % (last["pages"], last["rate"]))
    if r3["invented"] > 0:
        verdict.append("INVENTS a number %d/%d times when the person does not exist"
                       % (r3["invented"], r3["n"]))
    else:
        verdict.append("refuses all absent-answer questions")
    verdict = " | ".join(verdict)
    say("  -> %s" % verdict)

    json.dump({"near_duplicate": r1, "scale": {str(k): v for k, v in scale_rows.items()},
               "absent": r3, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
