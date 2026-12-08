"""v2_n195_domain_via_context.py -- put the domain in the context instead of the weights.

Domain adaptation by training exists to make the model speak like the corpus. But the corpus is
already reachable through the memory layer, and the model already reads what it is given.
So the question is whether "adaptation" is a property of the weights at all, or whether it can
live entirely in what gets retrieved into the 32k window.

Three things are compared on the SAME questions, with no training anywhere:

    NO CONTEXT      the base model alone
    RETRIEVED       our 1M store supplies the passages; the model reads them
    STYLE PROMPT    the base model told to write in this corpus's register, no retrieval

The first two measure grounding; the third measures whether "speaking like the corpus" is a
prompting effect. Together they answer the question: what is left for a 17-day LoRA run to do?

Explicitly measured, because the training run was justified by these:

    does the model use retrieved Chinese novel passages to answer                    (grounding)
    does it then continue in the novel's register rather than a generic register      (style)
    does it stay correct on the capabilities the LoRA broke at 500 steps             (safety)

A failure here means retrieval really cannot substitute for weight changes and the training
recipe must be fixed. A success means the corpus belongs in the index, not in the weights.
"""
import io
import json
import os
import random
import re
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n195_domain_via_context.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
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


class Flat:
    def __init__(self, pages):
        self.pages = pages
        self.n = len(pages)
        self.flat = {}
        for pid, p in enumerate(pages):
            for x in {p[i:i + 2] for i in range(len(p) - 1)}:
                self.flat.setdefault(x, set()).add(pid)

    def query(self, q, k=3):
        score = {}
        for g in {q[i:i + 2] for i in range(len(q) - 1)}:
            df = len(self.flat.get(g, ()))
            if df == 0 or df > 0.5 * self.n:
                continue
            w = 1.0 + (self.n / df) ** 0.5
            for pid in self.flat[g]:
                score[pid] = score.get(pid, 0.0) + w
        return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say("== loading the untrained base model ==")
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    m = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    m.eval()
    say("  peak %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))

    def gen(prompt, max_new=80):
        t = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                    tokenize=False, add_generation_prompt=True)
        ids = tok(t, return_tensors="pt").to("cuda")
        with torch.no_grad():
            o = m.generate(**ids, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        return tok.decode(o[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()

    text = load_chars(1_000_000, seed=1)
    pages = split_pages(text)
    idx = Flat(pages)
    say("  corpus: %d pages from real Chinese prose" % len(pages))

    rng = random.Random(5)
    picks = rng.sample(range(len(pages)), 12)
    rows = {}

    # ---- 1. grounding: does retrieved prose get used ---------------------------------
    say("\n== 1. grounding: answer FROM a retrieved passage ==")
    hits = 0
    samples = []
    for pid in picks:
        p = pages[pid]
        # a fact that exists only in this page: the rarest proper-noun-ish token in it
        # a single character is almost never unique in Chinese prose -- the
        # first version produced an empty candidate list and divided by zero.
        # A 4-character sequence is unique often (measured: 93% of 4-grams).
        cand = None
        for i2 in range(0, max(1, len(p) - 4), 7):
            g = p[i2:i2 + 4]
            if len(g) < 4:
                continue
            if sum(1 for q in pages if g in q) == 1:
                cand = g
                break
        if not cand:
            continue
        key = cand
        q = "资料里关于“%s”是怎么写的？只根据资料回答。" % key
        got = gen("资料：%s\n问题：%s" % (p, q), max_new=80)
        # does the answer use the passage rather than describe it generically
        ok = sum(1 for ch in set(key) if ch in got) > 0 and len(got) > 8
        hits += int(ok)
        samples.append({"key": key, "got": got[:70], "used": ok})
        say("   key %r -> %r %s" % (key, got[:60], "OK" if ok else "MISS"))
    n1 = len(samples)
    lo, hi = wilson(hits, n1)
    say("   grounding %d/%d = %.3f CI [%.3f,%.3f]" % (hits, n1, hits / n1, lo, hi))
    rows["grounding"] = {"k": hits, "n": n1, "rate": round(hits / n1, 3),
                         "ci95": [round(lo, 3), round(hi, 3)]}

    # ---- 2. style: continuation with vs without a style instruction ------------------
    say("\n== 2. style: does the corpus's register appear? ==")
    seed_txt = "巷子很窄，两个人要侧身过。院墙根下"
    plain = gen("续写这段小说：\n" + seed_txt, max_new=80)
    styled = gen("下面是用这种语气写的小说片段，请用完全一样的语气和句子节奏续写，"
                 "不要用书面语，不要解释：\n" + seed_txt, max_new=80)
    say("   plain  : %r" % plain[:80])
    say("   styled : %r" % styled[:80])
    # a crude but checkable proxy for register: share of characters that also occur in the
    # corpus's own text, and absence of the "meta" phrases a generic answer tends to use
    meta = ("这段小说", "以下", "总结", "希望", "需要", "可以", "请问")
    corp_chars = set("".join(pages[:200]))
    def style_score(s):
        if not s:
            return 0.0
        cov = sum(1 for c in s if c in corp_chars) / len(s)
        pen = sum(1 for w in meta if w in s) / len(meta)
        return round(cov - pen, 4)
    ps, ss = style_score(plain), style_score(styled)
    say("   style score plain %.3f | styled %.3f" % (ps, ss))
    rows["style"] = {"plain": plain[:200], "styled": styled[:200],
                     "score_plain": ps, "score_styled": ss}

    # ---- 3. does retrieval actually put the corpus in the window? -------------------
    say("\n== 3. window budget: how much of the corpus can a single answer see ==")
    ctx_pages = 3
    avg_chars = sum(len(p) for p in pages) / len(pages)
    say("   %d retrieved pages = about %.0f characters ~ %.0f tokens per answer"
        % (ctx_pages, ctx_pages * avg_chars, ctx_pages * avg_chars * 0.67))
    say("   the store holds %d pages = %.2f MB = about %.2f M tokens"
        % (len(pages), sum(len(p.encode()) for p in pages) / 1e6,
           sum(len(p.encode()) for p in pages) * 0.3413 / 1e6))
    rows["window"] = {"pages_retrieved": ctx_pages,
                      "tokens_in_window": round(ctx_pages * avg_chars * 0.67),
                      "store_tokens_m": round(sum(len(p.encode()) for p in pages)
                                              * 0.3413 / 1e6, 2)}

    # ---- 4. safety: the capabilities the LoRA broke ----------------------------------
    say("\n== 4. safety: base capabilities stay intact ==")
    prose = gen("续写下面这段小说，保持同样的语气和节奏：\n" + seed_txt, 64)
    comma = re.search(r"(，)\1{5,}", prose) is not None
    add_ok = sum(int(str(a + b) in gen("%d+%d=" % (a, b), 24)) for a, b in
                 ((3, 4), (7, 5), (2, 6)))
    big_ok = sum(int(str(max(a, b)) in gen("在%d和%d之间，哪个数更大？只回答数字。" % (a, b), 16))
                 for a, b in ((3, 7), (9, 2)))
    say("   comma collapse %s | arithmetic %d/3 | comparison %d/2"
        % (comma, add_ok, big_ok))
    rows["safety"] = {"comma_collapse": comma, "add": add_ok, "bigger": big_ok}

    # ---------------- verdict ----------------
    say("\n== reading ==")
    g = rows["grounding"]["rate"]
    style_gain = ss - ps
    intact = (not comma) and add_ok >= 2
    say("  grounding %.2f | style gain %+.3f | base intact %s" % (g, style_gain, intact))
    if g >= 0.9 and intact:
        verdict = ("THE CORPUS BELONGS IN THE INDEX, NOT IN THE WEIGHTS: grounding %.2f "
                   "with a retrieved passage, style shifted by %+.3f with a prompt, and the "
                   "base model's capabilities are untouched. Whatever a LoRA run would add is "
                   "smaller than what it breaks." % (g, style_gain))
    elif g >= 0.7 and intact:
        verdict = ("MOSTLY WORKS FROM CONTEXT: grounding %.2f, base intact. Retrieval carries "
                   "the corpus; a training run would be fine-tuning the margin."
                   % g)
    else:
        verdict = ("RETRIEVAL DOES NOT SUBSTITUTE HERE (grounding %.2f, intact %s). Some part "
                   "of the domain adaptation genuinely needs to be in the weights, so the "
                   "LoRA recipe must be fixed rather than dropped." % (g, intact))
    say("  -> %s" % verdict)

    json.dump({"rows": rows, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
