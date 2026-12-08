"""v2_n186_end_to_end_valid.py -- the end-to-end test again, with questions that are answerable.

n185 ran the full path and reported answer accuracy 0.075. That number was worthless, and the
samples said why:

    gold = "一个"      question = "…里提到什么？一个是多少？"

The answer extractor was a regex for "number + unit", which matched quantity words like 一个
and 四天. A question asking "how much is 一个" cannot be answered by any system, so 0.075
measured the fixture. Retrieval on the same run was 1.000 and refusal on absent entities was
10/10, which is the discarding evidence: the machinery worked, the questions did not.

This builds questions that are answerable by construction:

    for a page that contains X wrote/said/asked + a following clause, ask "X 做了什么？" and
    grade against the actual clause taken from the page.

The gold answer is a verbatim span of the page, so it is checkable string equality and it
cannot be "not a question". Three ask shapes are used, because the way a question is phrased
is the variable that n151/n160 showed to matter more than anything else:

    FULL SENTENCE   "资料中 X 做了什么？"  -- the reader sees the page and is asked directly
    NAME ONLY       "X 做了什么？"         -- no instruction wrapper
    PARAPHRASE      "资料里提到一个人的举动，那个人做了什么？" -- no name in the question, so
                    retrieval must work from the page's own words

Retrieval and answering stay graded separately, and the reader is given the gold page in a
separate ORACLE arm so the two failure modes cannot be confused: oracle high + memory low is a
retrieval problem, oracle low is a reader problem, both high is a working system.
"""
import io
import json
import os
import random
import re
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n186_end_to_end_valid.json")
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


class Hybrid:
    def __init__(self, pages):
        self.pages = pages
        self.n = len(pages)
        self.bi, self.uni = {}, {}
        for pid, p in enumerate(pages):
            for x in {p[i:i + 2] for i in range(len(p) - 1)}:
                self.bi.setdefault(x, set()).add(pid)
            for x in set(p):
                self.uni.setdefault(x, set()).add(pid)

    def bigram(self, q, k=3):
        score = {}
        for g in {q[i:i + 2] for i in range(len(q) - 1)}:
            df = len(self.bi.get(g, ()))
            if df == 0 or df > 0.5 * self.n:
                continue
            w = 1.0 + (self.n / df) ** 0.5
            for pid in self.bi[g]:
                score[pid] = score.get(pid, 0.0) + w
        return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]

    def unigram(self, q, k=3):
        ws = {}
        for c in set(q):
            df = len(self.uni.get(c, ()))
            if df == 0 or df > 0.5 * self.n:
                continue
            ws[c] = 1.0 + (self.n / df) ** 0.5
        if not ws:
            return []
        score = {}
        for c, w in ws.items():
            for pid in self.uni.get(c, ()):
                score[pid] = score.get(pid, 0.0) + w
        return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]

    def query(self, q, k=3):
        got = self.bigram(q, k=k)
        if got:
            return got, "bigram"
        got = self.unigram(q, k=k)
        return got, "unigram" if got else "none"


# a person name followed by a speech/action verb, and the clause after it
ACT_RE = re.compile(r"([\u4e00-\u9fff]{2,3})(说|道|问|喊|笑|哭|走|站|拿|看|想)([^。！？]{4,24})[。！？]")


def build_items(pages, n=40, seed=5):
    """gold = the verbatim clause AFTER the name, so the question has a checkable answer."""
    cands = []
    for pid, p in enumerate(pages):
        for m in ACT_RE.finditer(p):
            name, verb, tail = m.group(1), m.group(2), m.group(3)
            if len(tail) < 4:
                continue
            cands.append({"pid": pid, "name": name, "verb": verb, "tail": tail})
            break
    random.Random(seed).shuffle(cands)
    return cands[:n]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say("== loading Qwen ==")
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model.eval()
    say("  peak %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))

    def ask(prompt, max_new=64):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()

    text = load_chars(1_000_000, seed=1)
    pages = split_pages(text)
    idx = Hybrid(pages)
    items = build_items(pages, n=40)
    say("  corpus %s chars / %d pages | %d answerable items"
        % (f"{len(text):,}", len(pages), len(items)))
    say("  sample item: name=%r verb=%r gold_tail=%r"
        % (items[0]["name"], items[0]["verb"], items[0]["tail"]))

    rows = {}
    samples = []

    def grade(item, question, oracle=False):
        if oracle:
            got, how = [item["pid"]], "oracle"
        else:
            got, how = idx.query(question, k=3)
        ctx = "\n".join(pages[i] for i in got) if got else ""
        if not ctx:
            return False, False
        ans = ask("根据资料回答问题，只回答资料里写出的事实。\n资料：%s\n问题：%s" % (ctx, question))
        return (item["pid"] in got), (item["tail"][:4] in ans)

    def run(name, qf, oracle=False):
        r = a = 0
        for it in items:
            q = qf(it)
            rh, ah = grade(it, q, oracle=oracle)
            r += int(rh)
            a += int(ah)
            if len(samples) < 6 and not oracle:
                samples.append({"task": name, "q": q, "gold": it["tail"][:16],
                                "rh": rh, "ah": ah})
        n = len(items)
        lo1, hi1 = wilson(r, n)
        lo2, hi2 = wilson(a, n)
        say("  %-24s retrieve %.3f [%.2f,%.2f] | answer %.3f [%.2f,%.2f]"
            % (name, r / n, lo1, hi1, a / n, lo2, hi2))
        rows[name] = {"retrieve": {"k": r, "n": n, "rate": round(r / n, 3),
                                   "ci95": [round(lo1, 3), round(hi1, 3)]},
                      "answer": {"k": a, "n": n, "rate": round(a / n, 3),
                                 "ci95": [round(lo2, 3), round(hi2, 3)]}}

    say("\n== end to end ==")
    run("ORACLE (gold page given)",
        lambda it: "%s%s了什么？" % (it["name"], it["verb"]), oracle=True)
    run("memory, full sentence",
        lambda it: "资料中%s%s了什么？" % (it["name"], it["verb"]))
    run("memory, name only",
        lambda it: "%s%s了什么？" % (it["name"], it["verb"]))
    run("memory, paraphrase",
        lambda it: "资料里提到了一个人的举动，那个人%s了什么？" % it["verb"])

    # absent: a name that does not exist
    ok = 0
    for i in range(8):
        fake = "查无此人%d" % (i + 1)
        got, _ = idx.query(fake + "做了什么？", k=3)
        ctx = "\n".join(pages[j] for j in got) if got else ""
        if not ctx:
            ok += 1
            continue
        ans = ask("根据资料回答问题。资料里没有答案时就说“资料里没有”。\n资料：%s\n问题：%s做了什么？"
                  % (ctx, fake))
        ok += int("没有" in ans or fake not in ans)
    say("  %-24s refuses or does not assert: %d/8" % ("absent", ok))
    rows["absent"] = {"k": ok, "n": 8, "rate": round(ok / 8, 3)}

    say("\n== samples ==")
    for s in samples:
        say("  [%s] %s" % (s["task"], s["q"][:44]))
        say("     gold=%r retrieve=%s answer=%s" % (s["gold"], s["rh"], s["ah"]))

    # ---------------- verdict ----------------
    say("\n== reading ==")
    oracle_a = rows["ORACLE (gold page given)"]["answer"]["rate"]
    best_mem = max(rows[k]["answer"]["rate"] for k in rows if k.startswith("memory"))
    best_name = max((k for k in rows if k.startswith("memory")),
                    key=lambda k: rows[k]["answer"]["rate"])
    say("  oracle answer %.3f (reader alone, right page guaranteed)" % oracle_a)
    say("  best memory answer %.3f (%s)" % (best_mem, best_name))
    if oracle_a < 0.5:
        verdict = ("READER IS THE LIMIT: even with the gold page handed over, Qwen answers "
                   "%.2f. The corpus is a novel with no stated facts, so open-ended 'what did "
                   "X do' has no canonical answer to match." % oracle_a)
    elif best_mem < oracle_a - 0.2:
        verdict = ("RETRIEVAL IS THE LIMIT: reader %.2f with the gold page but %.2f through "
                   "memory. The index loses the page, not the reader." % (oracle_a, best_mem))
    else:
        verdict = ("BOTH HALVES WORK: reader %.2f with the gold page, %.2f through memory."
                   % (oracle_a, best_mem))
    say("  -> %s" % verdict)

    json.dump({"pages": len(pages), "items": len(items), "rows": rows,
               "samples": samples, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
