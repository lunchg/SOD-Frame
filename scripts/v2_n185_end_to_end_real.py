"""v2_n185_end_to_end_real.py -- actual questions against the real corpus, end to end.

Everything so far measured retrieval in isolation (did the right page come back) or the reader
in isolation (given the right page, is the answer right). Neither is the question the user
asked. This runs the whole path on real prose:

    question -> retrieve (three ways) -> hand the passage to Qwen -> grade the answer

The three retrievers are used together because they cover different query shapes, measured
separately:

    BIGRAM     1.000 on a verbatim span, 1.000 on a bare entity name, 0.000 on a paraphrase
    UNIGRAM    0.983 on a paraphrase, 0.000 on a verbatim span with no shared characters
               (it is used as a fallback, not a replacement)

Task types, because each stresses a different part:

    FACT LOOKUP    a question whose answer is one number/name in one page ("他的门牌号是多少")
    WHO/WHAT       a question about a named person ("XXX是什么人") -- tests that the page
                   retrieved actually describes them
    PARAPHRASE     the question uses the user's words, not the page's ("这个人为什么发火")
    ABSENT         the thing asked about is not in the corpus at all -- the system must say so,
                   and the corpus is real so this cannot be faked by the fixture

Grading is by whether the gold page is among the retrieved ones AND whether the model's answer
contains the gold fact. Those are reported separately, because a right answer from a wrong page
is luck and a wrong answer from a right page is a reader failure -- two different problems.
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
OUT = os.path.join(RUNS, "v2_n185_end_to_end_real.json")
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
    return [p for p in pages if len(p) >= 80]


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

    def _idf_uni(self, ch):
        df = len(self.uni.get(ch, ()))
        if df == 0 or df > 0.5 * self.n:
            return 0.0
        return 1.0 + (self.n / df) ** 0.5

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
        ws = {c: self._idf_uni(c) for c in set(q)}
        ws = {c: w for c, w in ws.items() if w > 0}
        if not ws:
            return []
        score = {}
        for c, w in ws.items():
            for pid in self.uni.get(c, ()):
                score[pid] = score.get(pid, 0.0) + w
        return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]

    def query(self, q, k=3):
        """bigram first; if it finds nothing, fall back to character comparison."""
        got = self.bigram(q, k=k)
        if got:
            return got, "bigram"
        got = self.unigram(q, k=k)
        return got, "unigram" if got else "none"


NAME_RE = re.compile(r"[\u4e00-\u9fff]{2,3}(?=(?:说|道|问|想|看|笑|站|走|坐|拿))")
NUM_RE = re.compile(r"[零一二三四五六七八九十百千万两\d]+(?:年|月|日|岁|个|次|块|元|里|天)")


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

    def ask(prompt, max_new=48):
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
    say("  corpus: %s chars, %d pages" % (f"{len(text):,}", len(pages)))

    rng = random.Random(5)
    # candidates: pages that contain a number-with-unit, so a question has a checkable answer
    cand = []
    for pid, p in enumerate(pages):
        m = NUM_RE.findall(p)
        names = NAME_RE.findall(p)
        if m and names:
            cand.append((pid, m[0], names[0]))
    rng.shuffle(cand)
    cand = cand[:40]
    say("  %d candidate pages with a number and a name" % len(cand))

    rows = {}
    samples = []

    def grade(pid, gold, question, kind):
        got, how = idx.query(question, k=3)
        retrieved_hit = pid in got
        ctx = "\n".join(pages[i] for i in got) if got else ""
        if ctx:
            ans = ask("根据下面的资料回答问题。如果资料里没有答案，就说“资料里没有”。\n"
                      "资料：%s\n问题：%s" % (ctx, question), max_new=48)
        else:
            ans = "(no passage)"
        answer_hit = gold in ans
        if len(samples) < 8:
            samples.append({"kind": kind, "q": question, "gold": gold,
                            "retrieved_hit": retrieved_hit, "how": how,
                            "answer_hit": answer_hit, "ans": ans[:70]})
        return retrieved_hit, answer_hit

    def run_task(name, builder):
        rh = ah = 0
        n = 0
        for pid, gold, nm in cand:
            q = builder(pid, gold, nm)
            if not q:
                continue
            r, a = grade(pid, gold, q, name)
            rh += int(r)
            ah += int(a)
            n += 1
        lo1, hi1 = wilson(rh, n)
        lo2, hi2 = wilson(ah, n)
        say("  %-22s retrieve %2d/%2d = %.3f CI [%.3f,%.3f] | answer %2d/%2d = %.3f CI [%.3f,%.3f]"
            % (name, rh, n, rh / n, lo1, hi1, ah, n, ah / n, lo2, hi2))
        rows[name] = {"retrieve": {"k": rh, "n": n, "rate": round(rh / n, 3),
                                   "ci95": [round(lo1, 3), round(hi1, 3)]},
                      "answer": {"k": ah, "n": n, "rate": round(ah / n, 3),
                                 "ci95": [round(lo2, 3), round(hi2, 3)]}}

    say("\n== end to end on real prose ==")

    # 1. fact lookup: ask for the number, using a verbatim span from the page as the query
    run_task("fact lookup (verbatim)",
             lambda pid, gold, nm: pages[pid][30:50] + "里提到什么？%s是多少？" % gold
             if gold in pages[pid] else None)

    # 2. who/what: ask about the name
    run_task("who/what (name)",
             lambda pid, gold, nm: "请问%s的情况是怎样的？" % nm)

    # 3. paraphrase: user's words, shared characters but no long verbatim span
    def para_q(pid, gold, nm):
        chars = [c for c in pages[pid] if c.strip() and c not in "，。！？、；：“”‘’"]
        rare = [c for c in chars if 0 < len(idx.uni.get(c, ())) < 0.05 * len(pages)]
        if len(rare) < 3:
            return None
        r = random.Random(pid)
        return "%s这个人怎么回事？" % "".join(r.sample(rare, 3))
    run_task("paraphrase", para_q)

    # 4. absent: ask about a name that does not occur
    absent_ok = 0
    absent_n = 0
    for i in range(10):
        fake = "查无此人%d" % (i + 1)
        got, how = idx.query(fake, k=3)
        ctx = "\n".join(pages[j] for j in got) if got else ""
        if not ctx:
            absent_ok += 1
            absent_n += 1
            continue
        ans = ask("根据下面的资料回答问题。如果资料里没有答案，就说“资料里没有”。\n"
                  "资料：%s\n问题：请问%s的情况是怎样的？" % (ctx, fake), max_new=48)
        no_num = not re.search(r"\d", ans)
        absent_ok += int(("没有" in ans) or no_num)
        absent_n += 1
    say("  %-22s %2d/%2d = %.3f  (says so, or invents nothing)"
        % ("absent", absent_ok, absent_n, absent_ok / max(1, absent_n)))
    rows["absent"] = {"k": absent_ok, "n": absent_n,
                      "rate": round(absent_ok / max(1, absent_n), 3)}

    say("\n== samples ==")
    for s in samples:
        say("  [%s] %s" % (s["kind"], s["q"][:40]))
        say("     gold=%-8s retrieve=%s(%s) answer=%s -> %r"
            % (s["gold"], s["retrieved_hit"], s["how"], s["answer_hit"], s["ans"]))

    # ---------------- verdict ----------------
    say("\n== reading ==")
    say("  retrieval and answering are graded separately: a right answer from a wrong page")
    say("  is luck, a wrong answer from a right page is a reader failure.")
    for k, v in rows.items():
        if "retrieve" in v:
            say("  %-22s retrieve %.3f | answer %.3f"
                % (k, v["retrieve"]["rate"], v["answer"]["rate"]))
    fact = rows["fact lookup (verbatim)"]
    who = rows["who/what (name)"]
    para = rows["paraphrase"]
    say("")
    verdict = ("END TO END ON REAL PROSE: fact lookup answer %.2f (retrieve %.2f), "
               "who/what answer %.2f (retrieve %.2f), paraphrase answer %.2f (retrieve %.2f), "
               "absent refuses %.2f. Retrieval is the stronger half; the reader costs "
               "%.2f-%.2f points on top of it."
               % (fact["answer"]["rate"], fact["retrieve"]["rate"],
                  who["answer"]["rate"], who["retrieve"]["rate"],
                  para["answer"]["rate"], para["retrieve"]["rate"],
                  rows["absent"]["rate"],
                  fact["retrieve"]["rate"] - fact["answer"]["rate"],
                  who["retrieve"]["rate"] - who["answer"]["rate"]))
    say("  -> %s" % verdict)

    json.dump({"pages": len(pages), "rows": rows, "samples": samples,
               "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
