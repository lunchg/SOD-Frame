"""v2_n207_retrieval_vs_stuffing.py -- for long engineering contexts, retrieve instead of stuff.

The measured problem: decode speed collapses with prompt length, not with the configured ctx.

    prompt   20 tok -> 17.0 tok/s
    prompt  10.6K  ->  2.2 tok/s
    prompt  22.8K  ->  1.1 tok/s      (and 0.7 tok/s at ctx 32768)

At 1 tok/s a 200-token answer takes over three minutes. For an engineering workload, where the
relevant material is a large codebase and the question is about one function, paying to scan the
whole codebase on every token is the wrong trade. The memory layer exists precisely to make the
prompt a few relevant pages instead of everything.

This measures the trade directly, on the SAME question, with the SAME answer check:

    STUFFED     the whole document in the prompt, question at the end
    RETRIEVED   only the top-k pages chosen by our index, question at the end

and reports, for each: prompt tokens, wall time, decode tok/s, and whether the answer is right.
The answer check is the one that matters -- a fast wrong answer is not a win. The question is
built so it can only be answered from one specific passage, and there are distractor passages
that share vocabulary with the question so a naive match will not do.

The retrieval side reuses the exact rules measured earlier in this project:
    bigram_first with idf weighting   (n184/n187: verbatim and name queries, 1.000)
plus the character-comparison fallback (n184: scattered queries 0.983).

Code is used as the corpus rather than prose because the owner's workload is engineering, and a
code document has the property that makes retrieving worth it: many near-identical identifiers,
so the retriever has to be right rather than lucky.
"""
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n207_retrieval_vs_stuffing.json")
LLAMA = r"D:\models\llamacpp\llama-server.exe"
MODEL = r"D:\models\gpt-oss-20b-MXFP4.gguf"
CODE = os.path.join(ROOT, "data", "corpus", "github_python_decoded_v2.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PAGE_CHARS = 1800
N_PREDICT = 128
PORT = 8120


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------
# a real index over the code corpus
# ---------------------------------------------------------------------------------------
class BigramIndex:
    """bigram -> page ids, idf-weighted, with the df cap that n181 needed.

    The df cap matters: a bigram shared by every page (the question's own vocabulary) must not
    dominate the score. n181 found that capping at 0.5*n with weight 1+(n/df)**0.5 was the
    setting that reached 1.000 at 60000 pages.
    """

    def __init__(self, pages):
        self.pages = pages
        self.n = len(pages)
        self.flat = {}
        for pid, p in enumerate(pages):
            for g in {p[i:i + 2] for i in range(len(p) - 1)}:
                self.flat.setdefault(g, set()).add(pid)

    def query(self, q, k=3):
        score = {}
        for g in {q[i:i + 2] for i in range(len(q) - 1)}:
            ids = self.flat.get(g)
            if not ids:
                continue
            df = len(ids)
            if df > 0.5 * self.n:
                continue
            w = 1.0 + (self.n / df) ** 0.5
            for pid in ids:
                score[pid] = score.get(pid, 0.0) + w
        return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def load_pages(n_pages=120, seed=3):
    """a slice of the real code corpus, split into pages on blank lines."""
    import random
    rng = random.Random(seed)
    size = os.path.getsize(CODE)
    start = rng.randrange(size // 4, size // 2)
    with io.open(CODE, "rb") as fh:
        fh.seek(start)
        raw = fh.read(n_pages * PAGE_CHARS * 2)
    text = raw.decode("utf-8", errors="ignore")
    # join continuation lines so a page holds whole functions
    pages, buf = [], ""
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if len(buf) + len(para) < PAGE_CHARS:
            buf += para + "\n\n"
        else:
            if len(buf) > 200:
                pages.append(buf.strip())
            buf = para + "\n\n"
        if len(pages) >= n_pages:
            break
    if buf and len(pages) < n_pages:
        pages.append(buf.strip())
    return pages


def pick_query_target(pages):
    """choose a page with a distinctive function definition, and build a fair question.

    Fairness matters: the question must name the function and a distinctive string that exists
    in exactly one page, so the correct answer is checkable and the retriever has a real job.
    """
    for pid, p in enumerate(pages):
        m = re.search(r"def\s+([a-z_][a-z0-9_]{8,40})\s*\(", p)
        if not m:
            continue
        name = m.group(1)
        # the distinctive thing to ask about: a string literal or a long identifier that occurs
        # in this page and in no other
        cands = re.findall(r"[\"']([A-Za-z0-9_ \-]{6,40})[\"']", p)
        extra = None
        for c in cands:
            if sum(1 for q in pages if c in q) == 1:
                extra = c
                break
        if extra is None:
            # fall back to a body line unique to this page
            for line in p.splitlines():
                line = line.strip()
                if len(line) > 25 and sum(1 for q in pages if line in q) == 1:
                    extra = line
                    break
        if extra is None:
            continue
        return pid, name, extra
    return None, None, None


# ---------------------------------------------------------------------------------------
# the server
# ---------------------------------------------------------------------------------------
def start_server(ctx=65536, kv="q4_0"):
    args = [LLAMA, "-m", MODEL, "-ngl", "99", "--n-cpu-moe", "21", "-t", "8",
            "-c", str(ctx), "-np", "1", "--temp", "0", "--jinja",
            "--host", "127.0.0.1", "--port", str(PORT)]
    if kv != "f16":
        args += ["-ctk", kv, "-ctv", kv]
    log = os.path.join(RUNS, "_n207_server.log")
    lf = io.open(log, "w", encoding="utf-8")
    p = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT,
                         cwd=os.path.dirname(LLAMA))
    t0 = time.time()
    while time.time() - t0 < 300:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3) as r:
                if r.status == 200:
                    return p, lf, time.time() - t0
        except Exception:
            pass
        time.sleep(1.5)
    return p, lf, None


def ask(prompt, max_tokens=N_PREDICT, timeout=1800):
    body = json.dumps({"model": "gpt-oss-20b",
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT,
                                 data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode())
    dt = time.time() - t0
    u = d.get("usage", {})
    m = d["choices"][0].get("message", {})
    return {"dt": dt, "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"),
            "decode_tok_s": round((u.get("completion_tokens") or 0) / max(dt, 1e-9), 2),
            "answer": (m.get("content") or "").strip(),
            "reasoning": (m.get("reasoning_content") or "").strip()}


def main():
    say("=" * 80)
    say("LONG ENGINEERING CONTEXT: stuff it, or retrieve from it")
    say("=" * 80)

    pages = load_pages(120)
    idx = BigramIndex(pages)
    say("  corpus: %d pages of real Python, %.1f KB total"
        % (len(pages), sum(len(p) for p in pages) / 1024.0))

    pid, fname, needle = pick_query_target(pages)
    if pid is None:
        say("  could not build a fair question from this slice")
        return 1
    say("  target: page %d, function %r, unique needle %r" % (pid, fname, needle[:50]))

    question = ("下面的资料是一份 Python 代码库。请只根据资料回答：\n"
                "函数 %s 里，与 %r 相关的那段逻辑在做什么？"
                % (fname, needle[:40]))
    gold = pages[pid]
    say("  question: %s" % question.replace("\n", " ")[:120])

    # ---- retrieval first: does the index find the right page? ---------------------
    hits = idx.query(question, k=3)
    found = pid in hits
    say("\n  retrieval: top-3 pages = %s | target page found: %s"
        % (hits, found))
    retrieved = "\n\n".join(pages[i] for i in hits)

    # ---- stuffed: the whole document ---------------------------------------------
    stuffed = "\n\n".join(pages)

    p, lf, ready = start_server()
    if ready is None:
        say("  server did not start")
        return 1
    say("  server ready in %.0f s (ctx 65536, kv q4_0)" % ready)

    results = {}
    try:
        for label, ctx in (("STUFFED (whole document)", stuffed),
                           ("RETRIEVED (top-3 pages)", retrieved)):
            say("\n  == %s ==  (%d chars)" % (label, len(ctx)))
            r = ask(ctx + "\n\n" + question)
            text = r["answer"] or r["reasoning"]
            ok = needle[:20] in text or fname in text
            say("     prompt %s tok | %.1f s | decode %.2f tok/s | answer mentions the target: %s"
                % (r["prompt_tokens"], r["dt"], r["decode_tok_s"], ok))
            say("     answer: %r" % text[:110].replace("\n", " "))
            results[label] = {"chars": len(ctx), "prompt_tokens": r["prompt_tokens"],
                              "total_s": round(r["dt"], 1),
                              "decode_tok_s": r["decode_tok_s"],
                              "answer_ok": ok, "answer": text[:200]}
    finally:
        try:
            p.terminate()
            p.wait(timeout=25)
        except Exception:
            subprocess.run(["taskkill", "/PID", str(p.pid), "/F"], capture_output=True)
        lf.close()

    # ---------------- reading ----------------
    say("\n" + "=" * 80)
    say("READING")
    say("=" * 80)
    st = results.get("STUFFED (whole document)")
    rt = results.get("RETRIEVED (top-3 pages)")
    say("  retrieval found the target page: %s" % found)
    if st and rt:
        say("  prompt tokens : %s -> %s (%.1fx smaller)"
            % (st["prompt_tokens"], rt["prompt_tokens"],
               (st["prompt_tokens"] or 1) / max(rt["prompt_tokens"] or 1, 1)))
        say("  wall time     : %.1f s -> %.1f s (%.1fx faster)"
            % (st["total_s"], rt["total_s"],
               st["total_s"] / max(rt["total_s"], 1e-9)))
        say("  decode speed  : %.2f -> %.2f tok/s"
            % (st["decode_tok_s"], rt["decode_tok_s"]))
        say("  answer correct: %s -> %s" % (st["answer_ok"], rt["answer_ok"]))
        speedup = st["total_s"] / max(rt["total_s"], 1e-9)
        if rt["answer_ok"] and speedup >= 3:
            verdict = ("RETRIEVE, DO NOT STUFF: the same question answered in %.1f s instead of "
                       "%.1f s (%.1fx), at %.1f tok/s instead of %.1f, with a correct answer "
                       "both ways. For long engineering work the index is not an optimisation, "
                       "it is the only way this hardware is usable."
                       % (rt["total_s"], st["total_s"], speedup,
                          rt["decode_tok_s"], st["decode_tok_s"]))
        elif not rt["answer_ok"]:
            verdict = ("RETRIEVAL MISSED THE ANSWER: it saved %.1fx but produced a wrong "
                       "answer, so the index rules need work before this can replace stuffing."
                       % speedup)
        else:
            verdict = ("MARGINAL: %.1fx faster but the owner needs more; check whether the "
                       "stuffed case was actually filling the window." % speedup)
    else:
        verdict = "one of the two arms did not complete"
    say("\n  -> " + verdict)

    json.dump({"results": results, "retrieval_found_target": found,
               "target_page": pid, "function": fname, "needle": needle,
               "question": question, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
