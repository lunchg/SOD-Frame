"""v2_n208_long_context_corrected.py -- redo n207 with a criterion that can actually fail.

WHAT WENT WRONG IN n207, and why this file exists:

    n207 reported "answer correct: True -> True" for both arms while PRINTER saying
    "retrieval found the target page: False". Both cannot be true. The cause was the answer
    check:

        ok = needle[:20] in text or fname in text

    and the question handed to the model contained BOTH the needle and the function name:

        "函数 _edge_set_value 里，与 'def _edge_set_value(self,value):' 相关的那段逻辑..."

    So a model that merely restates the question scores as correct. The criterion could not
    fail. Every conclusion drawn from it about quality is void. The speed numbers survive,
    because they depend only on prompt length, but the claim "it answers correctly with
    retrieval too" was never tested.

WHAT THIS FILE CHANGES:

    1  the answer is a name that does NOT appear in the question, so echo cannot pass.
       The target page defines a function; that function calls some other helper. Ask which
       helper it calls. The question names the outer function only, the answer is the inner
       name, and the check is that the inner name appears in the response.
    2  the retrieval rule gets the exact-identifier index that the project already uses
       elsewhere (TextStore in qwen_memory.py relies on it): if the query contains a token
       that occurs verbatim in exactly one page, that page is ranked first. For code this is
       the right rule, because identifiers are unique by accident of naming.
    3  both arms get the SAME question and the SAME check, and a control arm is added where
       the gold page is removed from the corpus, so the "correct" answer has to become wrong.
       Without that control a pass rate means nothing -- that is the lesson n207 just taught.

The control is the important addition. If the model answers correctly with the gold page
removed, the check is still broken and the result must be discarded.
"""
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n208_long_context_corrected.json")
LLAMA = r"D:\models\llamacpp\llama-server.exe"
MODEL = r"D:\models\gpt-oss-20b-MXFP4.gguf"
CODE = os.path.join(ROOT, "data", "corpus", "github_python_decoded_v2.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PAGE_CHARS = 1800
N_PREDICT = 256
PORT = 8130


def say(*a):
    print(*a, flush=True)


class Index:
    """bigram index plus an exact-identifier bonus.

    The bonus is what n207 was missing. Its query named the function and the code verbatim,
    yet the top-3 were pages 53/58/41 while the target was page 0: character bigrams of an
    identifier are far too common to separate pages on their own.
    """

    def __init__(self, pages):
        self.pages = pages
        self.n = len(pages)
        self.flat = {}
        self.exact = {}
        for pid, p in enumerate(pages):
            for g in {p[i:i + 2] for i in range(len(p) - 1)}:
                self.flat.setdefault(g, set()).add(pid)
            for tok in set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{5,60}", p)):
                self.exact.setdefault(tok, set()).add(pid)

    def query(self, q, k=3):
        score = {}
        # exact identifier hits dominate: a name that lives in exactly one page is decisive
        for tok in set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{5,60}", q)):
            ids = self.exact.get(tok)
            if ids and len(ids) == 1:
                pid = next(iter(ids))
                score[pid] = score.get(pid, 0.0) + 100.0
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
    import random
    rng = random.Random(seed)
    size = os.path.getsize(CODE)
    start = rng.randrange(size // 4, size // 2)
    with io.open(CODE, "rb") as fh:
        fh.seek(start)
        raw = fh.read(n_pages * PAGE_CHARS * 2)
    text = raw.decode("utf-8", errors="ignore")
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


def build_probe(pages):
    """a question whose ANSWER does not appear in the question.

    Ground truth is taken from the body of the named function ONLY. The first version searched
    the whole page for callees, so it demanded an answer that the named function never used,
    scored the model's correct reply as wrong, and made a working setup look broken.
    """
    STOPWORDS = {"if", "for", "while", "return", "print", "len", "str", "int", "float",
                 "list", "dict", "set", "tuple", "range", "open", "super", "self",
                 "True", "False", "None", "def", "class", "lambda", "not", "and", "or",
                 "import", "from", "with", "as", "in", "is", "try", "except", "raise"}
    for pid, p in enumerate(pages):
        defs = list(re.finditer(r"^def\s+([A-Za-z_][A-Za-z0-9_]{4,40})\s*\(", p, re.M))
        for di, dm in enumerate(defs):
            outer = dm.group(1)
            body_end = defs[di + 1].start() if di + 1 < len(defs) else len(p)
            body = p[dm.end():body_end]
            if len(body.strip()) < 20:
                continue
            calls = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{3,40})\s*\(", body))
            calls -= STOPWORDS
            calls.discard(outer)
            for inner in sorted(calls):
                if inner in outer or outer in inner:
                    continue
                if inner not in body:
                    continue
                # unambiguous: the name must occur in exactly one page of the slice
                in_pages = sum(1 for q in pages
                               if re.search(r"\b%s\s*\(" % re.escape(inner), q))
                if in_pages != 1:
                    continue
                return pid, outer, inner
    return None, None, None


def start_server(ctx=65536, kv="q4_0"):
    args = [LLAMA, "-m", MODEL, "-ngl", "99", "--n-cpu-moe", "21", "-t", "8",
            "-c", str(ctx), "-np", "1", "--temp", "0", "--jinja",
            "--host", "127.0.0.1", "--port", str(PORT)]
    if kv != "f16":
        args += ["-ctk", kv, "-ctv", kv]
    lf = io.open(os.path.join(RUNS, "_n208_server.log"), "w", encoding="utf-8")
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
    say("LONG ENGINEERING CONTEXT, WITH A CRITERION THAT CAN FAIL")
    say("=" * 80)

    pages = load_pages(120)
    idx = Index(pages)
    pid, outer, inner = build_probe(pages)
    if pid is None:
        say("  could not build a probe where the answer is absent from the question")
        return 1

    question = ("下面的资料是一份 Python 代码库。请只根据资料回答：\n"
                "函数 %s 的函数体里调用了哪个辅助函数？只回答那个函数名，不要解释。"
                % outer)
    say("  target page %d | outer %r | answer must be %r" % (pid, outer, inner))
    say("  the answer name does NOT occur in the question: %s" % (inner not in question))

    hits = idx.query(question, k=3)
    say("  retrieval top-3 = %s | target found: %s" % (hits, pid in hits))

    def arm(label, context_pages):
        ctx = "\n\n".join(context_pages)
        r = ask(ctx + "\n\n" + question)
        text = (r["answer"] + " " + r["reasoning"])
        ok = re.search(r"\b%s\b" % re.escape(inner), text) is not None
        say("  %-28s prompt %6s tok | %6.1f s | %5.2f tok/s | correct: %s"
            % (label, r["prompt_tokens"], r["dt"], r["decode_tok_s"], ok))
        say("       %r" % text[:120].replace("\n", " "))
        return {"prompt_tokens": r["prompt_tokens"], "total_s": round(r["dt"], 1),
                "decode_tok_s": r["decode_tok_s"], "correct": ok, "text": text[:300]}

    p, lf, ready = start_server()
    if ready is None:
        say("  server did not start")
        return 1
    say("  server ready in %.0f s\n" % ready)

    results = {}
    try:
        retrieved_pages = [pages[i] for i in hits]
        results["retrieved"] = arm("RETRIEVED (top-3)", retrieved_pages)
        results["stuffed"] = arm("STUFFED (whole doc)", pages)

        # CONTROL: the same question with the gold page removed from the retrieved set.
        # If this also answers correctly, the check is still broken and nothing above counts.
        without = [pages[i] for i in hits if i != pid]
        if len(without) < len(hits) or pid not in hits:
            no_gold = [pg for i, pg in enumerate(pages) if i != pid]
            results["control_no_gold"] = arm("CONTROL (gold removed)",
                                             [p for p in no_gold[:3]])
        else:
            results["control_no_gold"] = arm("CONTROL (wrong pages only)",
                                             [pages[i] for i in hits if i != pid][:3])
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
    r, s, c = results.get("retrieved"), results.get("stuffed"), results.get("control_no_gold")
    say("  retrieval hit the target page: %s" % (pid in hits))
    if c:
        say("  CONTROL answered correctly: %s  <- must be False, or the check is broken"
            % c["correct"])
    if s and r:
        say("  prompt tokens : %d -> %d (%.1fx smaller)"
            % (s["prompt_tokens"], r["prompt_tokens"],
               s["prompt_tokens"] / max(r["prompt_tokens"], 1)))
        say("  wall time     : %.1f s -> %.1f s (%.1fx faster)"
            % (s["total_s"], r["total_s"], s["total_s"] / max(r["total_s"], 1e-9)))
        say("  decode        : %.2f -> %.2f tok/s"
            % (s["decode_tok_s"], r["decode_tok_s"]))
        say("  correct       : %s -> %s" % (s["correct"], r["correct"]))

        if c and c["correct"]:
            verdict = ("STILL UNPROVEN: the control arm, which never sees the gold page, also "
                       "answered correctly, so the criterion is still passable without the "
                       "fact. Only the speed numbers from this run are usable.")
        elif r["correct"] and not (c and c["correct"]):
            verdict = ("RETRIEVAL HOLDS UP: with the criterion proven able to fail (control "
                       "wrong), retrieval answered correctly in %.1f s against %.1f s for "
                       "stuffing -- %.1fx faster at %.1f tok/s instead of %.1f."
                       % (r["total_s"], s["total_s"],
                          s["total_s"] / max(r["total_s"], 1e-9),
                          r["decode_tok_s"], s["decode_tok_s"]))
        else:
            verdict = ("RETRIEVAL FAILED QUALITY: the control behaves correctly (so the check "
                       "works) but retrieval did not produce the right answer -- the index "
                       "rules need to improve before this substitutes for stuffing.")
    else:
        verdict = "an arm did not complete"
    say("\n  -> " + verdict)

    json.dump({"results": results, "retrieval_hit": pid in hits, "target_page": pid,
               "outer": outer, "inner": inner, "question": question, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
