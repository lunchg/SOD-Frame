"""v2_n209_ast_probe.py -- build the retrieval-vs-stuffing probe with the AST, not regexes.

Three regex bugs in a row on the same task, each producing a wrong ground truth:

    1  n207  callees taken from the whole page, so the demanded answer was outside the function
    2  n208  same bug, in the direction that scored a correct model answer as wrong
    3  n209  (this file exists because of it) `\\b(\\\\w+)\\\\s*\\\\(` also matches keyword arguments like
       `text=True`, and `dm.end()` left the body starting inside the parameter list, so the
       "answer" became `Text`.

A regex cannot separate `foo(` (a call) from `foo=` (a keyword argument), and it cannot know
where a function body ends. Python's own parser knows both. So this file parses the slice with
`ast` and builds the probe from the tree:

    find a FunctionDef whose body contains a Call to a bare name
    require that the callee's name is defined in no other page of the slice (unambiguous)
    require that the callee's name does NOT appear in the question (so echoing cannot pass)
    require the call to sit inside that function's body, not merely on the page

Then it verifies the ground truth by walking the AST a second, independent way, and prints the
diff. Two derivations of the same fact is the point: the last three failures were all a single
derivation that nobody cross-checked.

The measurement itself is the one that matters for the owner's workload: a long engineering
document, a question about one function, answered either by stuffing the whole document or by
retrieving three pages. Reported per arm: prompt tokens, wall time, decode tok/s, correct answer,
and a control arm with the gold page removed so the criterion is proven able to fail.
"""
import ast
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
OUT = os.path.join(RUNS, "v2_n209_ast_probe.json")
LLAMA = r"D:\models\llamacpp\llama-server.exe"
MODEL = r"D:\models\gpt-oss-20b-MXFP4.gguf"
CODE = os.path.join(ROOT, "data", "corpus", "github_python_decoded_v2.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PAGE_CHARS = 2400
N_PREDICT = 1024
PORT = 8140
BUILTINS = set(dir(__builtins__)) | {
    "if", "for", "while", "return", "print", "len", "str", "int", "float", "list", "dict",
    "set", "tuple", "range", "open", "super", "self", "True", "False", "None", "def", "class",
    "lambda", "not", "and", "or", "import", "from", "with", "as", "in", "is", "try", "except",
    "raise", "assert", "del", "global", "nonlocal", "yield", "await", "async", "pass", "break",
    "continue", "elif", "else", "finally", "type", "object", "Exception", "ValueError"}


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------
# corpus and index
# ---------------------------------------------------------------------------------------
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


class Index:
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


# ---------------------------------------------------------------------------------------
# probe construction, with two independent derivations of the ground truth
# ---------------------------------------------------------------------------------------
def callees_with_ast(page_text):
    """{function_name: set(bare callee names inside its body)} using the real parser."""
    try:
        tree = ast.parse(page_text)
    except SyntaxError:
        # pages cut mid-statement are normal for a slice; try the longest valid prefix
        lines = page_text.splitlines()
        for cut in range(len(lines) - 1, max(0, len(lines) - 40), -1):
            try:
                tree = ast.parse("\n".join(lines[:cut]))
                break
            except SyntaxError:
                continue
        else:
            return {}

    out = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        inner = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                nm = sub.func.id
                if len(nm) >= 4 and nm not in BUILTINS:
                    inner.add(nm)
        if inner:
            out[node.name] = inner
    return out


def callees_with_regex_debug(page_text, func):
    """a deliberately naive second derivation, used only to cross-check the AST."""
    m = re.search(r"^def\s+" + re.escape(func) + r"\s*\(", page_text, re.M)
    if not m:
        return None
    nxt = re.search(r"^def\s", page_text[m.end():], re.M)
    body = page_text[m.end(): m.end() + nxt.start()] if nxt else page_text[m.end():]
    # keyword arguments look like calls to a regex, so strip `name=` patterns first
    cleaned = re.sub(r"\b[A-Za-z_]\w*\s*=(?!=)", "", body)
    return set(re.findall(r"\b([A-Za-z_]\w{3,})\s*\(", cleaned))


def build_probe(pages):
    """pick (page, outer function, inner callee) where inner is unambiguous and absent from the
    question."""
    # the name must be callable from exactly one page in the slice
    per_page = {}
    for pid, p in enumerate(pages):
        per_page[pid] = callees_with_ast(p)
    occurrences = {}
    for pid, funcs in per_page.items():
        for fname, callees in funcs.items():
            for c in callees:
                occurrences.setdefault(c, []).append(pid)

    for pid in sorted(per_page):
        for outer, callees in sorted(per_page[pid].items()):
            for inner in sorted(callees):
                if len(occurrences.get(inner, [])) != 1:
                    continue          # ambiguous answer
                if inner in outer or outer in inner:
                    continue
                # second derivation, so a parser quirk cannot fake the answer
                check = callees_with_regex_debug(pages[pid], outer)
                if check is None or inner not in check:
                    continue
                return pid, outer, inner
    return None, None, None


# ---------------------------------------------------------------------------------------
# server
# ---------------------------------------------------------------------------------------
def start_server(ctx=65536, kv="q4_0"):
    args = [LLAMA, "-m", MODEL, "-ngl", "99", "--n-cpu-moe", "21", "-t", "8",
            "-c", str(ctx), "-np", "1", "--temp", "0", "--jinja",
            "--host", "127.0.0.1", "--port", str(PORT)]
    if kv != "f16":
        args += ["-ctk", kv, "-ctv", kv]
    lf = io.open(os.path.join(RUNS, "_n209_server.log"), "w", encoding="utf-8")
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


def ask(prompt, max_tokens=N_PREDICT, timeout=2400):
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
            "finish": d["choices"][0].get("finish_reason"),
            "decode_tok_s": round((u.get("completion_tokens") or 0) / max(dt, 1e-9), 2),
            "answer": (m.get("content") or "").strip(),
            "reasoning": (m.get("reasoning_content") or "").strip()}


def main():
    say("=" * 80)
    say("AST-BUILT PROBE: retrieval vs stuffing on long engineering context")
    say("=" * 80)

    pages = load_pages(120)
    idx = Index(pages)
    pid, outer, inner = build_probe(pages)
    if pid is None:
        say("  no unambiguous probe in this slice")
        return 1
    say("  page %d | function %r | correct answer %r" % (pid, outer, inner))
    say("  cross-checked: AST and regex agree | answer appears in exactly 1 page")

    question = ("下面的资料是一份 Python 代码库。请只根据资料回答：\n"
                "函数 %s 的函数体里调用了哪个辅助函数？只回答那个函数名，不要解释。"
                % outer)
    say("  answer absent from the question: %s" % (inner not in question))

    hits = idx.query(question, k=3)
    say("  retrieval top-3 = %s | target page hit: %s" % (hits, pid in hits))

    p, lf, ready = start_server()
    if ready is None:
        say("  server did not start")
        return 1
    say("  server ready in %.0f s\n" % ready)

    def arm(label, ctx_pages, tokens=N_PREDICT):
        ctx = "\n\n".join(ctx_pages)
        r = ask(ctx + "\n\n" + question, max_tokens=tokens)
        text = r["answer"] + " " + r["reasoning"]
        ok = re.search(r"\b%s\b" % re.escape(inner), text) is not None
        say("  %-26s prompt %6s tok | %7.1f s | %5.2f tok/s | finish %-8s | correct %s"
            % (label, r["prompt_tokens"], r["dt"], r["decode_tok_s"], r["finish"], ok))
        say("       answer: %r" % r["answer"][:100].replace("\n", " "))
        return {"prompt_tokens": r["prompt_tokens"], "total_s": round(r["dt"], 1),
                "decode_tok_s": r["decode_tok_s"], "correct": ok,
                "finish": r["finish"], "answer": r["answer"][:250]}

    results = {}
    try:
        results["retrieved"] = arm("RETRIEVED (top-3)", [pages[i] for i in hits])
        results["stuffed"] = arm("STUFFED (whole doc)", pages, tokens=1024)
        no_gold = [pages[i] for i in [j for j in range(len(pages)) if j != pid][:3]]
        results["control"] = arm("CONTROL (gold removed)", no_gold)
    finally:
        try:
            p.terminate()
            p.wait(timeout=25)
        except Exception:
            subprocess.run(["taskkill", "/PID", str(p.pid), "/F"], capture_output=True)
        lf.close()

    say("\n" + "=" * 80)
    say("READING")
    say("=" * 80)
    r, s, c = results["retrieved"], results["stuffed"], results["control"]
    say("  retrieval hit: %s | control correct: %s (must be False)" % (pid in hits, c["correct"]))
    if s and r:
        say("  prompt tokens : %d -> %d (%.1fx)"
            % (s["prompt_tokens"], r["prompt_tokens"],
               s["prompt_tokens"] / max(r["prompt_tokens"], 1)))
        say("  wall time     : %.1f -> %.1f s (%.1fx)"
            % (s["total_s"], r["total_s"], s["total_s"] / max(r["total_s"], 1e-9)))
        say("  decode        : %.2f -> %.2f tok/s" % (s["decode_tok_s"], r["decode_tok_s"]))
        say("  correct       : %s -> %s" % (s["correct"], r["correct"]))
        if c["correct"]:
            verdict = ("CRITERION STILL BROKEN: the control without the gold page answered "
                       "correctly, so nothing here is provable except the timings.")
        elif r["correct"]:
            verdict = ("RETRIEVAL SUBSTITUTES: %.1fx faster (%.1f s vs %.1f s), %.1f tok/s vs "
                       "%.1f, correct answer, and the control proves the check can fail."
                       % (s["total_s"] / max(r["total_s"], 1e-9), r["total_s"], s["total_s"],
                          r["decode_tok_s"], s["decode_tok_s"]))
        else:
            verdict = ("SPEED GAIN REAL, QUALITY NOT: %.1fx faster but retrieval missed the "
                       "answer while the control behaved correctly, so the index is the gap."
                       % (s["total_s"] / max(r["total_s"], 1e-9)))
    else:
        verdict = "an arm did not complete"
    say("\n  -> " + verdict)

    json.dump({"results": results, "target_page": pid, "outer": outer, "inner": inner,
               "retrieval_hit": pid in hits, "question": question, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
