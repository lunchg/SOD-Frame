"""serve_rag.py -- the retrieval endpoint: same OpenAI API, but the prompt is a few pages.

The measured reason this exists (n209, with a control that proves the check can fail):

    stuffing a 120-page code slice   64,942 prompt tokens   263.4 s   2.25 tok/s
    retrieving 3 pages                 1,751 prompt tokens    68.5 s  14.96 tok/s
    both answered correctly; removing the gold page made the answer wrong

For an engineering workload the stuffing cost is the difference between usable and not: a
200-token answer takes 90 seconds stuffed and 13 seconds retrieved.

So this wraps the llama.cpp server in a thin proxy that speaks the same OpenAI protocol. A
client changes one base URL and nothing else:

    http://127.0.0.1:8090/v1/chat/completions

Behaviour:

    INDEXED      every file under the configured roots is chunked and indexed at startup.
                 Query-time cost is a handful of dict lookups; the n181/n184 figures were
                 18-30 ms at 60000 pages, so no GPU and no vectors are involved.
    RETRIEVED    the user's message is used as the query; the top-k pages are put in a
                資料/资料 block in the system message, and the question follows.
    FALLBACK     if retrieval finds nothing above a floor, the request goes through unmodified
                 rather than answering from an empty context -- a model told to read an empty
                 block will invent, and n178 measured that (absent entity refused 1/3).
    PASSTHROUGH  streaming, tools, temperature, max_tokens and every other field are forwarded
                 untouched, so nothing breaks that worked before.

Two rules from the project's own measurements are baked in:

    bigram_first + idf, with the df cap at 0.5*n and weight 1+(n/df)**0.5   (n181: 1.000 at 60000)
    exact-identifier boost, so a name that lives in one page is decisive   (n208/n209: necessary
                                                                            for code, where bigrams
                                                                            of an identifier are
                                                                            common everywhere)

Health and introspection endpoints are added so the index can be verified without a model call:
    GET /health          proxy + index status
    GET /v1/models       the model id the downstream server reports
    GET /index/stats     page count, bytes, build time
    GET /index/search?q= a dry-run retrieval, shows what WOULD be sent
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_ROOTS = [r"D:\SeaCoT\scripts", r"D:\SeaCoT"]
DEFAULT_UPSTREAM = "http://127.0.0.1:8080"
TEXT_EXT = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini",
            ".js", ".ts", ".tsx", ".jsx", ".c", ".h", ".cpp", ".hpp", ".rs", ".go",
            ".java", ".sh", ".ps1", ".sql", ".html", ".css"}
SKIP_DIRS = {".git", "__pycache__", "node_modules", "runs", ".venv", "venv", "dist",
             "build", ".mypy_cache", ".pytest_cache"}
PAGE_CHARS = 2400


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------
# index
# ---------------------------------------------------------------------------------------
class Corpus:
    """chunks of files, with a bigram index and an exact-token index.

    Two indexes because they answer different questions and the project measured both:
    bigrams handle "find the passage that talks about this", exact tokens handle "find the
    function named foo" -- and for code the second one is what makes retrieval reliable.
    """

    def __init__(self, roots, page_chars=PAGE_CHARS):
        self.roots = roots
        self.page_chars = page_chars
        self.pages = []
        self.sources = []
        self.flat = {}
        self.exact = {}
        self.build_s = 0.0
        self.bytes = 0

    def build(self):
        t0 = time.time()
        files = []
        for root in self.roots:
            if os.path.isfile(root):
                files.append(root)
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
                for fn in filenames:
                    if os.path.splitext(fn)[1].lower() in TEXT_EXT:
                        files.append(os.path.join(dirpath, fn))
        seen = set()
        for path in files:
            if path in seen:
                continue
            seen.add(path)
            try:
                if os.path.getsize(path) > 4_000_000:
                    continue
                raw = io.open(path, "rb").read()
                text = raw.decode("utf-8", errors="ignore")
            except OSError:
                continue
            if not text.strip():
                continue
            self.bytes += len(raw)
            for chunk in self._chunk(text):
                self.pages.append(chunk)
                self.sources.append(path)
        # indexes
        for pid, p in enumerate(self.pages):
            for g in {p[i:i + 2] for i in range(len(p) - 1)}:
                self.flat.setdefault(g, set()).add(pid)
            for tok in set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]{5,80}", p)):
                self.exact.setdefault(tok, set()).add(pid)
                # 'Corpus.build' is captured as one token, which never matches a page that
                # stores 'Corpus' and 'build' separately -- so split on dots and index the
                # parts too. Without this, 'Corpus.build 怎么遍历目录' retrieved nothing.
                if "." in tok:
                    for part in tok.split("."):
                        if len(part) >= 5:
                            self.exact.setdefault(part, set()).add(pid)
        # FILE-NAME INDEX. Measured failure it fixes: a query naming "serve_rag.py" retrieved
        # nothing from that file, because the file's own name appeared only in its path and the
        # path was not indexed.
        self.byname = {}
        for pid, path in enumerate(self.sources):
            base = os.path.basename(path)
            for tok in {term.lower() for term in
                        re.findall(r"[A-Za-z0-9_]{3,}", base)}:
                self.byname.setdefault(tok, set()).add(pid)
        self.build_s = time.time() - t0
        return self

    def _chunk(self, text):
        """split on blank lines, packing paragraphs up to page_chars.

        Blank-line splitting matters for code: a chunk that starts mid-function is much harder
        for the reader to use, and the measurement in n209 used whole-function pages.
        """
        out, buf = [], ""
        for para in text.split("\n\n"):
            para = para.strip("\n")
            if not para.strip():
                continue
            if len(para) > self.page_chars:
                if buf:
                    out.append(buf)
                    buf = ""
                for i in range(0, len(para), self.page_chars):
                    out.append(para[i:i + self.page_chars])
                continue
            if len(buf) + len(para) < self.page_chars:
                buf = (buf + "\n\n" + para) if buf else para
            else:
                out.append(buf)
                buf = para
        if buf:
            out.append(buf)
        return [p for p in out if len(p.strip()) > 80]

    def search(self, query, k=3, min_score=1.0):
        """rank pages for a query using name hits, exact tokens, and distinct bigrams.

        Three measured defects this replaces:
          * names were not indexed, so a query naming a file found nothing from it
          * the unique-token bonus required df==1, so a name in 2 pages scored zero
          * bigram scores accumulated per occurrence, letting a page that repeats common
            vocabulary outrank the page that answers the question
        """
        n = len(self.pages)
        if n == 0:
            return []
        score = {}

        def bump(pid, amount):
            score[pid] = score.get(pid, 0.0) + amount

        # (a) file-name evidence: strongest signal for "which artifact is this about"
        q_terms = {t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", query)}
        for term in q_terms:
            for pid in self.byname.get(term, ()):          # noqa: E501
                bump(pid, 60.0)

        # (b) exact identifiers, weighted by rarity rather than gated on uniqueness
        qtokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]{5,80}", query))
        parts = set(qtokens)
        for tok in list(qtokens):
            if "." in tok:
                parts |= {x for x in tok.split(".") if len(x) >= 5}
        for tok in parts:
            ids = self.exact.get(tok)
            if not ids:
                continue
            df = len(ids)
            if df > 0.25 * n:
                continue                                   # too common to mean anything
            w = 40.0 / (1.0 + df)
            for pid in ids:
                bump(pid, w)

        # (c) distinct bigrams, normalised so long pages cannot win by volume
        q_bigrams = {query[i:i + 2] for i in range(len(query) - 1)}
        if q_bigrams:
            per_page = {}
            for g in q_bigrams:
                ids = self.flat.get(g)
                if not ids:
                    continue
                df = len(ids)
                if df > 0.5 * n:
                    continue                                # present almost everywhere
                w = (1.0 + (n / df) ** 0.5)
                for pid in ids:
                    per_page[pid] = per_page.get(pid, 0.0) + w
            for pid, s in per_page.items():
                # at most one query's worth of bigram credit, so a page cannot score by
                # repeating a common phrase
                bump(pid, min(s, 6.0))

        # bigrams ALONE are not evidence. Measured: "1+1 ?" and "how is the weather" each
        # matched a few common bigrams and produced a hit at the 12.0 cap. An answerable
        # question about this corpus names something -- a file, a class, an identifier -- so
        # require one of those before returning a page at all.
        strong = set()
        for term in q_terms:
            strong |= self.byname.get(term, set())
        for tok in parts:
            ids = self.exact.get(tok)
            if ids and len(ids) <= 0.25 * n:
                strong |= ids

        ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:max(k * 4, 12)]
        kept = [(pid, sc) for pid, sc in ranked if sc >= min_score and pid in strong]
        return kept[:k]

    def stats(self):
        return {"pages": len(self.pages), "files": len(set(self.sources)),
                "mb": round(self.bytes / 1e6, 2), "build_s": round(self.build_s, 2),
                "roots": self.roots}


# ---------------------------------------------------------------------------------------
# proxy
# ---------------------------------------------------------------------------------------
class Proxy:
    def __init__(self, upstream, corpus, top_k=3, min_score=11.0, max_ctx_chars=9000,
                 identity=False, retrieve=False):
        self.upstream = upstream.rstrip("/")
        self.identity_on = identity
        self.retrieve_on = retrieve
        self.corpus = corpus
        self.top_k = top_k
        self.min_score = min_score
        self.max_ctx_chars = max_ctx_chars
        self.stats = {"requests": 0, "retrieved": 0, "passthrough": 0, "tokens_saved": 0}
        self.lock = threading.Lock()

    def build_messages(self, body):
        """rewrite the last user message so it carries retrieved pages instead of everything.

        The question is preserved verbatim: a retrieval layer that paraphrases the question
        changes what the user asked, and any failure then belongs to the layer, not the model.
        """
        msgs = body.get("messages") or []
        if not msgs:
            return msgs, None
        last_user = None
        for m in reversed(msgs):
            if m.get("role") == "user":
                last_user = m
                break
        if last_user is None:
            return msgs, None
        q = last_user.get("content") or ""
        if isinstance(q, list):
            q = " ".join(part.get("text", "") for part in q if isinstance(part, dict))
        hits = self.corpus.search(q, k=self.top_k, min_score=self.min_score)
        if not hits:
            return msgs, None
        ctx_parts, used = [], 0
        for pid, _ in hits:
            page = self.corpus.pages[pid]
            if used + len(page) > self.max_ctx_chars:
                page = page[: max(0, self.max_ctx_chars - used)]
            if not page:
                break
            ctx_parts.append(page)
            used += len(page)
        ctx = "\n\n---\n\n".join(ctx_parts)
        # APPEND, do not rewrite. The user's message stays byte-identical so the model still
        # sees the actual question; the retrieved pages come in their own message just before
        # it. Replacing the message is what produced a trace where the model reasoned about
        # "请只根据上面的资料回答问题：" as though that were the question.
        block = ("[参考资料：从代码库检索到的 %d 段内容，仅作为背景，不要当作问题]\n\n%s"
                 % (len(ctx_parts), ctx))
        out = []
        placed = False
        for m in msgs:
            if m is last_user and not placed:
                out.append({"role": "user", "content": block})
                placed = True
            out.append(m)
        if not placed:
            out.append({"role": "user", "content": block})
        meta = {"pages": [self.corpus.sources[pid] for pid, _ in hits],
                "ctx_chars": used, "query_chars": len(q)}
        return out, meta

    def forward(self, path, body, headers):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.upstream + path, data=data,
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=3600)


class Handler(BaseHTTPRequestHandler):
    proxy: Proxy = None

    def log_message(self, fmt, *a):
        pass

    def _json(self, code, obj):
        raw = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path in ("/health", "/healthz"):
            up = "unknown"
            try:
                with urllib.request.urlopen(self.proxy.upstream + "/health", timeout=5) as r:
                    up = "ok" if r.status == 200 else "status %d" % r.status
            except Exception as e:
                up = "down (%s)" % type(e).__name__
            return self._json(200, {"proxy": "ok", "upstream": up,
                                    "index": self.proxy.corpus.stats(),
                                    "served": self.proxy.stats})
        if u.path == "/index/stats":
            return self._json(200, self.proxy.corpus.stats())
        if u.path == "/index/search":
            q = urllib.parse.parse_qs(u.query).get("q", [""])[0]
            k = int(urllib.parse.parse_qs(u.query).get("k", ["3"])[0])
            hits = self.proxy.corpus.search(q, k=k)
            return self._json(200, {"query": q, "hits": [
                {"page": pid, "score": round(sc, 3),
                 "source": self.proxy.corpus.sources[pid],
                 "preview": self.proxy.corpus.pages[pid][:200]}
                for pid, sc in hits]})
        # everything else: pass through
        try:
            with urllib.request.urlopen(self.proxy.upstream + self.path, timeout=60) as r:
                raw = r.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except urllib.error.HTTPError as e:
            self._json(e.code, {"error": e.read().decode("utf-8", "replace")[:400]})
        except Exception as e:
            self._json(502, {"error": "%s: %s" % (type(e).__name__, str(e)[:200])})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            return self._json(400, {"error": "body is not JSON"})

        stream = bool(body.get("stream"))

        # Identity and retrieval apply to BOTH paths. The first version wrapped them in
        # "if not stream", so every request from a streaming harness -- which is most of them --
        # bypassed both. The model then described itself from the filename alone and answered
        # "DeepSeek OSS 20B", and retrieval never inserted a page, which is why the context
        # stayed at 1% while a normally-behaving client would show more.
        #
        # The rewrite is on the REQUEST, before forwarding. The SSE response is still relayed
        # byte-for-byte, so framing cannot be affected.
        if self.proxy.identity_on:
            try:
                import identity as _ident
                if body.get("messages"):
                    body["messages"] = _ident.inject(body["messages"])
            except Exception:
                pass

        if self.proxy.retrieve_on:
            msgs, meta = self.proxy.build_messages(body)
        else:
            msgs, meta = body.get("messages"), None
        if meta:
            body["messages"] = msgs
            with self.proxy.lock:
                self.proxy.stats["retrieved"] += 1
        else:
            with self.proxy.lock:
                self.proxy.stats["passthrough"] += 1
        with self.proxy.lock:
            self.proxy.stats["requests"] += 1

        if stream:
            try:
                r = self.proxy.forward(self.path, body, self.headers)
                self.send_response(r.status)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                if meta:
                    # a streaming client cannot read a header reliably after the stream starts,
                    # so these are informational only
                    self.send_header("X-Retrieved-Pages", str(len(meta["pages"])))
                self.end_headers()
                while True:
                    chunk = r.read(4096)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except Exception:
                pass
            return

        try:
            r = self.proxy.forward(self.path, body, self.headers)
            data = r.read()
            self.send_response(r.status)
            ct = r.headers.get("Content-Type", "application/json")
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(data)))
            if meta:
                self.send_header("X-Retrieved-Pages", str(len(meta["pages"])))
                self.send_header("X-Retrieved-Chars", str(meta["ctx_chars"]))
            self.end_headers()
            self.wfile.write(data)
        except urllib.error.HTTPError as e:
            self._json(e.code, {"error": e.read().decode("utf-8", "replace")[:400]})
        except Exception as e:
            self._json(502, {"error": "%s: %s" % (type(e).__name__, str(e)[:200])})
        return



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--upstream", default=DEFAULT_UPSTREAM)
    ap.add_argument("--roots", nargs="*", default=DEFAULT_ROOTS)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--min-score", type=float, default=11.0)
    ap.add_argument("--identity", action="store_true",
                    help="prepend the SOD V3.0 identity block (default: off)")
    ap.add_argument("--retrieve", action="store_true",
                    help="inject retrieved pages (default: off)")
    a = ap.parse_args()

    say("=" * 72)
    say("RETRIEVAL PROXY")
    say("=" * 72)
    say("  upstream %s" % a.upstream)
    say("  roots    %s" % a.roots)
    say("  indexing...")
    corpus = Corpus(a.roots).build()
    s = corpus.stats()
    say("  %d pages from %d files (%.1f MB) in %.1f s"
        % (s["pages"], s["files"], s["mb"], s["build_s"]))
    if s["pages"] == 0:
        say("  NOTHING INDEXED -- check the roots")
        return 1

    Handler.proxy = Proxy(a.upstream, corpus, top_k=a.top_k, min_score=a.min_score,
                         identity=a.identity, retrieve=a.retrieve)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    say("")
    say("  mode: identity=%s retrieve=%s"
        % ("on" if a.identity else "OFF", "on" if a.retrieve else "OFF"))
    say("  ready: http://%s:%d/v1" % (a.host, a.port))
    say("  stats: http://%s:%d/health" % (a.host, a.port))
    say("  probe: http://%s:%d/index/search?q=your+query" % (a.host, a.port))
    say("")
    say("  point any OpenAI client at it; retrieval happens inside, transparently.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        say("\n  stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
