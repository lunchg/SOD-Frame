"""v2_n210_rag_endpoint_test.py -- prove the retrieval endpoint works, end to end, over HTTP.

The proxy is a new moving part between the client and the model, so it can break in ways the
model tests never covered: dropped fields, mangled JSON, a timeout that hangs instead of
erroring, retrieval that silently returns nothing and lets the model answer from air. Each of
those is checked here over real HTTP, not by calling the proxy's internals.

Checks, in the order a client would hit them:

    1  /health                     proxy up, upstream up, index populated
    2  /index/search               a known identifier retrieves the file that defines it
    3  /v1/models                  passthrough of a GET works
    4  /v1/chat/completions        a question that needs the index gets answered
    5  retrieval actually engaged  the X-Retrieved-Pages header is present and > 0
    6  a question with no match    falls back to passthrough instead of an empty context
    7  fields survive             max_tokens and temperature are honoured (finish=length)
    8  error handling              a malformed body returns 4xx promptly
    9  speed                       the retrieved path beats the stuffed path on the same question

Check 2 is the one that would have caught the n207 failure: it asks the index directly for a
needle that exists in exactly one file, so a wrong hit is visible without a model call.

Check 9 is the owner's actual requirement -- for long engineering work the endpoint must be
fast enough to use, and "the same question through the raw model" is the comparison that
matters.
"""
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = r"D:\SeaCoT"
RUNS = ROOT + r"\runs"
OUT = RUNS + r"\v2_n210_rag_endpoint.json"
RAG = "http://127.0.0.1:8090"
RAW = "http://127.0.0.1:8080"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def say(*a):
    print(*a, flush=True)


def get(url, timeout=60):
    t0 = time.time()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return {"status": r.status, "dt": time.time() - t0,
                    "body": r.read().decode("utf-8", "replace")}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "dt": time.time() - t0, "body": ""}
    except Exception as e:
        return {"status": None, "dt": time.time() - t0,
                "body": "", "error": type(e).__name__}


def post(base, path, body, timeout=1800):
    data = json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            return {"status": r.status, "dt": time.time() - t0, "body": raw,
                    "headers": dict(r.headers)}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "dt": time.time() - t0,
                "body": e.read().decode("utf-8", "replace")[:300], "headers": {}}
    except Exception as e:
        return {"status": None, "dt": time.time() - t0, "body": "",
                "error": type(e).__name__}


def main():
    checks = {}
    say("=" * 78)
    say("RETRIEVAL ENDPOINT, END TO END")
    say("=" * 78)

    # ---- 1. health ---------------------------------------------------------------
    r = get(RAG + "/health")
    ok = r["status"] == 200
    h = json.loads(r["body"]) if ok else {}
    say("\n1. /health                    %s | upstream=%s | %s pages"
        % (r["status"], h.get("upstream"), (h.get("index") or {}).get("pages")))
    checks["health"] = bool(ok and h.get("upstream") == "ok"
                            and (h.get("index") or {}).get("pages", 0) > 0)

    # ---- 2. the index finds a known identifier -----------------------------------
    # serve_rag.py is a file we just wrote; its distinctive class name lives only there
    probe = "urllib.parse.urlparse self.proxy.corpus"
    r = get(RAG + "/index/search?q=" + urllib.parse.quote("Corpus bigram exact index search"))
    found = []
    if r["status"] == 200:
        found = [h2["source"] for h2 in json.loads(r["body"])["hits"]]
    hit_serve_rag = any("serve_rag" in s for s in found)
    say("2. /index/search              %s | top sources: %s"
        % (r["status"], [s.split("\\")[-1] for s in found]))
    say("   retrieved serve_rag.py:     %s" % hit_serve_rag)
    checks["index_search"] = hit_serve_rag

    # ---- 3. GET passthrough ------------------------------------------------------
    r = get(RAG + "/v1/models")
    say("3. GET /v1/models             %s" % r["status"])
    checks["models_passthrough"] = r["status"] == 200

    # ---- 4/5. a question that needs the index ------------------------------------
    q = "在 serve_rag.py 里，Corpus 类用什么建立 bigram 索引？简要回答。"
    body = {"model": "gpt-oss-20b", "messages": [{"role": "user", "content": q}],
            "max_tokens": 512, "temperature": 0}
    say("\n4. POST /v1/chat/completions  (a question about this codebase)")
    r = post(RAG, "/v1/chat/completions", body)
    d = {}
    if r["status"] == 200:
        try:
            d = json.loads(r["body"])
        except Exception:
            d = {}
    pages = r.get("headers", {}).get("X-Retrieved-Pages")
    chars = r.get("headers", {}).get("X-Retrieved-Chars")
    u = d.get("usage", {})
    msg = (d.get("choices") or [{}])[0].get("message", {})
    ans = (msg.get("content") or "").strip()
    reason = (msg.get("reasoning_content") or "").strip()
    say("   %s | %.1f s | prompt %s tok | pages %s (%s chars) | %.1f tok/s"
        % (r["status"], r["dt"], u.get("prompt_tokens"), pages, chars,
           (u.get("completion_tokens") or 0) / max(r["dt"], 1e-9)))
    say("   answer: %r" % (ans[:110] or "(empty)") if ans else "   answer: (empty)")
    checks["rag_answered"] = r["status"] == 200 and bool(ans or reason)
    checks["retrieval_engaged"] = pages is not None and int(pages or 0) > 0

    # ---- 6. a question with nothing to retrieve ----------------------------------
    say("\n6. a question with no match in the index")
    body2 = {"model": "gpt-oss-20b",
             "messages": [{"role": "user", "content": "1+1 等于几？只回答数字。"}],
             "max_tokens": 384, "temperature": 0}
    r2 = post(RAG, "/v1/chat/completions", body2)
    pages2 = r2.get("headers", {}).get("X-Retrieved-Pages")
    d2 = json.loads(r2["body"]) if r2["status"] == 200 else {}
    m2 = (d2.get("choices") or [{}])[0].get("message", {})
    say("   %s | pages header %s | answer %r"
        % (r2["status"], pages2, ((m2.get("content") or "").strip()[:40] or "(empty)")))
    checks["fallback_passthrough"] = r2["status"] == 200 and (pages2 is None or int(pages2 or 0) == 0)

    # ---- 7. fields survive -------------------------------------------------------
    say("\n7. max_tokens honoured")
    body3 = {"model": "gpt-oss-20b",
             "messages": [{"role": "user", "content": "详细讲讲 Python 的 GIL。"}],
             "max_tokens": 16, "temperature": 0}
    r3 = post(RAG, "/v1/chat/completions", body3)
    d3 = json.loads(r3["body"]) if r3["status"] == 200 else {}
    fin = (d3.get("choices") or [{}])[0].get("finish_reason")
    say("   finish_reason=%s (length means max_tokens was honoured)" % fin)
    checks["fields_survive"] = fin == "length"

    # ---- 8. malformed body -------------------------------------------------------
    say("\n8. malformed body")
    req = urllib.request.Request(RAG + "/v1/chat/completions", data=b"not json",
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=30) as rr:
            code = rr.status
    except urllib.error.HTTPError as e:
        code = e.code
    except Exception:
        code = None
    dt = time.time() - t0
    say("   status %s in %.2f s (4xx fast, not a hang)" % (code, dt))
    checks["errors_4xx"] = code == 400 and dt < 5

    # ---- 9. speed against the raw model ------------------------------------------
    say("\n9. the same question, raw model vs retrieval endpoint")
    # Build the stuffed context from MANY files, the way "answer this question about my
    # codebase" actually looks. The first version used a single file capped at 60k chars and
    # the file happened to be 14k, i.e. 3900 tokens, where retrieval has nothing to save.
    import glob as _glob
    _files = sorted(_glob.glob(os.path.join(ROOT, "scripts", "v2_n*.py")))[:40]
    _parts, _total = [], 0
    for _f in _files:
        try:
            _t = io.open(_f, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        _parts.append(_t)
        _total += len(_t)
        if _total > 120000:
            break
    long_ctx = "\n\n".join(_parts)
    say("   (stuffed context: %d files, %d chars)" % (len(_parts), len(long_ctx)))
    if long_ctx:
        body_raw = {"model": "gpt-oss-20b",
                    "messages": [{"role": "user",
                                  "content": "资料：\n" + long_ctx + "\n\n问题：" + q}],
                    "max_tokens": 512, "temperature": 0}
        say("   raw model with %d chars stuffed..." % len(long_ctx))
        rr = post(RAW, "/v1/chat/completions", body_raw)
        dr = json.loads(rr["body"]) if rr["status"] == 200 else {}
        ur_ = dr.get("usage", {})
        say("     %s | %.1f s | prompt %s tok | %.2f tok/s"
            % (rr["status"], rr["dt"], ur_.get("prompt_tokens"),
               (ur_.get("completion_tokens") or 0) / max(rr["dt"], 1e-9)))
        body_rag = {"model": "gpt-oss-20b",
                    "messages": [{"role": "user", "content": q}],
                    "max_tokens": 512, "temperature": 0}
        rg = post(RAG, "/v1/chat/completions", body_rag)
        dg = json.loads(rg["body"]) if rg["status"] == 200 else {}
        ug = dg.get("usage", {})
        say("     rag  | %s | %.1f s | prompt %s tok | %.2f tok/s"
            % (rg["status"], rg["dt"], ug.get("prompt_tokens"),
               (ug.get("completion_tokens") or 0) / max(rg["dt"], 1e-9)))
        speedup = rr["dt"] / max(rg["dt"], 1e-9)
        say("     speedup %.1fx, prompt tokens %s -> %s"
            % (speedup, ur_.get("prompt_tokens"), ug.get("prompt_tokens")))
        checks["faster_than_stuffing"] = speedup > 1.5
        checks["_speedup"] = round(speedup, 2)
    else:
        checks["faster_than_stuffing"] = None
        say("   could not build a long context for the comparison")

    # ---- summary -----------------------------------------------------------------
    say("\n" + "=" * 78)
    say("SUMMARY")
    say("=" * 78)
    for k, v in checks.items():
        if k.startswith("_"):
            continue
        say("  %-24s %s" % (k, "OK" if v else ("skip" if v is None else "FAIL")))
    scored = [(k, v) for k, v in checks.items() if not k.startswith("_")]
    passed = sum(1 for _, v in scored if v)
    total = sum(1 for _, v in scored if v is not None)
    say("\n  %d/%d passed" % (passed, total))
    ok_all = passed == total and total > 0
    say("  -> %s" % ("the retrieval endpoint is ready to use"
                     if ok_all else "fix the FAILs before using it"))

    json.dump({"checks": checks, "passed": passed, "total": total,
               "rag_url": RAG + "/v1", "raw_url": RAW + "/v1"},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)
    return 0 if ok_all else 1


if __name__ == "__main__":
    import urllib.parse
    sys.exit(main())
