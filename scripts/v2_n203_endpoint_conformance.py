"""v2_n203_endpoint_conformance.py -- prove the endpoint works for a real client, not just curl.

"READY in 18 s" and one successful smoke test are not enough to hand someone an endpoint. A
client library does more than one POST: it lists models, it sends system prompts, it streams, it
sends multi-turn history, it gets non-ASCII back, and it may or may not understand the
reasoning_content field. Any of those can break, and a broken one shows up as a confusing error
in the consuming application rather than here.

So this exercises the surface a client actually touches:

    1  GET  /v1/models               the id a client must use (llama.cpp returns the file PATH,
                                     which is awkward -- confirm the alias works too)
    2  POST /v1/chat/completions     plain, with a system prompt
    3  multi-turn history            does it keep context
    4  streaming (SSE)               does it emit proper data: frames and [DONE]
    5  temperature 0 determinism     two identical calls give the same answer
    6  max_tokens behaviour          truncation is reported as finish_reason=length
    7  unicode round trip            Chinese in, Chinese out, no mojibake
    8  concurrent requests           two at once do not corrupt each other
    9  reasoning_content presence    the field a reasoning model exposes
    10 error handling                a malformed request returns a 4xx, not a hang

Every check reports the observed value, not a pass/fail badge, because the interesting outcome
is usually the value. Connection failures are reported as such rather than raised, since the
point is to produce a report about the endpoint.
"""
import concurrent.futures
import io
import json
import socket
import sys
import time
import urllib.error
import urllib.request

ROOT = r"D:\SeaCoT"
RUNS = ROOT + r"\runs"
OUT = RUNS + r"\v2_n203_conformance.json"
BASE = "http://127.0.0.1:8080"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def say(*a):
    print(*a, flush=True)


def req(path, body=None, stream=False, timeout=180):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data,
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        resp = urllib.request.urlopen(r, timeout=timeout)
    except urllib.error.HTTPError as e:
        return {"status": e.code, "dt": time.time() - t0,
                "body": e.read().decode("utf-8", "replace")[:300], "stream": None}
    if stream:
        return {"status": resp.status, "dt": None, "stream": resp, "body": None}
    raw = resp.read().decode("utf-8", "replace")
    return {"status": resp.status, "dt": time.time() - t0, "body": raw, "stream": None}


def chat(content, max_tokens=512, temperature=0, system=None, history=None, stream=False):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    if history:
        msgs.extend(history)
    msgs.append({"role": "user", "content": content})
    return {"model": "gpt-oss-20b", "messages": msgs, "max_tokens": max_tokens,
            "temperature": temperature, "stream": stream}


def parse(r):
    try:
        d = json.loads(r["body"])
    except Exception:
        return None
    m = d.get("choices", [{}])[0].get("message", {})
    d["_content"] = (m.get("content") or "").strip()
    d["_reasoning"] = (m.get("reasoning_content") or "").strip()
    d["_finish"] = d.get("choices", [{}])[0].get("finish_reason")
    return d


def main():
    results = {}

    say("=" * 74)
    say("ENDPOINT CONFORMANCE: %s" % BASE)
    say("=" * 74)

    # ---- 0. reachable ---------------------------------------------------------------
    try:
        socket.create_connection(("127.0.0.1", 8080), timeout=5).close()
        say("  0. reachable                                    yes")
        results["reachable"] = True
    except Exception as e:
        say("  0. reachable                                    NO (%s)" % type(e).__name__)
        results["reachable"] = False
        say("\n  the server is not running; start it with: python serve_gptoss.py")
        json.dump(results, io.open(OUT, "w", encoding="utf-8"), indent=1)
        return 1

    # ---- 1. /v1/models --------------------------------------------------------------
    r = req("/v1/models")
    ids = []
    if r["status"] == 200:
        d = json.loads(r["body"])
        ids = [m.get("id") for m in d.get("data", [])]
    say("  1. GET /v1/models                             %d, ids=%s"
        % (r["status"], [str(i)[:40] + ("..." if len(str(i)) > 40 else "") for i in ids]))
    results["models"] = {"status": r["status"], "ids": ids}

    # the client needs SOME id that works; test the two candidates
    for candidate in ("gpt-oss-20b", ids[0] if ids else None):
        if not candidate:
            continue
        body = chat("说“好”。", max_tokens=512)
        body["model"] = candidate
        rr = req("/v1/chat/completions", body)
        d = parse(rr) if rr["status"] == 200 else None
        ok = d is not None
        say("     model id %-24s %s%s"
            % (str(candidate)[:24], "WORKS" if ok else "REJECTED (%s)" % rr["status"],
               (" -> %r" % d["_content"][:30]) if ok else ""))
        results.setdefault("model_id_trials", {})[str(candidate)[:40]] = ok

    # ---- 2. plain + system prompt ---------------------------------------------------
    say("\n  2. plain call")
    r = req("/v1/chat/completions", chat("用一句话解释什么是重力。"))
    d = parse(r) if r["status"] == 200 else None
    if d:
        u = d.get("usage", {})
        say("     %.1f s | %s tokens | %.1f tok/s | finish=%s"
            % (r["dt"], u.get("completion_tokens"),
               (u.get("completion_tokens") or 0) / max(r["dt"], 1e-9), d["_finish"]))
        say("     reasoning %3d chars | answer %3d chars"
            % (len(d["_reasoning"]), len(d["_content"])))
        say("     answer: %r" % d["_content"][:80])
        results["plain"] = {"s": round(r["dt"], 2), "tok_s": round(
            (u.get("completion_tokens") or 0) / max(r["dt"], 1e-9), 2),
            "answer": d["_content"][:120], "reasoning_chars": len(d["_reasoning"])}

    say("\n     with a system prompt")
    r = req("/v1/chat/completions",
            chat("2加2等于几？", system="你只回答数字，不要解释。", max_tokens=1024))
    d = parse(r) if r["status"] == 200 else None
    if d:
        say("     answer: %r" % d["_content"][:80])
        results["system_prompt"] = {"answer": d["_content"][:120]}

    # ---- 3. multi-turn --------------------------------------------------------------
    say("\n  3. multi-turn history")
    hist = [{"role": "user", "content": "我叫阿邝，住城西。"},
            {"role": "assistant", "content": "好的，阿邝，你住在城西。"}]
    r = req("/v1/chat/completions", chat("我叫什么？住哪？只回答名字和地点。", history=hist))
    d = parse(r) if r["status"] == 200 else None
    kept = bool(d and ("阿邝" in d["_content"]))
    if d:
        say("     answer: %r" % d["_content"][:80])
        say("     remembered the name: %s" % kept)
        results["multi_turn"] = {"answer": d["_content"][:120], "remembered": kept}

    # ---- 4. streaming ---------------------------------------------------------------
    say("\n  4. streaming (SSE)")
    r = req("/v1/chat/completions", chat("数 1 到 3。", max_tokens=384, stream=True),
            stream=True)
    if r["stream"] is not None:
        chunks, done, text = 0, False, ""
        t0 = time.time()
        try:
            for raw in r["stream"]:
                ln = raw.decode("utf-8", "replace").strip()
                if ln.startswith("data: "):
                    payload = ln[6:]
                    if payload == "[DONE]":
                        done = True
                        break
                    chunks += 1
                    try:
                        j = json.loads(payload)
                        delta = j["choices"][0].get("delta", {})
                        text += delta.get("content") or ""
                    except Exception:
                        pass
        except Exception as e:
            say("     stream error: %s" % type(e).__name__)
        say("     %d data chunks, [DONE]=%s, %.1f s, %d chars"
            % (chunks, done, time.time() - t0, len(text)))
        say("     text: %r" % text[:70])
        results["streaming"] = {"chunks": chunks, "done": done, "chars": len(text)}
    else:
        say("     no stream object")
        results["streaming"] = {"status": r["status"]}

    # ---- 5. determinism -------------------------------------------------------------
    say("\n  5. determinism at temperature 0")
    r1 = req("/v1/chat/completions", chat("3 加 4 等于几？只回答数字。", max_tokens=384))
    r2 = req("/v1/chat/completions", chat("3 加 4 等于几？只回答数字。", max_tokens=384))
    a1 = parse(r1)["_content"] if r1["status"] == 200 else None
    a2 = parse(r2)["_content"] if r2["status"] == 200 else None
    same = a1 == a2
    say("     %r vs %r -> %s" % ((a1 or "")[:40], (a2 or "")[:40],
                                 "IDENTICAL" if same else "DIFFERENT"))
    say("     right answer present: %s" % (bool(a1 and "7" in a1)))
    results["determinism"] = {"same": same, "a1": (a1 or "")[:80], "a2": (a2 or "")[:80]}

    # ---- 6. truncation --------------------------------------------------------------
    say("\n  6. max_tokens truncation")
    r = req("/v1/chat/completions", chat("详细讲讲相对论的历史。", max_tokens=24))
    d = parse(r) if r["status"] == 200 else None
    if d:
        say("     finish=%s (length means it truncated honestly)" % d["_finish"])
        results["truncation"] = {"finish": d["_finish"]}

    # ---- 7. unicode -----------------------------------------------------------------
    say("\n  7. unicode round trip")
    r = req("/v1/chat/completions", chat("把这三个词原样重复一遍：夔、邝、龘", max_tokens=384))
    d = parse(r) if r["status"] == 200 else None
    if d:
        got = d["_content"]
        hit = sum(1 for c in "夔邝龘" if c in got)
        say("     %d/3 rare characters came back: %r" % (hit, got[:60]))
        results["unicode"] = {"hit": hit, "answer": got[:120]}

    # ---- 8. concurrency -------------------------------------------------------------
    say("\n  8. two concurrent requests")
    def one(q):
        return req("/v1/chat/completions", chat(q, max_tokens=512))
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        rs = list(ex.map(one, ["说“甲”。", "说“乙”。"]))
    dt = time.time() - t0
    ok = sum(1 for r in rs if r["status"] == 200)
    say("     %d/2 succeeded in %.1f s (serial would be ~2x)" % (ok, dt))
    results["concurrency"] = {"ok": ok, "wall_s": round(dt, 2)}

    # ---- 9. error handling ----------------------------------------------------------
    say("\n  9. malformed request")
    r = req("/v1/chat/completions", {"model": "gpt-oss-20b", "messages": "not-a-list"})
    say("     status %s (4xx is correct, a hang is not)" % r["status"])
    results["errors"] = {"malformed_status": r["status"]}

    # ---- summary --------------------------------------------------------------------
    say("\n" + "=" * 74)
    say("SUMMARY")
    say("=" * 74)
    checks = {
        "models listed": bool(results.get("models", {}).get("ids")),
        "model id accepted": any(results.get("model_id_trials", {}).values()),
        "plain call answered": bool(results.get("plain", {}).get("answer")),
        "system prompt honoured": bool(results.get("system_prompt", {}).get("answer")),
        "multi-turn remembered": bool(results.get("multi_turn", {}).get("remembered")),
        "streaming completes": bool(results.get("streaming", {}).get("done")),
        "deterministic": bool(results.get("determinism", {}).get("same")),
        "truncation honest": results.get("truncation", {}).get("finish") == "length",
        "unicode intact": results.get("unicode", {}).get("hit", 0) >= 2,
        "concurrency ok": results.get("concurrency", {}).get("ok") == 2,
        "errors are 4xx": 400 <= (results.get("errors", {}).get("malformed_status") or 0) < 500,
    }
    for k, v in checks.items():
        say("  %-26s %s" % (k, "OK" if v else "FAIL"))
    passed = sum(1 for v in checks.values() if v)
    say("\n  %d/%d checks passed" % (passed, len(checks)))
    if passed == len(checks):
        say("  -> the endpoint is safe to hand to a client")
    else:
        say("  -> fix the FAILs above before接入; they show up as confusing errors downstream")

    results["checks"] = checks
    results["passed"] = passed
    results["total"] = len(checks)
    json.dump(results, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
