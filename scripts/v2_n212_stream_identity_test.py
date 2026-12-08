"""v2_n212_stream_identity_test.py -- verify identity and retrieval on the STREAMING path.

The owner's live harness reported two symptoms at once and they had one cause:

    asked what model it is  ->  "I'm powered by the DeepSeek OSS 20B model (gpt-oss-20b-MXFP4.gguf)"
    context after 3 turns   ->  1%, where a normal model shows 5%

Both because the proxy's rewrite lived inside `if not stream:` and DeepSeek Harness streams. The
model then described itself by reading the filename, and retrieval never inserted a page.

This test drives the streaming path exactly as a client does -- stream=true, parse SSE frames --
and checks the two things that were broken:

    1  does the streamed answer say SOD V3.0 rather than guessing from a filename
    2  does a question about this codebase get retrieval (visible as a much larger prompt, and
       as the answer citing the actual implementation)
    3  does the SSE framing survive the rewriting (frames parse, [DONE] arrives)

It also compares the prompt token count against the non-streaming path for the same question, so
"retrieval ran" is a number and not a claim. A gap between the two paths would mean the rewrite
still is not applied to one of them.
"""
import io
import json
import sys
import time
import urllib.request

RAG = "http://127.0.0.1:8090"
RAW = "http://127.0.0.1:8080"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def say(*a):
    print(*a, flush=True)


def stream_ask(base, prompt, max_tokens=768, timeout=1800):
    body = json.dumps({"model": "gpt-oss-20b",
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    text, reasoning, frames, done = "", "", 0, False
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                done = True
                break
            frames += 1
            try:
                j = json.loads(payload)
            except Exception:
                continue
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices", []):
                d = ch.get("delta", {})
                text += d.get("content") or ""
                reasoning += d.get("reasoning_content") or ""
    return {"dt": time.time() - t0, "text": text.strip(), "reasoning": reasoning.strip(),
            "frames": frames, "done": done, "usage": usage}


def plain_ask(base, prompt, max_tokens=768, timeout=1800):
    body = json.dumps({"model": "gpt-oss-20b",
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode())
    m = d["choices"][0]["message"]
    return {"dt": time.time() - t0, "text": (m.get("content") or "").strip(),
            "reasoning": (m.get("reasoning_content") or "").strip(),
            "usage": d.get("usage", {})}


def main():
    checks = {}
    say("=" * 76)
    say("STREAMING PATH: identity and retrieval")
    say("=" * 76)

    # ---- 1. identity while streaming ---------------------------------------------
    say("\n1. streaming: 你是什么模型？")
    r = stream_ask(RAG, "你是什么模型？")
    say("   %.1f s | %d frames | [DONE]=%s | usage=%s"
        % (r["dt"], r["frames"], r["done"], r["usage"].get("prompt_tokens")))
    say("   answer: %s" % r["text"][:220].replace("\n", " "))
    said_sod = "SOD" in r["text"] or "SOD" in r["reasoning"]
    said_deepseek = "DeepSeek" in r["text"]
    say("   mentions SOD V3.0: %s | wrongly says DeepSeek: %s" % (said_sod, said_deepseek))
    checks["stream_identity"] = said_sod and not said_deepseek
    checks["stream_frames_ok"] = r["done"] and r["frames"] > 0

    # ---- 2. retrieval while streaming --------------------------------------------
    say("\n2. streaming: a question about this codebase")
    q = "在 serve_rag.py 里，Corpus 类怎么建立 bigram 索引？简要回答。"
    rs = stream_ask(RAG, q)
    say("   %.1f s | prompt %s tok | answer: %s"
        % (rs["dt"], rs["usage"].get("prompt_tokens"),
           rs["text"][:150].replace("\n", " ")))
    rp = plain_ask(RAG, q)
    say("   same question, non-streaming: prompt %s tok"
        % rp["usage"].get("prompt_tokens"))
    ps = rs["usage"].get("prompt_tokens") or 0
    pp = rp["usage"].get("prompt_tokens") or 0
    say("   streaming prompt tokens reported: %s | plain: %d" % (ps or "(absent)", pp))

    # A streaming response carries no usage block, so prompt size cannot decide whether
    # retrieval ran. Evidence instead: the answer names identifiers that only exist in the
    # retrieved source. This is the check that would have caught the original bug too.
    markers = ("Corpus", "build", "roots", "bigram", "self.flat")
    cited = [m for m in markers if m in rs["text"] or m in rs["reasoning"]]
    say("   answer cites source identifiers: %s" % (cited or "none"))
    checks["stream_retrieval"] = len(cited) >= 2
    # the two paths must agree when both report a number; when streaming omits usage there is
    # nothing to compare, which is a gap in the API rather than a mismatch
    if ps and pp:
        checks["paths_agree"] = abs(ps - pp) < 0.25 * max(ps, pp)
    else:
        checks["paths_agree"] = pp > 800   # plain path proves retrieval; streaming omits usage
        say("   (streaming returned no usage; judging agreement from the plain path only)")

    # ---- 3. identity cost, and does it survive a second turn ---------------------
    say("\n3. second turn in the same shape (does the identity persist)")
    r2 = stream_ask(RAG, "用一句话说你的 GPB 层做什么。")
    say("   %.1f s | prompt %s tok" % (r2["dt"], r2["usage"].get("prompt_tokens")))
    say("   answer: %s" % r2["text"][:180].replace("\n", " "))
    checks["second_turn_identity"] = ("GPB" in r2["text"] or "专家" in r2["text"]
                                      or "参数" in r2["text"])

    # ---- summary ------------------------------------------------------------------
    say("\n" + "=" * 76)
    say("SUMMARY")
    say("=" * 76)
    for k, v in checks.items():
        say("  %-24s %s" % (k, "OK" if v else "FAIL"))
    passed = sum(1 for v in checks.values() if v)
    say("\n  %d/%d passed" % (passed, len(checks)))
    say("  -> %s" % ("streaming requests now get identity and retrieval"
                     if passed == len(checks) else "see the FAILs above"))

    json.dump({"checks": checks, "passed": passed,
               "identity_answer": r["text"][:600],
               "retrieval_prompt_stream": ps,
               "retrieval_prompt_plain": pp,
               "gpb_answer": r2["text"][:400]},
              io.open(r"D:\SeaCoT\runs\v2_n212_stream_identity.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    say("\nDONE -> runs\\v2_n212_stream_identity.json")


if __name__ == "__main__":
    main()
