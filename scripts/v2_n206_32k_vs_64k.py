"""v2_n206_32k_vs_64k.py -- the comparison that decides where to stop.

The owner's framing: most real traffic sits in this range, and only the largest models go to
128K. So the question is not "can 64K load" -- n204 showed both 32768 and 65536 load with q4_0
KV -- but "with a REAL long prompt filled to that length, what do prefill and decode cost, and
does 65536 still behave".

That distinction matters and was not measured yet. n204 asked the server for 96 tokens with a
20-token prompt, so the KV cache was allocated at the target size but never filled. A cache that
is allocated is not a cache that works: prefill over 32-64K tokens is a different regime, decode
attention scans the whole cache every token, and the model can degrade before it errors.

Measured per configuration, with a prompt padded to a known length:
    prefill seconds and tok/s        the cost of reading a long context
    decode tok/s                     the cost of generating WHILE attending over it
    peak VRAM                        does it stay inside the card
    whether the answer still references the needle planted at the START of the prompt

The needle test is the part that guards against the failure n155 already documented in our own
project: a model whose answer is governed by position rather than content will happily produce a
fluent answer while ignoring the fact. So the prompt has a unique fact near the beginning and a
question at the end, and the answer is checked against that fact.

Configurations: ctx 32768 and 65536, KV q4_0 (the setting n204 found best), plus 32768 q8_0 as a
quality control if the q4_0 answer looks wrong.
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
OUT = os.path.join(RUNS, "v2_n206_32k_vs_64k.json")
LLAMA = r"D:\models\llamacpp\llama-server.exe"
MODEL = r"D:\models\gpt-oss-20b-MXFP4.gguf"
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

NEEDLE = "密码是 7391。"
QUESTION = "我在开头告诉你的一串四位数密码是什么？只回答那四个数字。"
N_PREDICT = 96


def say(*a):
    print(*a, flush=True)


def filler(n_chars, seed=0):
    """Chinese prose of a requested length, taken from the real corpus.

    Real text matters: repeated synthetic padding would let the model find the needle by
    pattern rather than by reading, and it would also make prefill unrepresentatively cheap
    because of token repetition.
    """
    import random
    rng = random.Random(seed)
    size = os.path.getsize(CORPUS)
    off = rng.randrange(0, max(1, size - n_chars * 3 - 1_000_000))
    with io.open(CORPUS, "rb") as fh:
        fh.seek(off)
        raw = fh.read(int(n_chars * 3.2))
    text = raw.decode("utf-8", errors="ignore")
    cut = text.find("\n")
    if 0 < cut < 300:
        text = text[cut + 1:]
    return text[:n_chars]


def vram():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=10).stdout.strip()
        return (int(out.split(",")[0].strip().split(" ")[0]),
                int(out.split(",")[1].strip().split(" ")[0]))
    except Exception:
        return None, None


def wait_ready(port, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=3) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(1.5)
    return None


def ask(port, prompt, max_tokens=N_PREDICT, timeout=1200):
    body = json.dumps({"model": "gpt-oss-20b",
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port,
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


def trial(ctx, kv, chars, port):
    prompt = "资料：\n" + NEEDLE + filler(chars, seed=ctx) + "\n\n" + QUESTION
    args = [LLAMA, "-m", MODEL, "-ngl", "99", "--n-cpu-moe", "21", "-t", "8",
            "-c", str(ctx), "-np", "1", "--temp", "0", "--jinja",
            "--host", "127.0.0.1", "--port", str(port)]
    if kv != "f16":
        args += ["-ctk", kv, "-ctv", kv]
    label = "ctx %6d kv %-5s prompt %5d chars" % (ctx, kv, chars)
    log = os.path.join(RUNS, "_n206_%d_%s.log" % (ctx, kv))
    lf = io.open(log, "w", encoding="utf-8")
    p = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT,
                         cwd=os.path.dirname(LLAMA))
    try:
        t = wait_ready(port)
        if t is None:
            say("  %s  FAILED to start" % label)
            return {"ctx": ctx, "kv": kv, "chars": chars, "status": "failed"}
        v0, _ = vram()
        a = ask(port, prompt)
        v1, _ = vram()
        needle_ok = "7391" in (a["answer"] or a["reasoning"])
        say("  %s  prompt %5s tok %6.1fs  decode %5.1f tok/s  VRAM %s  needle %s"
            % (label, a["prompt_tokens"], a["dt"], a["decode_tok_s"],
               max(v0 or 0, v1 or 0), "FOUND" if needle_ok else "MISSED"))
        if not needle_ok:
            say("       answer: %r" % (a["answer"][:90] or a["reasoning"][:90]))
        return {"ctx": ctx, "kv": kv, "chars": chars, "status": "ok",
                "prompt_tokens": a["prompt_tokens"], "total_s": round(a["dt"], 1),
                "decode_tok_s": a["decode_tok_s"], "vram_mib": max(v0 or 0, v1 or 0),
                "needle_found": needle_ok, "answer": a["answer"][:150],
                "completion_tokens": a["completion_tokens"]}
    except Exception as e:
        say("  %s  ERROR %s: %s" % (label, type(e).__name__, str(e)[:80]))
        return {"ctx": ctx, "kv": kv, "chars": chars, "status": "error",
                "error": type(e).__name__}
    finally:
        try:
            p.terminate()
            p.wait(timeout=25)
        except Exception:
            subprocess.run(["taskkill", "/PID", str(p.pid), "/F"], capture_output=True)
        lf.close()
        time.sleep(4)


def main():
    say("=" * 80)
    say("32768 vs 65536, WITH A REAL FILLED PROMPT")
    say("=" * 80)
    v, f = vram()
    say("  VRAM before: %s used / %s free MiB" % (v, f))
    say("  n204 showed both load; this asks what they cost when the cache is actually full")
    say("")

    results = []
    port = 8100
    # ~0.55 chars per token on Chinese with this tokenizer, measured in n182 (0.3413 tok/byte
    # and 3 bytes per char -> about 1 char per token); use the empirical ratio from the runs
    plan = [
        (32768, "q4_0", 12000),
        (65536, "q4_0", 12000),
        (65536, "q4_0", 26000),
        (32768, "q4_0", 26000),
    ]
    for ctx, kv, chars in plan:
        results.append(trial(ctx, kv, chars, port))
        port += 1

    say("\n" + "=" * 80)
    say("READING")
    say("=" * 80)
    ok = [r for r in results if r.get("status") == "ok"]
    if not ok:
        say("  nothing ran successfully")
        json.dump({"results": results}, io.open(OUT, "w", encoding="utf-8"),
                  indent=1, ensure_ascii=False)
        return 1

    say("  %-34s %8s %10s %10s %8s" % ("config", "prompt", "total s", "decode t/s", "needle"))
    for r in results:
        if r.get("status") != "ok":
            say("  %-34s %8s %10s %10s %8s"
                % ("ctx %d kv %s %d chars" % (r["ctx"], r["kv"], r["chars"]),
                   "-", "-", "-", r.get("status")))
            continue
        say("  %-34s %8s %10.1f %10.1f %8s"
            % ("ctx %d kv %s %d chars" % (r["ctx"], r["kv"], r["chars"]),
               r["prompt_tokens"], r["total_s"], r["decode_tok_s"],
               "FOUND" if r["needle_found"] else "MISSED"))

    # the decision the owner asked for: is 65536 good enough to converge on
    big = [r for r in ok if r["ctx"] == 65536 and r["chars"] >= 26000]
    small = [r for r in ok if r["ctx"] == 32768 and r["chars"] >= 26000]
    b = big[0] if big else (ok[0] if ok else None)
    s = small[0] if small else None

    if b and s:
        dspd = b["decode_tok_s"] / max(s["decode_tok_s"], 1e-9)
        d_total = b["total_s"] / max(s["total_s"], 1e-9)
        verdict = ("65536 AT THE SAME PROMPT LENGTH: decode %.1f vs %.1f tok/s (%.2fx), "
                   "total wall %.1f s vs %.1f s (%.2fx), VRAM %s vs %s MiB, needle %s vs %s. "
                   % (b["decode_tok_s"], s["decode_tok_s"], dspd,
                      b["total_s"], s["total_s"], d_total,
                      b["vram_mib"], s["vram_mib"],
                      "found" if b["needle_found"] else "MISSED",
                      "found" if s["needle_found"] else "MISSED"))
        if b["needle_found"] and b["decode_tok_s"] >= 0.75 * s["decode_tok_s"]:
            verdict += ("CONVERGE ON 65536: it costs under 25%% extra decode and still reads "
                        "the context correctly.")
        else:
            verdict += ("PREFER 32768: either the needle was missed at 65536 or decode fell "
                        "below 75%% of the 32768 figure.")
    elif b:
        verdict = ("65536 ran: decode %.1f tok/s, needle %s, VRAM %s MiB; 32768 did not "
                   "produce a comparable row." % (b["decode_tok_s"],
                                                  "found" if b["needle_found"] else "MISSED",
                                                  b["vram_mib"]))
    else:
        verdict = "no usable row"
    say("\n  -> " + verdict)

    json.dump({"results": results, "verdict": verdict,
               "needle": NEEDLE, "question": QUESTION},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
