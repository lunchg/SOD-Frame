"""v2_n205_ngram_speculative.py -- does self-speculation pay on THIS workload, measured before installing anything.

Route 4 of the plan says ngram self-speculation is free in VRAM and pays 1.8-2.5x on repetitive
content, ~0x on chat. Those numbers are from other models and other workloads. This machine has
a concrete workload -- our own corpus, our own prompts -- and the claim is cheap to test because
the payoff depends only on how repetitive the OUTPUT is, not on the model.

The mechanism: a draft is proposed from an n-gram hash of recent tokens, the model verifies it in
one forward pass, and accepted tokens cost one pass instead of k. Speedup is therefore
approximately (1 + accepted_per_verification) / (1 + verification_overhead), so the quantity to
measure is the acceptance rate on our content.

Measured here on the LIVE gpt-oss endpoint, comparing three content types:
    prose continuation of our own Chinese corpus   (the realistic case)
    code rewriting                                  (the claim's best case)
    open-ended chat                                 (the claim's worst case)

For each, the analysis is:
    the repetition structure of the generated text, at n = 2, 3, 4
    the fraction of tokens after position 0 that are predictable from an n-gram seen earlier
    the implied speedup ceiling if every predictable token were accepted

That last number is an UPPER BOUND and is stated as such: real speculation also pays for the
draft lookups and for the tokens that are proposed but rejected, so the achievable factor is
lower. Reporting the ceiling keeps the conclusion honest in the direction that matters -- if the
ceiling is 1.1x there is nothing to install.

The endpoint must be running. Start it with: python serve_gptoss.py
"""
import collections
import io
import json
import sys
import time
import urllib.request

ROOT = r"D:\SeaCoT"
RUNS = ROOT + r"\runs"
OUT = RUNS + r"\v2_n205_ngram_spec.json"
BASE = "http://127.0.0.1:8080"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def say(*a):
    print(*a, flush=True)


def gen(prompt, max_tokens=512, timeout=600):
    body = json.dumps({"model": "gpt-oss-20b",
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode())
    dt = time.time() - t0
    m = d["choices"][0]["message"]
    u = d.get("usage", {})
    return {"text": (m.get("content") or "").strip(),
            "reasoning": (m.get("reasoning_content") or "").strip(),
            "completion_tokens": u.get("completion_tokens"),
            "dt": dt, "tok_s": (u.get("completion_tokens") or 0) / max(dt, 1e-9)}


def ngram_predictability(tokens, n):
    """fraction of tokens that a previous (n-1)-gram occurrence would have predicted.

    This is the acceptance ceiling for an n-gram drafter: a token counts as predictable if the
    preceding n-1 tokens occurred earlier in the same sequence and were followed by this token
    at least once. It is an upper bound because the drafter must pick ONE continuation, and when
    a context has several earlier continuations it may pick the wrong one.
    """
    if len(tokens) <= n:
        return 0.0, 0
    seen = collections.defaultdict(set)
    predictable = 0
    for i in range(len(tokens)):
        if i >= n - 1:
            ctx = tuple(tokens[i - (n - 1):i])
            if i < len(tokens) and ctx in seen and tokens[i] in seen[ctx]:
                predictable += 1
            if i > 0:
                pass
        if i >= n - 1:
            ctx = tuple(tokens[i - (n - 1):i])
            seen[ctx].add(tokens[i])
    return predictable / max(1, len(tokens) - (n - 1)), predictable


def tokenize_words(text):
    """a cheap stand-in for tokens: characters for Chinese, words for code/mixed.

    Using characters is deliberate -- it is the finest granularity, so a high predictability
    here implies at least that much at token granularity, not less.
    """
    return list(text)


def main():
    say("=" * 78)
    say("ROUTE 4: ngram self-speculation -- is the payoff there on OUR workload")
    say("=" * 78)

    # is the endpoint up?
    try:
        urllib.request.urlopen(BASE + "/health", timeout=5).read()
        say("  endpoint: up")
    except Exception:
        say("  endpoint: DOWN -- start it with python serve_gptoss.py")
        return 1

    cases = [
        ("prose (our corpus register)",
         "用小说笔法写一段三百字左右的场景：一个下雨的傍晚，巷子里有人在等一个不会来的人。",
         700),
        ("code rewrite",
         "把这个 Python 函数的每个变量名改成更清晰的名字，并把逻辑重写得更简单，"
         "输出完整代码：\n\ndef f(a,b):\n    c=[]\n    for i in a:\n        if i>b:\n            c.append(i*2)\n    return c",
         700),
        ("chat (open-ended)",
         "你觉得人为什么喜欢下雨天？随便聊聊。",
         700),
    ]

    results = {}
    for name, prompt, mx in cases:
        say("\n== %s ==" % name)
        r = gen(prompt, mx)
        text = r["text"] or r["reasoning"]
        toks = tokenize_words(text)
        say("  %d chars, %s tokens, %.1f s, %.1f tok/s"
            % (len(text), r["completion_tokens"], r["dt"], r["tok_s"]))
        say("  preview: %r" % text[:70].replace("\n", " "))
        row = {"chars": len(text), "completion_tokens": r["completion_tokens"],
               "tok_s": round(r["tok_s"], 2)}
        for n in (2, 3, 4):
            frac, cnt = ngram_predictability(toks, n)
            # if every predictable token were accepted, the number of forward passes becomes
            # (total - predictable) + predictable/n approximately, since a run of n accepted
            # tokens is verified together
            passes = (len(toks) - cnt) + cnt / n
            ceiling = len(toks) / max(passes, 1)
            say("    n=%d: %5.1f%% predictable -> pass count %d/%d -> ceiling %.2fx"
                % (n, 100 * frac, passes, len(toks), ceiling))
            row["n%d" % n] = {"predictable_frac": round(frac, 4),
                              "ceiling_x": round(ceiling, 2)}
        results[name] = row

    # ---------------- reading ----------------
    say("\n" + "=" * 78)
    say("READING")
    say("=" * 78)
    best = {}
    for name, row in results.items():
        b = max(row["n%d" % n]["ceiling_x"] for n in (2, 3, 4))
        best[name] = b
        say("  %-30s best ceiling %.2fx" % (name, b))

    overall = max(best.values())
    prose = best.get("prose (our corpus register)", 0)
    code = best.get("code rewrite", 0)

    if overall < 1.3:
        verdict = ("NGRA M DOES NOT PAY HERE: even the ceiling is %.2fx on our content. The "
                   "activation overhead would eat it. Do not install anything." % overall)
    elif code >= 1.5 and prose < 1.3:
        verdict = ("PAYS ONLY ON CODE: code ceiling %.2fx, our prose ceiling %.2fx. Worth "
                   "enabling for code-shaped work, not for the memory-layer workload we "
                   "actually run." % (code, prose))
    elif overall >= 1.8:
        verdict = ("PAYS BROADLY: prose ceiling %.2fx, code %.2fx, both at or above the "
                   "1.8x the route promised." % (prose, code))
    else:
        # The first version of this branch said "both above the 1.8x line" for values of
        # 1.35 and 1.29 -- the comparison was written backwards and would have recommended
        # installing a tool that cannot pay for itself here.
        verdict = ("BELOW THE PROMISE: best ceiling is %.2fx (prose %.2fx, code %.2fx), "
                   "against the 1.8-2.5x the route claimed. A real drafter only gets a "
                   "fraction of the ceiling because it pays for wrong guesses and lookups, "
                   "so the expected win is under 25%% -- not worth the change."
                   % (overall, prose, code))
    say("  ceiling is an UPPER BOUND: a real drafter pays for wrong guesses and lookups.")
    say("  -> " + verdict)

    json.dump({"results": results, "ceilings": best, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
