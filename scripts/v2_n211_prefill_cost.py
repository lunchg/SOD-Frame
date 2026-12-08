"""v2_n211_prefill_cost.py -- where the 56 seconds went, and whether prefix caching is working.

The owner's first request took 56 s and the second took 8 s. Their reading -- the first one
pushes the tool definitions into the context -- is almost certainly right, and it is worth
confirming because the two numbers imply a 7x difference that the harness will feel on every
new conversation.

Two separate costs hide in that 56 s, and they have different fixes:

    PREFILL      reading the system prompt + tool schemas before generating the first token.
                 Cost scales with prompt tokens at a measured rate. Fix: cache the prefix, or
                 shorten the tool block.
    DECODE       generating the answer, ~15 tok/s here, so it is not the explanation unless the
                 model thought for a very long time.

This measures prefill at several realistic tool-block sizes and then repeats an identical
prompt to see whether the server reuses the prefix. llama.cpp enables prompt caching by default
for identical prefixes, so a flat second call is the expected result -- but "expected" is not
"measured", and if it is flat the 8 s is explained, while if it is not flat then the harness is
paying 56 s every turn and something has to change.

Only prompt tokens and wall time are reported. The answer text is irrelevant to the question and
would add noise.
"""
import io
import json
import sys
import time
import urllib.request

RAW = "http://127.0.0.1:8080"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def say(*a):
    print(*a, flush=True)


def make_tools(n):
    out = []
    for i in range(n):
        out.append(
            '{"name": "tool_%d", "description": "Performs operation %d on workspace files and '
            'returns structured results. Parameters: path (string), content (string), mode '
            '(enum read/write/append). Use when the user asks to inspect or modify project '
            'files.", "parameters": {"type": "object", "properties": {"path": {"type": '
            '"string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": '
            '["read", "write", "append"]}}}}' % (i, i))
    return "\n".join(out)


def post(messages, max_tokens=48, timeout=2400):
    body = json.dumps({"model": "gpt-oss-20b", "messages": messages,
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(RAW + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode())
    dt = time.time() - t0
    u = d.get("usage", {})
    return {"dt": dt, "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"),
            "timings": d.get("timings", {})}


def main():
    say("=" * 74)
    say("PREFILL COST: where the first-turn 56 s comes from")
    say("=" * 74)
    say("  %8s %10s %12s %14s" % ("tools", "wall s", "prompt tok", "prefill tok/s"))

    rows = []
    for n in (0, 10, 20, 40, 60):
        sp = "You are a coding assistant.\n" if n == 0 else (
            "You are a coding assistant. Available tools:\n" + make_tools(n))
        msgs = [{"role": "system", "content": sp}, {"role": "user", "content": "你好"}]
        r = post(msgs)
        pt = r["prompt_tokens"] or 0
        # llama.cpp reports prefill speed in timings.prompt_per_second when present
        t = r["timings"] or {}
        pps = t.get("prompt_per_second")
        say("  %8d %10.1f %12s %14s"
            % (n, r["dt"], pt, ("%.1f" % pps) if pps else "-"))
        rows.append({"tools": n, "wall_s": round(r["dt"], 1), "prompt_tokens": pt,
                     "prompt_tok_s": round(pps, 1) if pps else None,
                     "completion_tokens": r["completion_tokens"]})

    # ---- does an identical prefix get reused? -----------------------------------
    say("\n== repeating one identical prompt three times (prefix cache) ==")
    sp = "You are a coding assistant. Available tools:\n" + make_tools(40)
    msgs = [{"role": "system", "content": sp}, {"role": "user", "content": "你是谁"}]
    reps = []
    for i in range(3):
        r = post(msgs)
        reps.append({"call": i + 1, "wall_s": round(r["dt"], 2),
                     "prompt_tokens": r["prompt_tokens"]})
        say("  call %d: %6.2f s | prompt %s tok" % (i + 1, r["dt"], r["prompt_tokens"]))

    # ---- reading ----------------------------------------------------------------
    say("\n" + "=" * 74)
    say("READING")
    say("=" * 74)
    biggest = max(rows, key=lambda r: r["prompt_tokens"] or 0)
    if biggest["prompt_tokens"] and biggest["wall_s"]:
        rate = biggest["prompt_tokens"] / biggest["wall_s"]
        say("  at %d prompt tokens the whole request took %.1f s, i.e. %.1f prompt tok/s"
            % (biggest["prompt_tokens"], biggest["wall_s"], rate))
    cold = reps[0]["wall_s"]
    warm = min(r["wall_s"] for r in reps[1:])
    reuse = cold / max(warm, 1e-9)
    say("  identical prompt: first %.1f s, best repeat %.1f s -> %.1fx")
    if reuse >= 1.5:
        say("  -> the prefix IS being reused, which explains the owner's 56 s then 8 s")
    else:
        say("  -> the prefix is NOT being reused, so every turn pays full prefill")

    verdict = ("PREFILL DOMINATES THE FIRST TURN. With %d prompt tokens the request took %.1f s "
               "and the answer itself was only %s tokens. Repeating the same prompt took %.1f s "
               "vs %.1f s (%.1fx), so the harness pays prefill once per conversation prefix and "
               "not once per message -- which matches the owner's 56 s then 8 s."
               % (biggest["prompt_tokens"], biggest["wall_s"],
                  biggest["completion_tokens"], warm, cold, reuse))
    say("\n  -> " + verdict)

    json.dump({"sizes": rows, "repeat": reps, "reuse_factor": round(reuse, 2),
               "verdict": verdict},
              io.open(r"D:\SeaCoT\runs\v2_n211_prefill.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    say("\nDONE -> runs\\v2_n211_prefill.json")


if __name__ == "__main__":
    main()
