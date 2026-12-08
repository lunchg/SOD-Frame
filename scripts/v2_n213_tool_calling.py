"""v2_n213_tool_calling.py -- does the proxy break tool calls, and does the model reach for one.

The owner reports that asking "今天天气怎么样" gets answered directly instead of triggering a
web lookup. Two very different causes, and they need separating before anything is changed:

    PROXY DROPS TOOLS      my proxy rebuilds `messages` for retrieval. If it also lost the
                           `tools` / `tool_choice` fields, the model has nothing to call and
                           answering from memory is the only option it has. That would be my bug.
    MODEL DOES NOT CALL    the fields arrive, the model sees the tool, and chooses to answer
                           anyway. That is a prompting/model matter, not a proxy bug.

So this test sends a request WITH a tools definition through both the proxy and the raw server
and compares:

    1  does the upstream receive the tool (checkable: the model emits a tool_call, or the
       prompt grows by roughly the schema size)
    2  does the response contain a tool_calls block
    3  does the same request through the raw port behave the same way

If the proxy and the raw port both decline to call the tool, the proxy is innocent and the fix
belongs in prompting (a system line telling the model to use tools for live facts). If only the
proxy declines, the proxy is dropping something and that is the fix.

A weather question is used because it is the owner's example and it is a clean case: no model
knows today's weather, so answering without a tool is definitionally wrong.
"""
import io
import json
import sys
import time
import urllib.request

RAG = "http://127.0.0.1:8090"
RAW = "http://127.0.0.1:8080"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TOOLS = [{
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for current information. Use this for anything that "
                       "changes over time: weather, news, prices, dates, live data.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "the search query"}},
            "required": ["query"],
        },
    },
}]


def say(*a):
    print(*a, flush=True)


def ask(base, prompt, with_tools=True, max_tokens=512, timeout=1800):
    body = {"model": "gpt-oss-20b",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0}
    if with_tools:
        body["tools"] = TOOLS
        body["tool_choice"] = "auto"
    data = json.dumps(body).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode())
    dt = time.time() - t0
    ch = (d.get("choices") or [{}])[0]
    m = ch.get("message", {})
    return {"dt": dt, "finish": ch.get("finish_reason"),
            "content": (m.get("content") or "").strip(),
            "tool_calls": m.get("tool_calls") or [],
            "reasoning": (m.get("reasoning_content") or "").strip(),
            "usage": d.get("usage", {})}


def show(label, r):
    say("  %s" % label)
    say("    %.1f s | prompt %s tok | finish %s"
        % (r["dt"], r["usage"].get("prompt_tokens"), r["finish"]))
    if r["tool_calls"]:
        for tc in r["tool_calls"]:
            fn = tc.get("function", {})
            say("    TOOL CALL -> %s(%s)" % (fn.get("name"), fn.get("arguments")))
    else:
        say("    no tool call; answered directly")
        if r["content"]:
            say("    answer: %r" % r["content"][:120])
    return bool(r["tool_calls"])


def main():
    say("=" * 74)
    say("TOOL CALLING: is the proxy dropping tools?")
    say("=" * 74)

    q = "今天天气怎么样？"

    say("\n1. through the RAW server, with a web_search tool available")
    raw_tool = show("raw :8080", ask(RAW, q))

    say("\n2. through the PROXY, same tool")
    rag_tool = show("rag :8090", ask(RAG, q))

    say("\n3. through the PROXY, no tool (control: must NOT call one)")
    rag_notool = show("rag :8090 (no tools)",
                      ask(RAG, q, with_tools=False))

    say("\n4. a question that should clearly force a tool")
    r4 = ask(RAG, "帮我查一下今天北京的实时气温。")
    forced = show("rag :8090 (explicit)", r4)

    # ---- reading -------------------------------------------------------------
    say("\n" + "=" * 74)
    say("READING")
    say("=" * 74)
    say("  raw server calls the tool        : %s" % raw_tool)
    say("  proxy calls the tool             : %s" % rag_tool)
    say("  control (no tools offered) calls : %s (must be False)" % rag_notool)
    say("  explicit request calls           : %s" % forced)

    if raw_tool and not rag_tool:
        verdict = ("PROXY BUG: the raw server calls the tool and the proxy does not, so the "
                   "proxy is dropping or mangling the tools field. Fix the proxy first.")
    elif not raw_tool and not rag_tool:
        verdict = ("NOT A PROXY BUG: neither path calls the tool, so the model declines "
                   "tool use on its own. The fix is prompting -- a system line that says live "
                   "facts must be looked up -- not a proxy change.")
    elif rag_tool:
        verdict = ("TOOLS WORK THROUGH THE PROXY: the model does emit a tool call when one is "
                   "offered, so the original observation came from a request that carried no "
                   "tools, i.e. from the client side.")
    else:
        verdict = "inconclusive"
    say("\n  -> " + verdict)

    json.dump({"raw_tool": raw_tool, "proxy_tool": rag_tool,
               "control_no_tool": rag_notool, "explicit": forced,
               "raw_prompt_tokens": r4["usage"].get("prompt_tokens"),
               "verdict": verdict},
              io.open(r"D:\SeaCoT\runs\v2_n213_tool_calling.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    say("\nDONE -> runs\\v2_n213_tool_calling.json")


if __name__ == "__main__":
    main()
