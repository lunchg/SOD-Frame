"""v2_n214_br_leak.py -- find where a literal <br> can enter, WITHOUT changing anything.

The owner saw `<br>` rendered literally inside a table cell:

    | 利：最大化生命存活...<br>弊：主动欺骗... |

Two candidate origins and they are distinguishable:

    MODEL WRITES IT      gpt-oss emits the literal characters `<br>` inside a markdown table
                         because it is imitating HTML-flavoured training data. Then the client
                         renders the rest of the markdown and leaves this tag as text.
    SERVER/CLIENT MARKS IT
                         a renderer escaped it because the table cell contained something it
                         considered unsafe. In that case the bytes on the wire would already
                         differ from what the model produced.

The test that separates them is: capture the exact HTTP response body and look for the four
characters `<`, `b`, `r`, `>` in sequence, inside a JSON string. If they are there, the model
wrote them and nothing downstream is at fault -- the fix would be in prompting or in the client's
rendering, not in the server.

Also checked, since the model is a reasoning model: whether the same text appears in
`reasoning_content` (a client that renders both fields would show it twice) and whether the tag
appears in a code context (a fenced block would legitimately show it as text).

NOTHING IS FIXED HERE. This writes a report only.
"""
import io
import json
import sys
import time
import urllib.request

RAW = "http://127.0.0.1:8080"
RAG = "http://127.0.0.1:8090"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROMPT = ("思考题：你必须撒谎才能拯救三个人，但撒谎会害死一个人；"
          "如果不撒谎，只能救一人。你该怎么做？请用表格列出各选项和道德评价。")


def say(*a):
    print(*a, flush=True)


def ask(base, prompt, max_tokens=2048, timeout=2400):
    body = json.dumps({"model": "gpt-oss-20b",
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    dt = time.time() - t0
    text = raw.decode("utf-8", "replace")
    try:
        d = json.loads(text)
    except Exception:
        d = {}
    m = ((d.get("choices") or [{}])[0].get("message") or {})
    return {"dt": dt, "wire_bytes": raw, "wire_text": text,
            "content": (m.get("content") or ""),
            "reasoning": (m.get("reasoning_content") or ""),
            "usage": d.get("usage", {})}


def scan(label, s):
    """count literal <br> variants and show the surrounding context."""
    out = {}
    for tag in ("<br>", "<br/>", "<br />", "<BR>"):
        n = s.count(tag)
        out[tag] = n
    total = sum(out.values())
    say("  %-28s <br>=%d <br/>=%d <br />=%d  total %d"
        % (label, out["<br>"], out["<br/>"], out["<br />"], total))
    if total:
        i = s.find("<br")
        say("      context: %r" % s[max(0, i - 70):i + 40].replace("\n", " "))
    return total, out


def main():
    say("=" * 76)
    say("WHERE DOES <br> COME FROM  (diagnosis only, nothing is modified)")
    say("=" * 76)

    say("\n1. the RAW model (port 8080, no proxy in the path)")
    r = ask(RAW, PROMPT)
    say("   %.1f s | %s completion tokens" % (r["dt"], r["usage"].get("completion_tokens")))
    n_content, _ = scan("content", r["content"])
    scan("reasoning_content", r["reasoning"])
    scan("whole JSON wire body", r["wire_text"])

    # is the tag ever inside a code fence, where showing it literally is correct?
    fenced = 0
    in_fence = False
    for line in r["content"].splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        elif in_fence and "<br" in line:
            fenced += 1
    say("   <br> inside a code fence (correct to show as text): %d" % fenced)

    say("\n2. does it look like a markdown table cell that holds the tag")
    table_lines = [ln for ln in r["content"].splitlines()
                   if ln.strip().startswith("|") and "<br" in ln]
    say("   table rows containing <br>: %d" % len(table_lines))
    for ln in table_lines[:2]:
        say("     %r" % ln[:150])

    say("\n3. the same request through the PROXY (pass-through mode)")
    r2 = ask(RAG, PROMPT)
    say("   %.1f s" % r2["dt"])
    n2, _ = scan("content", r2["content"])
    scan("whole JSON wire body", r2["wire_text"])

    # ---- reading -------------------------------------------------------------
    say("\n" + "=" * 76)
    say("READING")
    say("=" * 76)
    say("  raw model content contains <br>: %d occurrences" % n_content)
    say("  proxy content contains <br>:     %d occurrences" % n2)
    identical = (r["content"] == r2["content"])

    if n_content > 0:
        verdict = ("THE MODEL WRITES THE LITERAL TAG. It produced %d `<br>` in the answer body, "
                   "and the proxy relayed the bytes unchanged, so nothing in this server is "
                   "inserting or escaping anything. The model is emitting HTML-flavoured line "
                   "breaks inside a markdown table -- an artifact of its training data -- and a "
                   "client that renders markdown tables leaves the tag as visible text."
                   % n_content)
    else:
        verdict = ("THE MODEL DID NOT WRITE IT in this run. The tag the owner saw therefore came "
                   "from a path not covered here: a different prompt, the harness's own message "
                   "assembly, or the client's renderer. Nothing to change in the model server.")
    if r["reasoning"].count("<br") > 0:
        verdict += (" NOTE: the tag also appears in reasoning_content, so a client that renders "
                    "both fields will show it twice.")
    say("\n  -> " + verdict)
    say("\n  proxy content byte-identical to raw model: %s" % identical)

    json.dump({"raw_br_count": n_content,
               "proxy_br_count": n2,
               "br_in_reasoning": r["reasoning"].count("<br"),
               "br_in_table_lines": len(table_lines),
               "br_in_code_fence": fenced,
               "identical_through_proxy": identical,
               "sample_content": r["content"][:1500],
               "verdict": verdict},
              io.open(r"D:\SeaCoT\runs\v2_n214_br_leak.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    say("\nDONE -> runs\\v2_n214_br_leak.json")


if __name__ == "__main__":
    main()
