"""Extract the previous session's conversation into a readable markdown log.

Why: reading someone's summary (HANDOFF) is not the same as reading the record.
The whole point of section 0 of the handoff is that summaries drift, so the new
session must see the raw turns at least once.

What is kept: real user messages, assistant visible text (reasoning is dropped
by default, it is long and mostly scratchpad), tool calls as one-liners, tool
results truncated. Runtime-context / time-context / skill-catalog snapshots are
dropped -- they are injected scaffolding, not conversation.
"""
import argparse
import json
import sys

import zstandard as zstd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SESSION = (r"C:\Users\luncha\.dsh\sessions\--D-SeaCoT--"
           r"\session-e08f7e76-d90a-46a8-847b-dd21a1848124\session.v4.jsonl.zstd")

SKIP_SOURCE = {"runtime-context", "time-context", "skill-catalog",
               "subagent-settled", "tool-jobs"}


def blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return content or []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\SeaCoT\runs\prev_session_conversation.md")
    ap.add_argument("--reasoning", action="store_true", help="include reasoning blocks")
    ap.add_argument("--tool-chars", type=int, default=300)
    a = ap.parse_args()

    d = zstd.ZstdDecompressor()
    lines = []
    n_user = n_asst = 0
    with open(SESSION, "rb") as fh, d.stream_reader(fh) as rd:
        buf = b""
        for chunk in iter(lambda: rd.read(1 << 20), b""):
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    o = json.loads(line.decode("utf-8", "replace"))
                except Exception:
                    continue
                t = o.get("type")
                dd = o.get("data") or {}
                seq = o.get("seq")

                if t == "user/message":
                    src = dd.get("source") or {}
                    kind = src.get("kind")
                    if kind in SKIP_SOURCE:
                        continue
                    txt = "\n".join(b.get("text", "") for b in blocks(dd.get("content"))
                                    if b.get("type") == "text").strip()
                    if not txt:
                        continue
                    n_user += 1
                    lines.append("\n### [USER · seq %s]\n\n%s\n" % (seq, txt))

                elif t == "assistant/message":
                    msg = dd.get("message") or {}
                    parts = []
                    for b in blocks(msg.get("content")):
                        bt = b.get("type")
                        if bt == "reasoning":
                            if a.reasoning:
                                parts.append("> (reasoning) " +
                                             b.get("text", "").replace("\n", "\n> "))
                        elif bt == "text":
                            tx = (b.get("text") or "").strip()
                            if tx:
                                parts.append(tx)
                        elif bt == "tool-call":
                            args = b.get("arguments") or ""
                            try:
                                aj = json.loads(args)
                                if isinstance(aj, dict):
                                    brief = ", ".join(
                                        "%s=%s" % (k, str(v)[:120]) for k, v in aj.items())
                                else:
                                    brief = str(aj)[:200]
                            except Exception:
                                brief = str(args)[:200]
                            parts.append("`→ %s(%s)`" % (b.get("name"), brief))
                    if parts:
                        n_asst += 1
                        lines.append("\n**ASST · seq %s**\n\n%s\n" % (seq, "\n\n".join(parts)))

                elif t == "tool/result":
                    msg = dd.get("message") or {}
                    txt = "\n".join(b.get("text", "") for b in blocks(msg.get("content"))
                                    if b.get("type") == "text")
                    err = " [ERROR]" if msg.get("isError") or dd.get("error") else ""
                    if not txt.strip():
                        continue
                    txt = txt.strip()
                    if len(txt) > a.tool_chars:
                        txt = txt[:a.tool_chars] + " …[%d chars]" % len(txt)
                    lines.append("<sub>tool%s: %s</sub>\n" % (err, txt.replace("\n", " ")))

    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("# previous session conversation\n\n")
        fh.write("\n".join(lines))
    total = sum(len(x) for x in lines)
    print("user msgs %d, assistant msgs %d, out %d chars -> %s"
          % (n_user, n_asst, total, a.out))


if __name__ == "__main__":
    main()
