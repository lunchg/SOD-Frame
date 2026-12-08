"""Build a readable digest of the previous session: user verbatim + assistant text,
with fenced code collapsed and tool results dropped.

Measured first (so the plan is not a guess):
  full conversation export     1.32 M chars
  user messages only          1.6 k lines / 16 k chars
  assistant sections          1.30 M chars  (most of it is code blocks)
  tool results                0.20 M chars

The digest keeps every user message verbatim (that is the real instruction set)
and assistant prose with code blocks replaced by [CODE n chars]. That preserves
the decisions and the claims while making the file small enough to actually read.
The full export stays on disk for grepping specific scripts.
"""
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SRC = r"D:\SeaCoT\runs\prev_session_conversation.md"
OUT = r"D:\SeaCoT\runs\prev_session_digest.md"

s = open(SRC, encoding="utf-8").read()

# split into blocks by markers
parts = re.split(r"(?m)^(?=### \[USER · seq |\*\*ASST · seq )", s)
out = []
kept = dropped_code = dropped_tool = 0
for p in parts:
    if not p.strip():
        continue
    if p.startswith("### [USER"):
        out.append(p.rstrip())
        kept += len(p)
        continue
    if p.startswith("**ASST"):
        # drop tool result sub-lines
        before = len(p)
        p2 = re.sub(r"(?m)^<sub>tool.*?</sub>\s*$", "", p, flags=re.S)
        dropped_tool += before - len(p2)
        # collapse fenced code
        def repl(m):
            return "[CODE %d chars]" % (len(m.group(0)))
        blocks = re.findall(r"```.*?```", p2, flags=re.S)
        p3 = re.sub(r"```.*?```", repl, p2, flags=re.S)
        dropped_code += sum(len(b) for b in blocks)
        p3 = re.sub(r"\n{3,}", "\n\n", p3).strip()
        if p3:
            out.append(p3)
            kept += len(p3)
    else:
        out.append(p.rstrip())

body = "\n\n".join(out)
header = ("# previous session digest\n\n"
          "user messages verbatim; assistant prose kept, fenced code collapsed\n"
          "to [CODE n chars]; tool results dropped. Full text: prev_session_conversation.md\n\n")
open(OUT, "w", encoding="utf-8").write(header + body)
print("digest chars %d (from %d)  code dropped %d  tool dropped %d -> %s"
      % (len(body), len(s), dropped_code, dropped_tool, OUT))
