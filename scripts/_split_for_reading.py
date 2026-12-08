"""Split the previous session into two files that can actually be read whole.

Measured basis (from _measure_prose.py):
  readable view          765 k chars / 30 k lines
  of that: prose 482 k, tables 80 k, headings 68 k, tool one-liners 78 k, code markers 29 k

Reading 765 k chars raw would cost roughly a third of the context and would bury
the numbers in chatter. So:

  prev_user_only.md     every user message, verbatim, nothing else      (~16 k chars)
  prev_asst_compact.md  assistant blocks: full tables kept (they carry the
                        numbers), prose capped head 600 + tail 350,
                        tool one-liners and code markers dropped

Nothing is invented; anything dropped is recoverable from
prev_session_conversation.md by its `seq` number.
"""
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SRC = r"D:\SeaCoT\runs\prev_session_readable.md"
OUT_U = r"D:\SeaCoT\runs\prev_user_only.md"
OUT_A = r"D:\SeaCoT\runs\prev_asst_compact.md"
HEAD, TAIL = 600, 350

s = open(SRC, encoding="utf-8").read()
parts = re.split(r"(?m)^(?=### \[USER · seq |\*\*ASST · seq )", s)

users, assts = [], []
n_cap = 0
for p in parts:
    if not p.strip():
        continue
    head = p.split("\n", 1)[0]
    body = p.split("\n", 1)[1].strip() if "\n" in p else ""
    if "USER" in head:
        users.append("%s\n%s" % (head, body))
        continue
    if not body:
        continue
    lines = []
    for ln in body.split("\n"):
        st = ln.strip()
        if st.startswith("`→") or st.startswith("[CODE"):
            continue
        lines.append(ln)
    body = "\n".join(lines).strip()
    body = re.sub(r"\n{3,}", "\n\n", body)
    if len(body) > HEAD + TAIL + 200:
        body = body[:HEAD] + "\n…\n" + body[-TAIL:]
        n_cap += 1
    assts.append("%s\n\n%s" % (head, body))

open(OUT_U, "w", encoding="utf-8").write(
    "# previous session - user messages only (verbatim, %d messages)\n\n" % len(users)
    + "\n\n".join(users))
open(OUT_A, "w", encoding="utf-8").write(
    "# previous session - assistant blocks, compact (%d blocks, %d capped)\n\n"
    % (len(assts), n_cap) + "\n\n".join(assts))

print("users %d -> %d chars ; asst %d blocks (%d capped) -> %d chars"
      % (len(users), sum(len(x) for x in users), len(assts), n_cap,
         sum(len(x) for x in assts)))
