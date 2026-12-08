"""Digest v2: sized to be actually read in one session.

Measured inputs:
  full export            1.32 M chars  (~ too big to read whole)
  user messages           16 k chars    <- read verbatim, all 389
  assistant prose        919 k chars    <- the bulk; tool chatter + repeated tables

Rule used, stated so it can be checked:
  * every user message kept verbatim (no truncation, no paraphrase)
  * assistant blocks: code already collapsed to [CODE n chars]
  * assistant blocks shorter than MIN_ASST are dropped as status chatter
    ("DONE -> file", "verified", single-table rows) -- they carry no decision
  * longer blocks are kept up to ASST_CAP chars, head+tail, so neither the
    opening claim nor the closing caveat is lost
This is a lossy view. The lossy parts are reproducible from
prev_session_conversation.md by seq number, which the digest keeps.
"""
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SRC = r"D:\SeaCoT\runs\prev_session_digest.md"
OUT = r"D:\SeaCoT\runs\prev_session_readable.md"
MIN_ASST = 200
ASST_CAP = 1800

s = open(SRC, encoding="utf-8").read()
parts = re.split(r"(?m)^(?=### \[USER · seq |\*\*ASST · seq )", s)

out, n_drop, n_trunc, n_keep = [], 0, 0, 0
for p in parts:
    if not p.strip():
        continue
    head = p.split("\n", 1)[0]
    if "USER" in head:
        out.append(p.strip())
    else:
        body = p.split("\n", 1)[1] if "\n" in p else ""
        body = body.strip()
        if len(body) < MIN_ASST:
            n_drop += 1
            continue
        if len(body) > ASST_CAP:
            body = body[:ASST_CAP - 700] + "\n…\n" + body[-700:]
            n_trunc += 1
        n_keep += 1
        out.append("%s\n\n%s" % (head, body))

body = "\n\n".join(out)
header = """# previous session, readable view

user messages: verbatim, all of them.
assistant: code collapsed, short status lines dropped, long ones head+tail capped.
Full text: prev_session_conversation.md (grep by `seq` number to recover anything).

"""
open(OUT, "w", encoding="utf-8").write(header + body)
print("kept %d assistant blocks, dropped %d (<%d chars), truncated %d; %d chars -> %s"
      % (n_keep, n_drop, MIN_ASST, n_trunc, len(body), OUT))
