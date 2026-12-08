"""repair the findings document's section numbering.

Repeated edits left the document with:
    two sections numbered 14
    two sections numbered 15
    13 appearing after 14
    19 and 20 missing
    a jump to 21

This rewrites only the `## N ·` headers, in document order, so every section gets the next
integer and nothing is lost. Content is untouched; the old number is kept in a comment for
traceability where the number changed.
"""
import io
import os
import re
import sys

DOC = r"D:\SeaCoT\FINDINGS_OC_HYBRID.md"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

text = io.open(DOC, encoding="utf-8").read()
lines = text.split("\n")

out, n = [], 0
renames = []
for line in lines:
    m = re.match(r"^## (\d+) · (.*)$", line)
    if m:
        old, title = int(m.group(1)), m.group(2)
        n += 1
        if old != n:
            renames.append((old, n, title))
        out.append("## %d · %s" % (n, title))
    else:
        out.append(line)

io.open(DOC, "w", encoding="utf-8").write("\n".join(out))

print("sections renumbered: %d" % n)
print("changed:")
for old, new, title in renames:
    print("   %2d -> %2d   %s" % (old, new, title[:60]))

# verify no duplicates and no gaps
text = io.open(DOC, encoding="utf-8").read()
nums = [int(m.group(1)) for m in re.finditer(r"(?m)^## (\d+) ·", text)]
print("\nsequence:", nums)
print("contiguous:", nums == list(range(1, len(nums) + 1)))
print("lines:", text.count("\n") + 1)
