"""n103: probe how <INDENT>/<DEDENT> are actually used, before rewriting the decoder.

n101's decoder treated <DEDENT> as a newline, which is wrong: it should reduce an indent level.
But the correct logic depends on what the original tokeniser emitted, and that is measurable
rather than guessable. If <INDENT> appears without a matching <DEDENT>, a counter would only
ever grow, and the fix is different.

Counted over a sample:
    how many <INDENT>, <DEDENT>, <NEWLINE> per line
    whether INDENT and DEDENT are balanced
    what the sequence looks like around them
"""
import io
import os
import sys
import zipfile
from collections import Counter

ROOT = r"D:\SeaCoT"
ZIP = os.path.join(ROOT, "data", "corpus", "data_minimal.zip")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("== n103: how are <INDENT>/<DEDENT> used? ==")

with zipfile.ZipFile(ZIP) as z:
    src = next(i for i in z.infolist()
               if i.filename.endswith(".good") and i.file_size > 1e6)
    print("sampling from", src.filename)

    counts = Counter()
    indent_per_line = []
    dedent_per_line = []
    n = 0
    seqs = []

    with z.open(src) as fh:
        for raw in fh:
            n += 1
            if n > 20000:
                break
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            toks = line.split()
            for t in ("<INDENT>", "<DEDENT>", "<NEWLINE>", "<STRING>", "<NUM>",
                      "<COMMENT>"):
                counts[t] += toks.count(t)
            ni = toks.count("<INDENT>")
            nd = toks.count("<DEDENT>")
            indent_per_line.append(ni)
            dedent_per_line.append(nd)
            if len(seqs) < 6 and (ni or nd):
                seqs.append((toks[:40], ni, nd))

print("\ncounts over %d lines:" % min(n, 20000))
for k, v in counts.most_common():
    print("   %-12s %8d" % (k, v))

print("\nper-line:")
print("   lines with >=1 <INDENT> : %d" % sum(1 for x in indent_per_line if x))
print("   lines with >=1 <DEDENT> : %d" % sum(1 for x in dedent_per_line if x))
print("   max <INDENT> on one line: %d" % max(indent_per_line or [0]))
print("   max <DEDENT> on one line: %d" % max(dedent_per_line or [0]))
print("   total INDENT / DEDENT   : %d / %d"
      % (sum(indent_per_line), sum(dedent_per_line)))

print("\nsample token sequences that contain them:")
for toks, ni, nd in seqs:
    print("   INDENT=%d DEDENT=%d" % (ni, nd))
    print("      " + " ".join(toks[:30]))
