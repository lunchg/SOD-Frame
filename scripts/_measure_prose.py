"""Measure what the assistant prose is actually made of, so the reading plan is
based on a measurement (not a guess about what is "probably redundant")."""
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

s = open(r"D:\SeaCoT\runs\prev_session_readable.md", encoding="utf-8").read()
lines = s.split("\n")
kinds = {"table": 0, "blank": 0, "code_marker": 0, "heading": 0, "prose": 0, "tool": 0}
chars = dict.fromkeys(kinds, 0)
for ln in lines:
    if not ln.strip():
        k = "blank"
    elif ln.lstrip().startswith("|"):
        k = "table"
    elif "[CODE" in ln:
        k = "code_marker"
    elif ln.startswith("#") or ln.startswith("**ASST"):
        k = "heading"
    elif ln.startswith("`→"):
        k = "tool"
    else:
        k = "prose"
    kinds[k] += 1
    chars[k] += len(ln)
print("total %d chars / %d lines" % (len(s), len(lines)))
for k in kinds:
    print("  %-12s %6d lines  %8d chars" % (k, kinds[k], chars[k]))

# how much prose is inside/outside tables in the assistant blocks
tbl = chars["table"]
print("\nif tables dropped: %.0f chars" % (len(s) - tbl))
print("if tables + tool lines dropped: %.0f chars" % (len(s) - tbl - chars["tool"]))
