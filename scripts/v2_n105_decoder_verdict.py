"""n105: re-measure both decoded files by PROGRAM, not by physical line.

n104 concluded v2 was worse than v1 (0.322 vs 0.561). The indentfix agent objected that the
comparison was invalid: both files hold one PROGRAM spanning many lines, so parsing each
physical line measures fragments, not programs.

That objection is testable and it is the kind I have been wrong about before (n51, n76, n88
were all instrument failures). So this re-measures three ways:

    A  per physical line        what n104 did -- should reproduce ~0.32/0.56
    B  per blank-line-separated record   the claim: v2 ~1.000, v1 ~0.76
    C  per record, with the SyntaxError reason tallied

The blank-line separator is the file's own record delimiter: the decoder writes each program
followed by a newline, so a blank line ends a program.

Nothing is taken on trust. If B reproduces the agent's numbers, n104 is wrong and the agent
is right; if it does not, the original reading stands.
"""
import ast
import io
import json
import os
import sys
from collections import Counter

ROOT = r"D:\SeaCoT"
V1 = os.path.join(ROOT, "data", "corpus", "github_python_decoded.txt")
V2 = os.path.join(ROOT, "data", "corpus", "github_python_decoded_v2.txt")
OUT = os.path.join(ROOT, "runs", "v2_n105_decoder_verdict.json")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
print("== n105: program-level vs line-level measurement ==")


def lines_of(path):
    with io.open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read().split("\n")


def records_of(text, limit=None):
    """a record ends at a blank line"""
    recs, cur = [], []
    for line in text:
        if line.strip() == "":
            if cur:
                recs.append("\n".join(cur))
                cur = []
                if limit and len(recs) >= limit:
                    return recs
        else:
            cur.append(line)
    if cur:
        recs.append("\n".join(cur))
    return recs


def score(items, label):
    ok = 0
    reasons = Counter()
    for src in items:
        try:
            ast.parse(src)
            ok += 1
        except SyntaxError as e:
            reasons[str(e.msg)[:44]] += 1
        except Exception as e:
            reasons[type(e).__name__] += 1
    rate = ok / max(1, len(items))
    print("   %-28s %4d/%4d = %.3f" % (label, ok, len(items), rate))
    for msg, n in reasons.most_common(3):
        print("        %5d  %s" % (n, msg))
    return rate, dict(reasons.most_common(4))


result = {}
for tag, path in (("v1", V1), ("v2", V2)):
    if not os.path.exists(path):
        print("   %s missing" % tag)
        continue
    lines = lines_of(path)
    print("\n-- %s: %d physical lines, %.1f MB --"
          % (tag, len(lines), os.path.getsize(path) / 1e6))

    # A: per physical line (what n104 did)
    nonblank = [l for l in lines if l.strip()][:4000]
    a_rate, _ = score(nonblank, "A per physical line")

    # B: per blank-separated record
    recs = records_of(lines, limit=4000)
    b_rate, b_reasons = score(recs, "B per record (blank line)")

    result[tag] = {"lines": len(lines), "records_sampled": len(recs),
                   "A_line_rate": round(a_rate, 3), "B_record_rate": round(b_rate, 3),
                   "B_reasons": b_reasons}

print("\n== verdict ==")
if "v1" in result and "v2" in result:
    a1, a2 = result["v1"]["A_line_rate"], result["v2"]["A_line_rate"]
    b1, b2 = result["v1"]["B_record_rate"], result["v2"]["B_record_rate"]
    print("   per LINE   : v1 %.3f  v2 %.3f   -> v1 better? %s"
          % (a1, a2, "yes" if a1 > a2 else "no"))
    print("   per RECORD : v1 %.3f  v2 %.3f   -> v2 better? %s"
          % (b1, b2, "yes" if b2 > b1 else "no"))
    print()
    if b2 > a2 + 0.3:
        print("   The line-level reading was an INSTRUMENT FAILURE: v2 holds multi-line")
        print("   programs, so parsing single lines measured fragments. n104's conclusion")
        print("   is retracted; the agent's record-level number is the valid one.")
    elif b2 > b1:
        print("   v2 is better at record level, confirming the agent's objection.")
    else:
        print("   v2 is not better at record level either; the original reading stands.")

json.dump(result, io.open(OUT, "w", encoding="utf-8"), indent=1)
print("\nDONE -> %s" % OUT)
