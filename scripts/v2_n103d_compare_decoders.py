"""n103d: settle the v1-vs-v2 disagreement with a controlled comparison.

Claim to test
-------------
The lead reports, on 301 samples, v1 (n101) = 0.561 and v2 = 0.322 parse rate, and blames
"DEDENT produces a newline, so a program gets split across lines".

That diagnosis is testable three ways:

  1. does decode_v2 emit ANY character for <DEDENT>?  (read the code path / count directly)
  2. decode the SAME program with v1, v2 and the lead's proposed v3, then ast.parse each
     result. This is the controlled comparison: identical input, three decoders.
  3. if the low rate comes from how the *.txt file is sliced into programs, reproduce that
     slicing and show the drop. A file-level slicing artefact is not a decoder bug.

Both txt files are multi-line-per-program by construction: <NEWLINE> is a newline, so a
program with N statements spans N lines. n101's own output has 5,990,842 lines for 596,804
programs (measured). So a "one program per line" reading was never valid for either file,
and the program count is what the 596,804 number refers to.

Read-only; prints numbers, writes nothing.
"""
import ast
import collections
import io
import os
import sys
import warnings
import zipfile

warnings.filterwarnings("ignore", category=SyntaxWarning)

ROOT = r"D:\SeaCoT"
ZIP = os.path.join(ROOT, "data", "corpus", "data_minimal.zip")
V1_TXT = os.path.join(ROOT, "data", "corpus", "github_python_decoded.txt")
V2_TXT = os.path.join(ROOT, "data", "corpus", "github_python_decoded_v2.txt")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

N = int(sys.argv[1]) if len(sys.argv) > 1 else 301
INDENT = "    "


# ---- the three decoders -------------------------------------------------------------
def decode_v1(line, indent=INDENT):
    """n101, verbatim."""
    toks = line.split()
    out = []
    for t in toks:
        if t == "<NEWLINE>":
            out.append("\n")
        elif t == "<INDENT>":
            out.append(indent)
        elif t == "<DEDENT>":
            out.append("\n")
        elif t == "<STRING>":
            out.append('""')
        elif t == "<NUM>":
            out.append("0")
        elif t == "<COMMENT>":
            out.append("# ")
        else:
            out.append(t)
    s = ""
    for piece in out:
        if piece in ("\n", indent):
            s += piece
            continue
        if not s or s.endswith(("\n", " ")):
            s += piece
            continue
        prev = s[-1]
        if piece in "()[]{}.,:;=+-*/%<>!&|^~@#'\"" or prev in "()[]{}.,:;=+-*/%<>!&|^~@#'\"":
            s += piece
        else:
            s += " " + piece
    for a, b in (("  ", " "), (" . ", "."), (" , ", ", "), (" )", ")"), ("( ", "(")):
        s = s.replace(a, b)
    return s


def _body(pieces):
    s = ""
    for p in pieces:
        if not s:
            s = p
            continue
        prev = s[-1]
        punct = "()[]{}.,:;=+-*/%<>!&|^~@#'\""
        s += p if (p in punct or prev in punct) else " " + p
    while "  " in s:
        s = s.replace("  ", " ")
    return s.strip()


def decode_v2(line, indent=INDENT):
    """mine: lazy indent, emitted when the line's first real token arrives."""
    toks = line.split()
    lines, cur, level = [], [], 0

    def flush():
        body = _body(cur)
        lines.append(indent * level + body if body else "")
        del cur[:]

    for t in toks:
        if t == "<NEWLINE>":
            if cur:
                flush()
            else:
                lines.append("")
        elif t == "<INDENT>":
            if cur:
                flush()
            level += 1
        elif t == "<DEDENT>":
            if cur:
                flush()
            level = max(0, level - 1)
        elif t == "<STRING>":
            cur.append('""')
        elif t == "<NUM>":
            cur.append("0")
        elif t == "<COMMENT>":
            cur.append("#")
        else:
            cur.append(t)
    if cur:
        flush()
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def decode_v3(line, indent=INDENT):
    """the lead's proposal: eager indent at <NEWLINE>, DEDENT emits nothing."""
    toks = line.split()
    level = 0
    parts = []
    for t in toks:
        if t == "<INDENT>":
            level += 1
        elif t == "<DEDENT>":
            level = max(0, level - 1)
        elif t == "<NEWLINE>":
            parts.append("\n" + indent * level)
        elif t == "<STRING>":
            parts.append('""')
        elif t == "<NUM>":
            parts.append("0")
        elif t == "<COMMENT>":
            parts.append("#")
        else:
            parts.append(t)
    # n101-style join: punctuation tight, words spaced
    out = ""
    for p in parts:
        if p.startswith("\n"):
            out += p
            continue
        if not out or out.endswith(("\n", " ")):
            out += p
            continue
        prev = out[-1]
        punct = "()[]{}.,:;=+-*/%<>!&|^~@#'\""
        out += p if (p in punct or prev in punct) else " " + p
    while "  " in out:
        out = out.replace("  ", " ")
    return out.strip()


def ok(code):
    if not code.strip():
        return False, "empty"
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as e:
        return False, (e.msg or "?").strip()[:44]
    except Exception as e:                       # noqa: BLE001
        return False, type(e).__name__[:44]


def rate(fn, progs):
    good = 0
    why = collections.Counter()
    for toks_line in progs:
        g, msg = ok(fn(toks_line))
        good += g
        if not g:
            why[msg] += 1
    return good, why


def main():
    print("== n103d: controlled v1 / v2 / v3 comparison on the same %d programs ==" % N)
    progs = []
    with zipfile.ZipFile(ZIP) as z:
        info = next(i for i in z.infolist()
                    if i.filename.endswith(".good") and i.file_size > 1e6)
        print("   source: %s" % info.filename)
        with z.open(info) as fh:
            for raw in fh:
                if len(progs) >= N:
                    break
                try:
                    s = raw.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                if s.strip():
                    progs.append(s.rstrip("\n"))

    print("\n-- (1) does <DEDENT> emit anything in decode_v2? --")
    probe = "def f(): <NEWLINE> <INDENT> a = 1 <NEWLINE> <DEDENT> b = 2 <NEWLINE>"
    print("   v2 output: %r" % decode_v2(probe))
    print("   v3 output: %r" % decode_v3(probe))
    print("   v1 output: %r" % decode_v1(probe))
    print("   note: v2/v3 both contain the program's internal newlines (that is <NEWLINE>),")
    print("         which is how the n101 file was already laid out.")

    print("\n-- (2) ast.parse on identical inputs, three decoders --")
    for name, fn in (("v1 (n101)", decode_v1), ("v2 (mine)", decode_v2),
                     ("v3 (lead)", decode_v3)):
        good, why = rate(fn, progs)
        print("   %-11s %4d/%d = %.3f" % (name, good, len(progs), good / len(progs)))
        for msg, c in why.most_common(3):
            print("        %-46s %4d" % (msg, c))

    print("\n-- (3) how a *file-level* slicing artefact can fake a regression --")
    tot_v1 = sum(1 for _ in io.open(V1_TXT, encoding="utf-8"))
    tot_v2 = sum(1 for _ in io.open(V2_TXT, encoding="utf-8"))
    print("   %s : %d lines" % (os.path.basename(V1_TXT), tot_v1))
    print("   %s : %d lines" % (os.path.basename(V2_TXT), tot_v2))
    print("   both are multi-line per program: <NEWLINE> alone creates lines.")

    # reproduce the mistake: treat each physical line as one program
    print("\n   parsing each physical LINE of each file as if it were a program:")
    for path in (V1_TXT, V2_TXT):
        good = tot = 0
        with io.open(path, encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if i >= 4000:
                    break
                tot += 1
                g, _ = ok(ln)
                good += g
        print("      %-31s %4d/%d = %.3f  <- not a decoder property"
              % (os.path.basename(path), good, tot, good / max(1, tot)))

    # and: a record cut mid-program by a partial write
    print("\n   truncating v2 to the first 300 records by blank-line separation:")
    recs, cur = [], []
    with io.open(V2_TXT, encoding="utf-8") as f:
        for ln in f:
            if ln.strip("\n"):
                cur.append(ln.rstrip("\n"))
            elif cur:
                recs.append("\n".join(cur))
                cur = []
                if len(recs) >= 300:
                    break
    if cur:
        recs.append("\n".join(cur))
    good = sum(1 for r in recs if ok(r)[0])
    print("      blank-line records: %d, parse ok: %d = %.3f"
          % (len(recs), good, good / max(1, len(recs))))

    print("\n-- verdict --")
    print("   If (2) shows v2 >> v1 on identical inputs, the decoder is not the regression;")
    print("   the difference is in how the *.txt files are sliced back into programs.")


if __name__ == "__main__":
    main()
