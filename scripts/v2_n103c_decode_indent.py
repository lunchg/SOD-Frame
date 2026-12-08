"""n103c: re-decode the GitHub-Python .good files with indentation restored, and prove
the fix with ast.parse().

n101's bug, measured (not guessed)
----------------------------------
n101's decode_line() turned <INDENT> into 4 spaces and <DEDENT> into a newline:

    <INDENT> -> "    "
    <DEDENT> -> "\n"

so the level never decreased: a `for` body and its `for` came out at the same depth, and
`datefmt=` fell back out of a call that was still open.

It also had a second, quieter bug on line 79:

    s.replace("  ", " ")

which ran over the whole program, indentation included. Measured: "    " -> "  ", and
"        " -> "    ". So even the 4-space indent n101 did emit was halved for deeper
levels. The old corpus has exactly this fingerprint -- measured over a 200k-line sample of
data/corpus/github_python_decoded.txt:

    leading-spaces histogram:  0 -> 108519,  1 -> 8,  2 -> 35713
    lines indented 4+ spaces :  0

i.e. the file can never express a level deeper than one, no matter what n101 intended.

How the markers actually behave (measured, 2000 programs, scripts/v2_n103b_probe_indent_deep.py)
----------------------------------------------------------------------------------------------
    <INDENT>  3593      <DEDENT>  3593      ratio 1.0000   -> strictly paired
    net depth at end of program: +0 for 2000/2000 programs
    consecutive <INDENT> runs: x1 only (3593/3593)          -> one marker == one level
    consecutive <DEDENT> runs: x1 2139, x2 567, x3 90, x4 10, x5 2  -> a counter must go down
    token before every <INDENT> : <NEWLINE> (3593/3593)      -> the marker opens a line
    tokens after <DEDENT>: <DEDENT>, or first token of the next line (return/else/def/)
    <NUM> 0, <COMMENT> 0 over this sample

So the markers are emitted exactly like CPython's tokenize module emits INDENT/DEDENT: after
the NEWLINE of the line that opens a block, never inside a line. That gives the rule, and
also says a counter is sufficient -- nothing needs to be remembered per line:

    <NEWLINE>  end the current line; an empty current line is a blank line
    <INDENT>   level += 1   (it describes the NEXT line, not this one)
    <DEDENT>   level -= 1
    a real token that starts a line gets indent = "    " * level

The subtlety that makes the naive version wrong: when <NEWLINE> is consumed, the <INDENT>
or <DEDENT> that sets the *next* line's depth has not been read yet. So the indent must be
emitted lazily, when the first real token of the line arrives -- not eagerly at <NEWLINE>.
This is what the lead's sketch `NEWLINE -> "\n" + 4*level` gets wrong: it would indent every
line by the previous line's depth, off by one.

Indentation is kept out of the whitespace normalisation pass entirely (it is a prefix added
at assembly), so `"  " -> " "` can no longer eat it.

Output
------
    data/corpus/github_python_decoded_v2.txt   (new file; n101's output is not touched)
    runs/v2_n103_report.json

Usage:
    python scripts/v2_n103c_decode_indent.py [--max-programs N] [--no-write]
"""
import argparse
import ast
import collections
import io
import json
import os
import re
import sys
import warnings
import zipfile

# ast.parse() compiles with the current grammar and emits SyntaxWarning for things like
# "x = 1if y" that the tokeniser produced. These are not parse failures, so they must not
# be counted as such -- and there are tens of thousands of them, so they also cost time.
warnings.filterwarnings("ignore", category=SyntaxWarning)

ROOT = r"D:\SeaCoT"
ZIP = os.path.join(ROOT, "data", "corpus", "data_minimal.zip")
DEST = os.path.join(ROOT, "data", "corpus", "github_python_decoded_v2.txt")
OUT = os.path.join(ROOT, "runs", "v2_n103_report.json")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

INDENT_UNIT = "    "
# single-character punctuation that the tokeniser separated with spaces
JOIN = set("()[]{}.,:;=+-*/%<>!&|^~@#'\"")
MULTISPACE = re.compile(r" {2,}")
STRUCTURAL = ("<NEWLINE>", "<INDENT>", "<DEDENT>", "<STRING>", "<NUM>", "<COMMENT>")


# --------------------------------------------------------------------------------------
# the old decoder, reproduced verbatim so the "before" number is honest
# --------------------------------------------------------------------------------------
def decode_v1(line, indent=INDENT_UNIT):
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
        if piece in JOIN or prev in JOIN:
            s += piece
        else:
            s += " " + piece
    for a, b in (("  ", " "), (" . ", "."), (" , ", ", "), (" )", ")"), ("( ", "(")):
        s = s.replace(a, b)
    return s


# --------------------------------------------------------------------------------------
# the fixed decoder
# --------------------------------------------------------------------------------------
def _join_body(pieces):
    """Join one line's tokens: no space next to punctuation, one space between words."""
    s = ""
    for piece in pieces:
        if not s:
            s = piece
            continue
        prev = s[-1]
        if piece in JOIN or prev in JOIN:
            s += piece
        else:
            s += " " + piece
    # collapse runs of spaces inside the body only; the indent is added later, outside this
    return MULTISPACE.sub(" ", s).strip()


def decode_v2(line, indent=INDENT_UNIT):
    """Reconstruct Python source with real nesting from one tokenised program.

    Indent is emitted lazily: <INDENT>/<DEDENT> only take effect for the *next* line, so the
    depth is read when the line's first real token arrives.
    """
    toks = line.split()
    lines = []
    cur = []          # tokens of the line being built
    level = 0

    def flush():
        body = _join_body(cur)
        lines.append((indent * level + body) if body else "")
        del cur[:]

    for t in toks:
        if t == "<NEWLINE>":
            if cur:
                flush()
            else:
                lines.append("")          # blank line, keeps paragraphing of the source
        elif t == "<INDENT>":
            if cur:                       # defensive: measured never to happen
                flush()
            level += 1
        elif t == "<DEDENT>":
            if cur:
                flush()
            level = max(0, level - 1)
        elif t == "<STRING>":
            cur.append('""')
        elif t == "<NUM>":
            cur.append("0")               # never observed; kept so an unseen file cannot break
        elif t == "<COMMENT>":
            cur.append("#")
        else:
            cur.append(t)
    if cur:
        flush()

    # collapse the trailing blank lines, keep the program's internal ones
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# parse statistics
# --------------------------------------------------------------------------------------
def parse_verdict(code):
    """Return (ok, bucket) for one program."""
    if not code.strip():
        return False, ("Empty", "no code emitted")
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as e:
        msg = (e.msg or "").strip()
        return False, ("SyntaxError", msg)
    except (ValueError, UnicodeError, RecursionError, MemoryError) as e:
        return False, (type(e).__name__, str(e)[:60])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-programs", type=int, default=600000,
                    help="stop after N programs (default 600000, comparable to n101's "
                         "596804-kept run; 0 = every program in the zip)")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    print("== n103c: re-decode with real indentation ==")
    if not os.path.exists(ZIP):
        print("   zip missing: %s" % ZIP)
        return
    if os.path.abspath(DEST) == os.path.join(ROOT, "data", "corpus", "github_python_decoded.txt"):
        raise SystemExit("refusing to overwrite the n101 output")

    import oc_enc
    enc = oc_enc.OCEncoder()

    counts = collections.Counter()
    per_line_max = collections.Counter()
    v1_fail = collections.Counter()
    v2_fail = collections.Counter()
    n_prog = 0
    kept = 0
    unk_total = 0
    v1_ok_all = v2_ok_all = 0
    v1_ok_kept = v2_ok_kept = 0
    depth_hist = collections.Counter()
    examples = []
    v1_len = v2_len = 0
    written = 0

    with zipfile.ZipFile(ZIP) as z, \
            io.open(DEST, "w", encoding="utf-8", newline="\n") as fh:
        goods = [i for i in z.infolist()
                 if i.filename.endswith(".good") and i.file_size > 1e6]
        print("   .good entries>1MB: %d (%.2f GB compressed)"
              % (len(goods), sum(i.compress_size for i in goods) / 1e9))

        stop_all = False
        for info in goods:
            if stop_all:
                break
            print("   reading %s" % info.filename)
            with z.open(info) as src:
                for raw in src:
                    if args.max_programs and n_prog >= args.max_programs:
                        stop_all = True
                        break
                    n_prog += 1
                    try:
                        line = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        continue
                    toks = line.split()
                    for t in toks:
                        if t in STRUCTURAL:
                            counts[t] += 1
                    ni = toks.count("<INDENT>")
                    nd = toks.count("<DEDENT>")
                    if ni or nd:
                        per_line_max[max(ni, nd)] += 1

                    code1 = decode_v1(line.rstrip("\n"))
                    code2 = decode_v2(line.rstrip("\n"))
                    if not code2.strip():
                        continue

                    # depth actually reached, from the emitted source
                    d = 0
                    for ln in code2.split("\n"):
                        if ln.strip():
                            d = (len(ln) - len(ln.lstrip(" "))) // len(INDENT_UNIT)
                            depth_hist[d] += 1

                    ids = enc.encode(code2)
                    u = sum(1 for i in ids if i == enc.unk)
                    unk_total += u
                    keep = (u == 0)

                    ok1, b1 = parse_verdict(code1)
                    ok2, b2 = parse_verdict(code2)
                    v1_ok_all += ok1
                    v2_ok_all += ok2
                    if not ok1:
                        v1_fail[b1] += 1
                    if not ok2:
                        v2_fail[b2] += 1
                    v1_len += len(code1)
                    v2_len += len(code2)

                    if keep:
                        kept += 1
                        v1_ok_kept += ok1
                        v2_ok_kept += ok2
                        if not args.no_write:
                            fh.write(code2 + "\n\n")
                            written += 1

                    # keep a few repaired samples, preferring the shapes in the bug report
                    if len(examples) < 400 and ok2 and len(code2) > 60:
                        if ("merge_the_tools" in code2 or "basicConfig" in code2
                                or ("def " in code2 and "  " in code2)):
                            examples.insert(0, (code1, code2))
                        else:
                            examples.append((code1, code2))

            print("      programs so far: %d, kept: %d" % (n_prog, kept))

    mb_dest = os.path.getsize(DEST) / 1e6 if os.path.exists(DEST) else 0.0
    print("\n-- structural markers over %d programs --" % n_prog)
    for t in STRUCTURAL:
        print("   %-11s %8d" % (t, counts[t]))
    print("   INDENT/DEDENT ratio: %.4f"
          % (counts["<INDENT>"] / max(1, counts["<DEDENT>"])))
    print("   max markers on one program: %d"
          % max(per_line_max) if per_line_max else "   (none)")

    print("\n-- ast.parse() on every program --")
    print("   programs decoded        : %d" % n_prog)
    print("   v1 parses               : %d  (%.2f%%)"
          % (v1_ok_all, 100.0 * v1_ok_all / max(1, n_prog)))
    print("   v2 parses               : %d  (%.2f%%)"
          % (v2_ok_all, 100.0 * v2_ok_all / max(1, n_prog)))
    print("   kept (zero <UNK>)       : %d" % kept)
    print("   v1 parses in kept set   : %d  (%.2f%%)"
          % (v1_ok_kept, 100.0 * v1_ok_kept / max(1, kept)))
    print("   v2 parses in kept set   : %d  (%.2f%%)"
          % (v2_ok_kept, 100.0 * v2_ok_kept / max(1, kept)))
    print("   avg program size        : v1 %.0f B -> v2 %.0f B"
          % (v1_len / max(1, n_prog), v2_len / max(1, n_prog)))

    print("\n-- top v1 failure reasons --")
    for (kind, msg), c in v1_fail.most_common(8):
        print("   %-12s %-42s %8d" % (kind, msg[:42], c))
    print("-- top v2 failure reasons (residual) --")
    for (kind, msg), c in v2_fail.most_common(8):
        print("   %-12s %-42s %8d" % (kind, msg[:42], c))

    print("\n-- indentation depth actually emitted by v2 --")
    for k in sorted(depth_hist)[:12]:
        print("   depth %2d : %8d lines" % (k, depth_hist[k]))

    print("\n-- repaired samples (v2) --")
    for code1, code2 in examples[:4]:
        print("   --- v1 (broken) ---")
        for ln in code1.split("\n")[:8]:
            print("   | " + ln[:92])
        print("   --- v2 (fixed) ---")
        for ln in code2.split("\n")[:10]:
            print("   | " + ln[:92])
        print("   (ast.parse: %s)" % ("ok" if parse_verdict(code2)[0] else "fail"))

    report = {
        "programs": n_prog,
        "markers": dict(counts),
        "indent_dedent_ratio": round(counts["<INDENT>"] / max(1, counts["<DEDENT>"]), 4),
        "max_markers_one_program": max(per_line_max) if per_line_max else 0,
        "v1_parse_ok": v1_ok_all,
        "v2_parse_ok": v2_ok_all,
        "v1_parse_rate": round(100.0 * v1_ok_all / max(1, n_prog), 2),
        "v2_parse_rate": round(100.0 * v2_ok_all / max(1, n_prog), 2),
        "kept_zero_unk": kept,
        "v1_parse_ok_kept": v1_ok_kept,
        "v2_parse_ok_kept": v2_ok_kept,
        "unk_tokens": unk_total,
        "output_mb": round(mb_dest, 1),
        "avg_bytes": {"v1": int(v1_len / max(1, n_prog)),
                      "v2": int(v2_len / max(1, n_prog))},
        "v1_failures": [{"reason": "%s: %s" % (k, m), "count": c}
                        for (k, m), c in v1_fail.most_common(12)],
        "v2_failures": [{"reason": "%s: %s" % (k, m), "count": c}
                        for (k, m), c in v2_fail.most_common(12)],
        "depth_histogram": {str(k): v for k, v in sorted(depth_hist.items())},
        "output": DEST,
    }
    with io.open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)

    print("\n   output : %s (%.1f MB, %d programs written)" % (DEST, mb_dest, written))
    print("   report : %s" % OUT)
    print("\nDONE")


if __name__ == "__main__":
    main()
