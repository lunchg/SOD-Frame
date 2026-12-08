"""n101: reverse-decode the GitHub-Python .good files back to plain Python source.

Each line of a .good file is a tokenised program:
    class SpeciesFilterSettings ( base . BaseSettings ) : <NEWLINE> <INDENT> <STRING> <NEWLINE>

so the tokens are space-separated and the structural ones are placeholders. To use this as
pretraining text it has to become real Python again:

    <NEWLINE>   -> "\n"
    <INDENT>    -> "    "      (4 spaces; the original indentation width is not stored)
    <DEDENT>    -> "\n"
    <STRING>    -> ""          (the literal text was replaced; it cannot be recovered)
    <NUM>       -> "0"         (same: the value is gone)
    " . "       -> "."         (Python operators were spaced out during tokenisation)

The last one is the delicate part: the tokeniser put spaces around every operator, so
"sys . argv" must become "sys.argv" and "x = = 2" is genuinely ambiguous. A conservative
rule is applied: join a known set of punctuation when it stands alone between tokens.

Strings and numbers are NOT recoverable. That is stated in the output rather than papered
over, because a corpus with placeholders instead of literals teaches structure but not values.
"""
import io
import json
import os
import re
import sys
import zipfile

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
ZIP = os.path.join(ROOT, "data", "corpus", "data_minimal.zip")
DEST = os.path.join(ROOT, "data", "corpus", "github_python_decoded.txt")
OUT = os.path.join(RUNS, "v2_n101_reverse_decode.json")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import oc_enc

enc = oc_enc.OCEncoder()

# single-character punctuation that the tokeniser separated with spaces
JOIN = set("()[]{}.,:;=+-*/%<>!&|^~@#'\"")


def decode_line(line, indent="    "):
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
    # rejoin: no space around punctuation, one space between words
    s = ""
    for i, piece in enumerate(out):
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
    # repair the spacing inside multi-char operators that were split
    for a, b in (("  ", " "), (" . ", "."), (" , ", ", "), (" )", ")"), ("( ", "(")):
        s = s.replace(a, b)
    return s


def main():
    print("== n101: reverse-decode GitHub-Python ==")
    if not os.path.exists(ZIP):
        print("   zip missing")
        return

    total_lines = 0
    kept = 0
    unk = 0
    samples = []

    with zipfile.ZipFile(ZIP) as z, io.open(DEST, "w", encoding="utf-8") as fh:
        goods = [i for i in z.infolist()
                 if i.filename.endswith(".good") and i.file_size > 1e6]
        print("   .good files: %d, %.2f GB compressed"
              % (len(goods), sum(i.compress_size for i in goods) / 1e9))

        for info in goods:
            with z.open(info) as src:
                for raw in src:
                    total_lines += 1
                    try:
                        line = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        continue
                    code = decode_line(line.rstrip("\n"))
                    if not code.strip():
                        continue
                    ids = enc.encode(code)
                    u = sum(1 for i in ids if i == enc.unk)
                    unk += u
                    if u == 0:
                        fh.write(code + "\n")
                        kept += 1
                        if len(samples) < 6 and len(code) > 40:
                            samples.append(code.rstrip("\n"))
            if kept > 400000:          # cap the work; 400k programs is ample for a test run
                print("   reached the 400k-line cap, stopping")
                break

    print("\n   transcribed lines : %d" % total_lines)
    print("   kept (zero UNK)   : %d" % kept)
    print("   total UNK tokens  : %d" % unk)
    print("   output            : %s (%.1f MB)"
          % (DEST, os.path.getsize(DEST) / 1e6))

    print("\n== samples of what came back ==")
    for s in samples:
        print("   ---")
        for ln in s.split("\n")[:6]:
            print("   " + ln[:96])

    print("\n== what is NOT recoverable ==")
    print("   string literals -> \"\"   (the text was replaced during tokenisation)")
    print("   numeric values  -> 0    (same)")
    print("   indentation     -> 4 spaces, uniform (the original width is not stored)")
    print("   so the corpus teaches STRUCTURE and NAMING, not concrete values.")
    print("   that is acceptable for syntax, not for learning literals.")

    out = {"lines": total_lines, "kept": kept, "unk": unk,
           "output_mb": round(os.path.getsize(DEST) / 1e6, 1),
           "lossy": {"strings": '-> ""', "numbers": "-> 0",
                     "indent": "-> 4 spaces"}}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    print("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
