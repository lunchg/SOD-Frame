"""n103b: deeper probe of how <INDENT>/<DEDENT> are actually used in the .good streams.

n103 only counts occurrences. A counter is the right fix ONLY if INDENT/DEDENT are balanced
and each one means exactly one level. This probe measures exactly that:

    * raw counts of every structural placeholder
    * per-program net depth (balanced? ends with leftover INDENTs?)
    * consecutive-INDENT / consecutive-DEDENT run lengths
        x1 only  -> one INDENT == one level, use a counter
        x2, x3   -> the tokeniser emitted one INDENT per logical line, not per level
    * what token sits immediately before/after an INDENT or DEDENT
    * whether a DEDENT is ever followed by code before a NEWLINE
        (that is the case where "DEDENT == newline" corrupts a line)
    * whether a DEDENT ever drops below depth 0 (would mean unbalanced)
    * indent-depth histogram
    * verbatim token windows around the markers, to eyeball

Read-only: opens the zip and prints. Writes nothing.
"""
import collections
import os
import sys
import zipfile

ROOT = r"D:\SeaCoT"
ZIP = os.path.join(ROOT, "data", "corpus", "data_minimal.zip")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

STRUCT = ("<NEWLINE>", "<INDENT>", "<DEDENT>", "<STRING>", "<NUM>", "<COMMENT>")


def main():
    print("== n103b: <.good> indentation probe (first %d programs) ==" % N)
    with zipfile.ZipFile(ZIP) as z:
        info = next(i for i in z.infolist()
                    if i.filename.endswith(".good") and i.file_size > 1e6)
        print("   source: %s (%.1f MB raw)" % (info.filename, info.file_size / 1e6))

        raw_counts = collections.Counter()
        depth_hist = collections.Counter()
        indent_prev = collections.Counter()
        indent_next = collections.Counter()
        dedent_prev = collections.Counter()
        dedent_next = collections.Counter()
        balance = collections.Counter()
        run_indent = collections.Counter()
        run_dedent = collections.Counter()
        problems = collections.Counter()
        windows = []
        n = 0

        with z.open(info) as src:
            for raw in src:
                if n >= N:
                    break
                n += 1
                try:
                    line = raw.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                toks = line.split()
                if not toks:
                    continue
                m = len(toks)

                for t in toks:
                    if t in STRUCT:
                        raw_counts[t] += 1

                for i, t in enumerate(toks):
                    if t == "<INDENT>":
                        indent_prev[toks[i - 1] if i else "<BOL>"] += 1
                        indent_next[toks[i + 1] if i + 1 < m else "<EOL>"] += 1
                    elif t == "<DEDENT>":
                        dedent_prev[toks[i - 1] if i else "<BOL>"] += 1
                        dedent_next[toks[i + 1] if i + 1 < m else "<EOL>"] += 1

                # consecutive runs
                i = 0
                while i < m:
                    t = toks[i]
                    if t in ("<INDENT>", "<DEDENT>"):
                        j = i
                        while j < m and toks[j] == t:
                            j += 1
                        (run_indent if t == "<INDENT>" else run_dedent)[j - i] += 1
                        i = j
                    else:
                        i += 1

                # depth walk
                dep = 0
                mind = 0
                for t in toks:
                    if t == "<INDENT>":
                        dep += 1
                        depth_hist[dep] += 1
                    elif t == "<DEDENT>":
                        dep -= 1
                        if dep < mind:
                            mind = dep
                balance[dep] += 1
                if mind < 0:
                    problems["DEDENT drops below depth 0"] += 1
                    if len(windows) < 10:
                        windows.append(("depth<0", " ".join(toks[:24])))

                # is a marker followed by real code before the next NEWLINE?
                bad_indent = bad_dedent = False
                for i, t in enumerate(toks):
                    nxt = toks[i + 1] if i + 1 < m else "<EOL>"
                    if t == "<INDENT>" and nxt not in ("<NEWLINE>", "<INDENT>",
                                                       "<EOL>", "<COMMENT>"):
                        bad_indent = True
                    if t == "<DEDENT>" and nxt not in ("<NEWLINE>", "<DEDENT>", "<EOL>"):
                        bad_dedent = True
                if bad_indent:
                    problems["INDENT followed by code before NEWLINE"] += 1
                if bad_dedent:
                    problems["DEDENT followed by code before NEWLINE"] += 1

                if len(windows) < 8 and ("<INDENT>" in toks or "<DEDENT>" in toks):
                    k = next((i for i, t in enumerate(toks)
                              if t in ("<INDENT>", "<DEDENT>")), 0)
                    lo = max(0, k - 4)
                    tag = "INDENT" if toks[k] == "<INDENT>" else "DEDENT"
                    windows.append((tag + " at %d" % k, " ".join(toks[lo:k + 10])))

        print("\n-- structural token counts over %d programs --" % n)
        for t in STRUCT:
            print("   %-11s %8d" % (t, raw_counts[t]))
        ratio = raw_counts["<INDENT>"] / max(1, raw_counts["<DEDENT>"])
        print("   INDENT / DEDENT ratio: %.4f  (1.0 => balanced)" % ratio)

        print("\n-- token immediately BEFORE an <INDENT> --")
        for k, v in indent_prev.most_common(6):
            print("   %-11s %8d" % (k, v))
        print("-- token immediately AFTER an <INDENT> --")
        for k, v in indent_next.most_common(6):
            print("   %-11s %8d" % (k, v))
        print("-- token immediately BEFORE a <DEDENT> --")
        for k, v in dedent_prev.most_common(6):
            print("   %-11s %8d" % (k, v))
        print("-- token immediately AFTER a <DEDENT> --")
        for k, v in dedent_next.most_common(6):
            print("   %-11s %8d" % (k, v))

        print("\n-- run length of consecutive INDENTs --")
        for k in sorted(run_indent):
            print("   x%d : %8d" % (k, run_indent[k]))
        print("-- run length of consecutive DEDENTs --")
        for k in sorted(run_dedent):
            print("   x%d : %8d" % (k, run_dedent[k]))

        print("\n-- net INDENT-DEDENT depth when the program ends --")
        for k in sorted(balance):
            print("   %+d : %8d  (%.1f%%)"
                  % (k, balance[k], 100.0 * balance[k] / max(1, n)))

        print("\n-- depth reached inside a program --")
        for k in sorted(depth_hist)[:12]:
            print("   depth %2d : %8d" % (k, depth_hist[k]))

        print("\n-- red flags --")
        if not problems:
            print("   none")
        for k, v in problems.most_common():
            print("   %-45s %8d" % (k, v))

        print("\n-- verbatim token windows --")
        for tag, s in windows:
            print("   [%-12s] %s" % (tag, s[:160]))


if __name__ == "__main__":
    main()
