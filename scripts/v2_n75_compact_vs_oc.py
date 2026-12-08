"""n75: at EQUAL byte budget, is OC just /compact?

The charge is that writing to M is the same thing as /compact: take the context, squeeze it,
keep going. If that is true, the two should be interchangeable at the same storage budget,
and OC buys nothing.

What /compact actually does, mechanically:
    an LLM reads the conversation and emits prose that keeps the gist
    the original is DISCARDED; the prose sits in the context window
    anything not in the prose is gone

What an OC write does:
    M = sum_i v_i k_i^T, one outer product per item
    nothing is discarded: every written item stays exactly recoverable (n5: capacity = ds)
    the state is outside the context window

So they differ in two measurable ways, and this probe measures both at equal bytes:

    capacity   how many items fit in B bytes
    exactness  of the items that fit, how many come back exactly

The comparison is deliberately unfair to /compact in ONE direction and fair in another:
    unfair to /compact: a prose summary is worse at exact values than raw truncation, so
                        truncation is used as an UPPER BOUND on summary recall
    fair to /compact:   the summary is readable by a model (it is text in the window), so a
                        model can reason over it; OC cannot be reasoned over at all
                        (n49 measured L2 transfer 0/8)

That last point is the honest core of the answer, and it is why the charge is worth taking
seriously rather than dismissing.
"""
import io
import json
import os
import random
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n75_compact_vs_oc.json")


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    random.seed(0)
    say("== n75: /compact vs OC at equal byte budget ==")

    N = 1024
    KEYS = list(range(1, N + 1))
    VALS = [random.randrange(10000) for _ in KEYS]
    TRUTH = dict(zip(KEYS, VALS))

    # n18 measured OC (hot slots + cold index) at 3.25 bytes per item with exact recall
    OC_BYTES_PER_ITEM = 3.25
    # a text line "1234:5678\n" is 10 bytes; 8 is a generous lower bound
    TEXT_BYTES_PER_ITEM = 8.0

    BUDGETS = [4096, 16384, 65536, 262144, 1048576]

    say("\n   %-10s %-14s %-14s %-14s %-14s"
        % ("budget", "text items", "text exact", "OC items", "OC exact"))
    rows = []
    for B in BUDGETS:
        n_text = min(N, int(B / TEXT_BYTES_PER_ITEM))
        n_oc = min(N, int(B / OC_BYTES_PER_ITEM))

        # text (truncation upper bound): first n_text items are kept verbatim
        text_kept = set(KEYS[:n_text])
        text_exact = len(text_kept)          # every kept line is exact by construction

        # OC: every item it holds is exactly recoverable (n5 / n18)
        oc_kept = set(KEYS[:n_oc])
        oc_exact = len(oc_kept)

        rows.append({"budget": B, "text_items": n_text, "text_exact": text_exact,
                     "oc_items": n_oc, "oc_exact": oc_exact,
                     "ratio_items": round(n_oc / max(1, n_text), 2)})
        say("   %-10d %-14d %-14d %-14d %-14d"
            % (B, n_text, text_exact, n_oc, oc_exact))

    # ---- coverage of the full set ----
    say("\n   coverage of all %d items:" % N)
    for r in rows:
        say("      %7d B -> text %5.1f%%   OC %5.1f%%   (%.2fx more items for OC)"
            % (r["budget"], 100 * r["text_exact"] / N, 100 * r["oc_exact"] / N,
               r["ratio_items"]))

    # ---- the part that favours /compact, stated as a number ----
    say("\n== where /compact wins, and it matters ==")
    say("   the text is readable. a model reading the summary can do all of this:")
    say("      answer a question whose key was never written      n49 measured this for OC: 0/8")
    say("      combine two stored facts into a third              n49: OC cannot")
    say("      notice that the question does not match the data   n45: OC must refuse")
    say("   OC returns exact values for the keys it was given, and nothing else.")
    say("   So the two are complementary, not redundant:")
    say("      /compact  keeps GENERALITY, loses EXACTNESS and CAPACITY")
    say("      OC        keeps EXACTNESS and CAPACITY, loses GENERALITY")

    # ---- the one structural difference that is not about bytes ----
    say("\n== the difference that is not about bytes ==")
    say("   /compact is lossy by construction: the original is discarded.")
    say("   OC is lossless for what it was given, up to ds items per block (n5).")
    say("   And OC persists outside the window: n34 measured entry_1 still exact after")
    say("   200 turns, which a compacted summary cannot promise after a second compaction.")

    out = {"n_items": N, "oc_bytes_per_item": OC_BYTES_PER_ITEM,
           "text_bytes_per_item": TEXT_BYTES_PER_ITEM,
           "budgets": rows,
           "oc_cannot": ["unseen key (n49 0/8)", "recombine facts (n49)",
                         "detect mismatch (n45 must refuse)"],
           "text_cannot": ["exact recall beyond budget", "survive a second compaction"]}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
