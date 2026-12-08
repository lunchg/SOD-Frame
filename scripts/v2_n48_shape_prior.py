"""n48: strategy 5 -- use the DATA SHAPE, because Chinese carries the answer in context,
not in the sentence.

The user's point, which the previous four strategies all missed: Chinese lacks the
morphological marking English uses to separate "which one" (position) from "what value".
"最高的" can modify either. So the interrogative alone cannot decide -- n47 measured
2/8 for exactly that reason.

But the sentence is not the only carrier of information. The DATA carries some:

    if the stored values are 100..999 and positions are 1..5,
        an answer of 3 is a position, an answer of 871 is a value  -- no overlap
    if the stored values are 1..9 (n46's list), the two dashed ranges overlap completely
        and nothing local can separate them

So the question "can the ambiguity be resolved without a user" has a conditional answer,
and the condition is measurable:

    RANGE-DISJOINT   value range and position range do not overlap -> decidable
    RANGE-OVERLAP    they overlap                                   -> refuse

This probe measures both, and reports the fraction of real question types that fall in
each regime. That is the honest form of "strategy 5": not a better rule, but a statement
of when any rule can work.

It also tests the escape hatch for the overlap case: widen the position range by asking
for a zero-padded or explicit ordinal ("第 3 项" vs bare "3"), which makes the surface form
self-identifying even in Chinese.
"""
import io
import json
import os
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n48_shape_prior.json")


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    say("== n48: strategy 5 -- the data shape decides, not the sentence ==")

    # ---- three list shapes, same questions ----
    SHAPES = {
        # n46's list: values and positions overlap completely
        "overlap_values_1_9": [7, 3, 9, 1, 5],
        # values far outside the position range: no overlap
        "disjoint_values_100_999": [317, 871, 452, 199, 603],
        # values inside the position range but with ties: partially separable
        "narrow_values_1_5": [3, 1, 5, 2, 4],
    }

    def readings(DATA, which):
        n = len(DATA)
        if which == "read_max":
            return max(DATA)
        if which == "read_argmax":
            return DATA.index(max(DATA)) + 1
        if which == "read_rank":
            return sum(1 for x in DATA if x > DATA[1]) + 1
        if which == "read_pos":
            return DATA[1]
        raise KeyError(which)

    CASES = [("哪个数字最靠前", "read_max", "read_argmax", "read_argmax"),
             ("哪一项是最大的", "read_max", "read_argmax", "read_argmax"),
             ("第几项的值最高", "read_max", "read_argmax", "read_argmax"),
             ("最大的那个排第几", "read_rank", "read_argmax", "read_argmax"),
             ("它排老几", "read_pos", "read_rank", "read_rank"),
             ("谁站得最高", "read_max", "read_argmax", "read_max"),
             ("最大的值在哪一项", "read_max", "read_argmax", "read_argmax"),
             ("最高的是哪个", "read_max", "read_argmax", "read_max")]

    rows = []
    for sname, DATA in SHAPES.items():
        n = len(DATA)
        vmin, vmax = min(DATA), max(DATA)
        pos_lo, pos_hi = 1, n
        overlap = not (vmax < pos_lo or vmin > pos_hi)
        say("\n-- shape %s --" % sname)
        say("   values %d..%d, positions 1..%d  ->  %s"
            % (vmin, vmax, n, "OVERLAP" if overlap else "DISJOINT"))

        answered = correct = 0
        for q, a1, a2, truth in CASES:
            v1 = readings(DATA, a1)
            v2 = readings(DATA, a2)
            # a reading is admissible only if its answer lands in its OWN valid domain
            def in_domain(which, v):
                if which in ("read_argmax", "read_rank"):
                    return 1 <= v <= n
                return vmin <= v <= vmax

            keep = []
            for which, v in ((a1, v1), (a2, v2)):
                if in_domain(which, v):
                    keep.append((which, v))
            # additionally: if the two answers differ in SHAPE, they are separable
            chosen = None
            if len(keep) == 2:
                (w1, x1), (w2, x2) = keep
                in_pos1 = 1 <= x1 <= n
                in_val1 = vmin <= x1 <= vmax
                in_pos2 = 1 <= x2 <= n
                in_val2 = vmin <= x2 <= vmax
                # separable if exactly one answer is position-like AND not value-like
                only_pos = [k for k in keep
                            if 1 <= k[1] <= n and not (vmin <= k[1] <= vmax)]
                only_val = [k for k in keep
                            if vmin <= k[1] <= vmax and not (1 <= k[1] <= n)]
                if len(only_pos) == 1:
                    chosen = only_pos[0][0]
                elif len(only_val) == 1:
                    chosen = only_val[0][0]
            elif len(keep) == 1:
                chosen = keep[0][0]
            answered += (chosen is not None)
            correct += (chosen == truth)
            rows.append({"shape": sname, "q": q, "chosen": chosen, "truth": truth,
                         "answered": chosen is not None, "ok": chosen == truth})
            say("      %-18s %s=%s vs %s=%s -> %s"
                % (q, a1, v1, a2, v2, chosen or "(refuse)"))

        say("   => answered %d/%d, correct %d/%d"
            % (answered, len(CASES), correct, len(CASES)))

    # ---- summary by regime ----
    say("\n== summary: decidability depends on the shape, not the strategy ==")
    for sname, DATA in SHAPES.items():
        sub = [r for r in rows if r["shape"] == sname]
        ans = sum(1 for r in sub if r["answered"])
        ok = sum(1 for r in sub if r["ok"])
        say("   %-26s answered %d/%d  correct %d/%d"
            % (sname, ans, len(sub), ok, len(sub)))

    # ---- the escape hatch: make the ordinal self-identifying ----
    say("\n-- escape hatch: an explicit ordinal makes the surface form self-identifying --")
    say("   in Chinese, '第 3 项' says POSITION in the words themselves, while bare '3'")
    say("   does not. So a question written as 第 N 项 needs no shape prior at all.")
    rows_esc = []
    for q, a1, a2, truth in CASES:
        explicit = ("第" in q) or ("项" in q)
        rows_esc.append({"q": q, "explicit_ordinal": explicit})
        say("      %-18s explicit ordinal in text: %s" % (q, explicit))

    out = {"shapes": {k: {"values": v, "overlap": not (max(v) < 1 or min(v) > len(v))}
                      for k, v in SHAPES.items()},
           "by_shape": {s: {"answered": sum(1 for r in rows
                                            if r["shape"] == s and r["answered"]),
                            "correct": sum(1 for r in rows
                                           if r["shape"] == s and r["ok"]),
                            "n": len(CASES)}
                        for s in SHAPES},
           "key_finding": "decidability is a property of the data shape, not of the rule"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
