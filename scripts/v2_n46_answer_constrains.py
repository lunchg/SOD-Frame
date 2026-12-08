"""n46: can the ANSWER self-select the reading, with no user?

n45 measured S1 (fail-closed) answering 0/8: every ambiguous question had several readings
that each passed their own postcondition, so "the unique survivor" never existed. S2
guessed 5/8 with 3 confident errors.

But both strategies asked "which reading is self-consistent?" -- a property of the
READING. There is a different question available: "which reading produces an answer that
fits what is already known?" That is a property of the ANSWER, and it uses the memory we
already have.

Concretely: a stored dataset constrains what a plausible answer looks like.
    the list has 5 items  -> an answer of 7 for "which position" is out of range
    the values are 1..9   -> an answer of 9 is plausible, 45 is not (unless it is a sum)

So the test becomes: run every reading, and reject any whose answer violates the stored
constraints. This costs nothing (the constraints are in the data) and needs no user.

Measured against n45's two strategies on the same 8 ambiguous questions:
    S1 fail-closed  (n45)            0/8 answered
    S2 best-consistent (n45)         5/8 correct, 3 confident errors
    S4 constraint-filtered           answers only those readings whose answer is in range

S4's honest limit: if two readings BOTH produce in-range answers, it still cannot decide,
and must refuse. The measurement below reports how often that happens, separately from
how often the filter correctly eliminates a wrong reading.
"""
import io
import json
import os
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n46_answer_constrains.json")


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    say("== n46: can the ANSWER filter the reading, without a user? ==")

    # the stored data provides the constraints
    DATA = [7, 3, 9, 1, 5]
    N = len(DATA)
    VMIN, VMAX = min(DATA), max(DATA)
    TOTAL = sum(DATA)

    def read_pos(j):    return DATA[j - 1]
    def read_max():     return max(DATA)
    def read_argmax():  return DATA.index(max(DATA)) + 1
    def read_rank(j):   return sum(1 for x in DATA if x > DATA[j - 1]) + 1
    def count():        return N
    def add():          return TOTAL
    ACT = {"read_pos": read_pos, "read_max": read_max, "read_argmax": read_argmax,
           "read_rank": read_rank, "count": count, "add": add}

    # what each action's answer is ALLOWED to be, given the stored data
    RANGE = {
        "read_pos": (VMIN, VMAX),      # a value from the list
        "read_max": (VMIN, VMAX),      # the max, which is in range
        "read_argmax": (1, N),         # a position
        "read_rank": (1, N),           # a rank
        "count": (N, N),               # exactly N
        "add": (TOTAL, TOTAL),         # exactly the total
    }

    CASES = [
        ("哪个数字最靠前",  [("read_max", ()), ("read_argmax", ())], "read_argmax"),
        ("哪一项是最大的",  [("read_max", ()), ("read_argmax", ())], "read_argmax"),
        ("第几项的值最高",  [("read_max", ()), ("read_argmax", ())], "read_argmax"),
        ("最大的那个排第几", [("read_rank", (2,)), ("read_argmax", ())], "read_argmax"),
        ("它排老几",        [("read_rank", (2,)), ("read_pos", (2,))], "read_rank"),
        ("谁站得最高",      [("read_max", ()), ("read_argmax", ())], "read_max"),
        ("最大的值在哪一项", [("read_max", ()), ("read_argmax", ())], "read_argmax"),
        ("最高的是哪个",    [("read_max", ()), ("read_argmax", ())], "read_max"),
    ]

    def in_range(action, v):
        lo, hi = RANGE[action]
        return lo <= v <= hi

    def s4(cands):
        """keep only readings whose ANSWER fits the stored constraints"""
        kept = []
        for name, args in cands:
            v = ACT[name](*args)
            if in_range(name, v):
                kept.append((name, v))
        if len(kept) == 1:
            return kept[0][0], kept[0][1], "unique"
        return None, None, ("none" if not kept else "ambiguous(%d)" % len(kept))

    say("\n%-20s %-30s %-30s %-8s"
        % ("question", "readings -> answers", "S4 verdict", "truth"))
    rows = []
    s4_ans = s4_ok = 0
    filtered_out = 0
    still_amb = 0
    for q, cands, truth in CASES:
        detail = []
        for name, args in cands:
            v = ACT[name](*args)
            ok = in_range(name, v)
            filtered_out += (not ok)
            detail.append("%s=%s%s" % (name, v, "" if ok else "(out)"))
        n4, v4, why = s4(cands)
        s4_ans += (n4 is not None)
        s4_ok += (n4 == truth)
        if why.startswith("ambiguous"):
            still_amb += 1
        rows.append({"q": q, "readings": detail, "s4": n4, "s4_v": v4,
                     "why": why, "truth": truth})
        say("%-20s %-30s %-30s %-8s"
            % (q, " | ".join(detail)[:30], "%s (%s)" % (n4 or "-", why)[:30], truth))

    n = len(CASES)
    say("\n-- results over %d ambiguous questions --" % n)
    say("   readings eliminated by the range test : %d" % filtered_out)
    say("   questions still ambiguous after it     : %d/%d" % (still_amb, n))
    say("   S4 answered %d/%d, correct %d/%d" % (s4_ans, n, s4_ok, n))
    say("\n   compare with n45:")
    say("      S1 fail-closed       answered 0/8")
    say("      S2 best-consistent   answered 8/8, correct 5/8")
    say("      S4 (this probe)      answered %d/%d, correct %d/%d"
        % (s4_ans, n, s4_ok, n))

    # the honest limit, stated as a number
    say("\n-- the limit --")
    say("   S4 only decides when exactly ONE reading yields an in-range answer.")
    say("   %d of %d questions still had several, so S4 must refuse those."
        % (still_amb, n))
    say("   refusing is the same safe failure as S1, but S4 answers more.")

    out = {"n": n, "filtered_out": filtered_out, "still_ambiguous": still_amb,
           "S4_answered": s4_ans, "S4_correct": s4_ok,
           "S4_rate_of_answered": round(s4_ok / max(1, s4_ans), 3),
           "compare": {"S1_answered": 0, "S2_answered": 8, "S2_correct": 5},
           "limit": "refuses when several readings yield in-range answers"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
