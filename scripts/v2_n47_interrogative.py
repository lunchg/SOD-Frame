"""n47: interrogatives decide value vs position. A separate axis the lexicons missed.

n45 and n46 failed for the same reason: they compared READINGS, but the two readings in
every ambiguous case were a VALUE reading and a POSITION reading, and value/position are
not competing answers -- they are answers to different QUESTION TYPES.

The data makes this explicit:

    "哪个数字最靠前"    asks WHICH  -> a position
    "最大的那个排第几"  asks 第几   -> a position
    "谁站得最高"        asks 谁     -> ambiguous in Chinese, but the data says value
    "最大的值是多少"    asks 多少   -> a value

So the missing axis is the INTERROGATIVE, and it is a closed, tiny set:

    value-type      : 多少 / 是什么 / 的值 / 几(个/项) when counting
    position-type   : 哪个 / 哪一项 / 第几 / 排第几 / 哪个位置 / 在哪一项

This is decidable with a word list -- no gradients, no user. It is the same class of trick
as n43's digit reading: an exact quantity that lives in the text and was being regressed
instead of read.

Measured against the three earlier strategies on the same 8 questions:
    S1 fail-closed (n45)       0/8
    S2 best-consistent (n45)   5/8
    S4 answer-range (n46)      0/8
    S5 interrogative axis      answer the reading whose TYPE matches the interrogative
"""
import io
import json
import os
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n47_interrogative.json")

# closed sets, deliberately small and inspectable
POSITION_WORDS = ["哪个", "哪一项", "哪项", "第几", "排第几", "哪个位置", "在哪一项",
                  "在哪", "哪个数最", "排在第几", "第几位", "哪个是最大"]
VALUE_WORDS = ["多少", "是什么", "的值", "值是多少", "等于多少", "几项的值",
               "总和", "加起来是"]
# 谁 is genuinely ambiguous in Chinese; the data decides. Kept separate so the probe
# reports it instead of silently picking one.
WHO_WORDS = ["谁"]


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    say("== n47: the interrogative decides value vs position ==")

    DATA = [7, 3, 9, 1, 5]
    N = len(DATA)

    def read_pos(j):    return DATA[j - 1]
    def read_max():     return max(DATA)
    def read_argmax():  return DATA.index(max(DATA)) + 1
    def read_rank(j):   return sum(1 for x in DATA if x > DATA[j - 1]) + 1
    ACT = {"read_pos": read_pos, "read_max": read_max,
           "read_argmax": read_argmax, "read_rank": read_rank}

    # which actions produce a POSITION, which produce a VALUE
    IS_POSITION = {"read_pos": False, "read_max": False,
                   "read_argmax": True, "read_rank": True}

    def q_type(q):
        pos = any(w in q for w in POSITION_WORDS)
        val = any(w in q for w in VALUE_WORDS)
        who = any(w in q for w in WHO_WORDS)
        if who and not pos and not val:
            return "who"
        if pos and not val:
            return "position"
        if val and not pos:
            return "value"
        if pos and val:
            return "both"
        return "unknown"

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

    say("\n%-20s %-10s %-22s %-8s %-6s"
        % ("question", "qtype", "S5 answer", "truth", "ok"))
    rows = []
    answered = correct = 0
    for q, cands, truth in CASES:
        t = q_type(q)
        chosen = None
        if t == "position":
            want_pos = True
        elif t == "value":
            want_pos = False
        else:
            want_pos = None
        if want_pos is not None:
            keep = [(n, a) for n, a in cands if IS_POSITION[n] == want_pos]
            if len(keep) == 1:
                chosen = keep[0][0]
        ok = (chosen == truth)
        answered += (chosen is not None)
        correct += ok
        rows.append({"q": q, "qtype": t, "chosen": chosen, "truth": truth, "ok": ok})
        say("%-20s %-10s %-22s %-8s %-6s"
            % (q, t, chosen or "(refuse)", truth, "Y" if ok else "N"))

    n = len(CASES)
    say("\n-- results over %d ambiguous questions --" % n)
    say("   S5 answered %d/%d, correct %d/%d" % (answered, n, correct, n))
    say("\n   comparison:")
    say("      S1 fail-closed (n45)      answered 0/8")
    say("      S2 best-consistent (n45)  answered 8/8, correct 5/8")
    say("      S4 answer-range (n46)     answered 0/8")
    say("      S5 interrogative (here)   answered %d/8, correct %d/8" % (answered, correct))

    # ---- the honest limit ----
    both = [r for r in rows if r["qtype"] in ("both", "who", "unknown")]
    say("\n-- the limit --")
    say("   %d of %d questions are not decided by the interrogative alone" % (len(both), n))
    for r in both:
        say("      %-20s qtype=%s -> %s (truth %s)"
            % (r["q"], r["qtype"], r["chosen"] or "(refuse)", r["truth"]))
    say("   those still need another signal; S5 refuses them rather than guessing.")

    # ---- false-ask check: does the axis hurt CLEAR questions? ----
    say("\n-- does the axis misroute clearly-typed questions? --")
    CLEAR = [("最大的值是多少", "value", False), ("第 3 项的值是什么", "value", False),
             ("总共几项", "value", False), ("第 2 项是哪个", "position", True),
             ("排序后第 1 位是哪个", "position", True)]
    mis = 0
    for q, expect_t, expect_pos in CLEAR:
        t = q_type(q)
        want = {"value": False, "position": True}.get(t)
        bad = (want != expect_pos)
        mis += bad
        say("      %-22s type=%-9s expected %-9s %s"
            % (q, t, "position" if expect_pos else "value", "MIS" if bad else "ok"))
    say("   misrouted: %d/%d" % (mis, len(CLEAR)))

    out = {"n": n, "answered": answered, "correct": correct,
           "rate_of_answered": round(correct / max(1, answered), 3),
           "undecided": [r["q"] for r in both],
           "clear_misrouted": mis, "clear_n": len(CLEAR),
           "compare": {"S1": "0/8", "S2": "5/8", "S4": "0/8",
                       "S5": "%d/%d correct" % (correct, n)}}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
