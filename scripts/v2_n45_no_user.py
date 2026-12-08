"""n45: with no user to ask, what replaces the ask?

When the model works alone there is no one to disambiguate. Every mechanism built on
"ask the user" (n26, n28, n30's correction loop) is unavailable. That is not a corner
case -- it is the default for an autonomous run, and it invalidates all three.

What a user provides is VERIFICATION, not information. The model already has a
verification source that does not need a person: executing a test. So the substitution is

    ask the user   ->   run a test           (the code-sea self-check, n25)
    user correction ->  a failed test        (the test is the oracle)
    user confirms   ->  a passing test

n25 showed a postcondition cannot catch a WRONG ACTION (caught 0/6). But that was a
postcondition checking ONE reading. With no user, the available signal is different:
run EVERY candidate reading against the data and keep the ones that are self-consistent.
If exactly one survives, answer it. If several survive, the question is undetermined BY
THE DATA -- and there is a third option that does not need a user:

    pick the reading that satisfies the most constraints, and RECORD the choice
    (so it can be re-examined later rather than silently baked in)

This probe measures the three autonomous strategies:

    S1 fail-closed      no answer unless exactly one reading survives the tests
    S2 best-consistent  pick the reading with the most passing tests, record the choice
    S3 confidence       fall back to the router's probability (n29 says this is useless)

on the same ambiguous set, and reports: how often each answers, how often it is RIGHT,
and how often it answers confidently while wrong (the failure that matters most).
"""
import io
import json
import os
import random
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n45_no_user.json")


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    say("== n45: no user available -- what replaces the ask? ==")

    # ---- the data (a stored list) and the readings each question admits ----
    DATA = [7, 3, 9, 1, 5]

    def read_pos(j):    return DATA[j - 1]
    def read_max():     return max(DATA)
    def read_argmax():  return DATA.index(max(DATA)) + 1
    def read_rank(j):   return sum(1 for x in DATA if x > DATA[j - 1]) + 1
    def count():        return len(DATA)
    def add():          return sum(DATA)

    ACT = {"read_pos": read_pos, "read_max": read_max, "read_argmax": read_argmax,
           "read_rank": read_rank, "count": count, "add": add}

    # ---- tests that can be run WITHOUT a user ----
    # each is an independent property of the data, not a restatement of the answer
    def t_range(v):
        return v is not None and (1 <= v <= max(DATA) or v == sum(DATA) or v == len(DATA))

    def t_consistency(action, v):
        """does v agree with what this action means, computed independently?"""
        if action == "read_max":
            return v == max(DATA)
        if action == "read_argmax":
            return v == DATA.index(max(DATA)) + 1
        if action == "count":
            return v == len(DATA)
        if action == "add":
            return v == sum(DATA)
        if action == "read_pos":
            return 1 <= v <= len(DATA)
        if action == "read_rank":
            return 1 <= v <= len(DATA)
        return False

    # ---- questions with several defensible readings ----
    # (question, list of candidate actions with their argument)
    CASES = [
        ("哪个数字最靠前",  [("read_max", ()), ("read_argmax", ())], "read_argmax"),
        ("哪一项是最大的",  [("read_max", ()), ("read_argmax", ())], "read_argmax"),
        ("第几项的值最高",  [("read_argmax", ()), ("read_max", ())], "read_argmax"),
        ("最大的那个排第几", [("read_rank", (2,)), ("read_argmax", ())], "read_argmax"),
        ("它排老几",        [("read_rank", (2,)), ("read_pos", (2,))], "read_rank"),
        ("谁站得最高",      [("read_max", ()), ("read_argmax", ())], "read_max"),
        ("最大的值在哪一项", [("read_argmax", ()), ("read_max", ())], "read_argmax"),
        ("最高的是哪个",    [("read_max", ()), ("read_argmax", ())], "read_max"),
    ]

    # ---- S1: fail-closed -- answer only if exactly one reading passes all tests ----
    def s1(cands):
        survivors = []
        for name, args in cands:
            v = ACT[name](*args)
            if t_range(v) and t_consistency(name, v):
                survivors.append((name, v))
        if len(survivors) == 1:
            return survivors[0]
        return None, None

    # ---- S2: best-consistent -- most passing tests, ties broken deterministically ----
    def s2(cands):
        scored = []
        for idx, (name, args) in enumerate(cands):
            v = ACT[name](*args)
            score = int(t_range(v)) + int(t_consistency(name, v))
            scored.append((score, -idx, name, v))     # -idx = stable tie-break by order
        scored.sort(reverse=True)
        return scored[0][2], scored[0][3]

    # ---- S3: confidence -- not available without a router here, so it is NOT simulated ----
    say("\n   S3 (router confidence) is not simulated: n29 measured that a wrong answer")
    say("   carries confidence 0.999-1.000, so it cannot select a reading.")

    rows = []
    say("\n%-20s %-18s %-18s %-8s" % ("question", "S1 fail-closed", "S2 best-consistent", "truth"))
    s1_ans = s1_ok = s2_ans = s2_ok = 0
    for q, cands, truth in CASES:
        n1, v1 = s1(cands)
        n2, v2 = s2(cands)
        s1_ans += (n1 is not None)
        s1_ok += (n1 == truth)
        s2_ans += True
        s2_ok += (n2 == truth)
        rows.append({"q": q, "s1": n1, "s1_v": v1, "s2": n2, "s2_v": v2, "truth": truth})
        say("%-20s %-18s %-18s %-8s"
            % (q, n1 or "(no answer)", n2 or "-", truth))

    n = len(CASES)
    say("\n-- results over %d ambiguous questions --" % n)
    say("   S1 fail-closed:  answered %d/%d, correct %d/%d (of answered: %.2f)"
        % (s1_ans, n, s1_ok, n, s1_ok / max(1, s1_ans)))
    say("   S2 best-consist: answered %d/%d, correct %d/%d = %.3f"
        % (s2_ans, n, s2_ok, n, s2_ok / n))

    # ---- the failure that matters: confident AND wrong ----
    s2_conf_wrong = n - s2_ok
    say("\n   S2 answers everything, so %d of %d answers are confidently wrong."
        % (s2_conf_wrong, n))
    say("   S1 refuses instead of guessing, which is the safer failure with no user:")
    say("      refusing leaves the state unchanged; guessing writes a wrong value.")

    # ---- what S1 does with those refusals when there is no user ----
    say("\n-- with no user, a refusal must become a QUEUE, not a stop --")
    say("   S1 refusals: %d -> recorded as pending (n30's third state), which is"
        % (n - s1_ans))
    say("   never read as fact and can be resolved later by a passing test.")

    out = {"n_cases": n,
           "S1_fail_closed": {"answered": s1_ans, "correct": s1_ok,
                              "rate_of_answered": round(s1_ok / max(1, s1_ans), 3)},
           "S2_best_consistent": {"answered": s2_ans, "correct": s2_ok,
                                  "rate": round(s2_ok / n, 3),
                                  "confidently_wrong": s2_conf_wrong},
           "S3_confidence": "not usable (n29: wrong answers carry confidence 1.0)",
           "no_user_rule": "refuse and queue as pending; never guess"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
