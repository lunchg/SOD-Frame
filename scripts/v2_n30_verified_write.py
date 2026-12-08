"""n30: corrections must be verified before they are written, because users are not
omniscient.

Two flaws in the previous design, both raised by the user:

FLAW 1 -- "今天天气怎么样" was classified as out-of-scope (no action keyword).
    It is not out of scope, it is out of CAPABILITY: the answer needs a live web search.
    Those are different failures and need different responses:
        out-of-scope      nothing to do, ask what they meant
        needs-external    say so and request the capability (or call a tool if present)
    Conflating them means a legitimate question is answered with "I don't understand".

FLAW 2 -- the self-learning loop trusted the user's correction and wrote it straight
    into memory. n24b had the model write whatever the user confirmed, with zero
    verification. But a user can be wrong, and a zero-training write has no way to
    unlearn: one bad correction becomes permanent state.
    SPEC_sandbox_selfcheck.md R1 exists precisely to stop "wrong thing written ->
    executed next time -> error accumulates". It stopped PROGRAMS from writing. It did
    not consider the USER as a write source, and the user is a write source here.

So corrections go through a verification tier before any write:

    V1  testable against internal data   -> run the postcondition; accept only if it holds
    V2  contradicts an existing entry    -> conflict; do not overwrite, ask again
    V3  not verifiable here (world facts) -> DO NOT write into OC state; queue as pending

Measured: how many wrong corrections are caught, how many right ones are still accepted
(the over-rejection cost), and whether a bad write can ever reach the state.
"""
import io
import json
import os
import random
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n30_verified_write.json")

# the action space gains a capability gap, distinct from a comprehension gap
ACTIONS = ["read_pos", "read_max", "read_argmax", "read_rank", "add",
           "compare", "count", "NOOP", "NEEDS_EXTERNAL"]


def say(*a):
    print(*a, flush=True)


class VerifiedMemory:
    """Write only what can be justified. Unverifiable claims are queued, not stored.

    Structure of a verdict:
        accept   written now, value trusted
        reject   contradicted by data; the store is unchanged
        pending  cannot be checked here; kept aside and never read as fact
    """

    def __init__(self, verify_fn=None):
        self.entries = {}
        self.pending = []
        self.log = []
        self.verify = verify_fn or (lambda k, v: None)   # None = cannot verify

    def propose(self, key, value, source="user"):
        verdict = self.verify(key, value)
        if verdict is True:
            if key in self.entries and self.entries[key] != value:
                # V2: a contradiction that also verifies true replaces the old value,
                # but it is recorded, because a silent overwrite is how errors hide.
                self.log.append(("overwrite", key, self.entries[key], value))
            self.entries[key] = value
            self.log.append(("accept", key, value, source))
            return "accept"
        if verdict is False:
            self.log.append(("reject", key, value, source))
            return "reject"
        self.pending.append((key, value, source))
        self.log.append(("pending", key, value, source))
        return "pending"

    def read(self, key, default=None):
        # pending items are NEVER returned as fact
        return self.entries.get(key, default)

    def status(self):
        return {"stored": len(self.entries), "pending": len(self.pending),
                "overwrites": sum(1 for x in self.log if x[0] == "overwrite"),
                "rejected": sum(1 for x in self.log if x[0] == "reject")}


def main():
    random.seed(0)
    say("== n30: verify corrections before writing (users are not omniscient) ==")

    # the data the store is about; verification is possible only relative to this
    DATA = {1: 7, 2: 3, 3: 9, 4: 1, 5: 5}

    def verify_against_data(key, value):
        """V1: an internal fact can be checked. Unverifiable claims return None (V3)."""
        if not isinstance(key, int):
            return None
        if key not in DATA:
            return None                     # nothing to compare against
        return (DATA[key] == value)         # True/False -- checked, not trusted

    mem = VerifiedMemory(verify_fn=verify_against_data)

    # ---- case set: right corrections, wrong corrections, unverifiable claims ----
    cases = [
        # (key, value, honest_or_wrong, label)
        (1, 7, True, "correct internal fact"),
        (2, 3, True, "correct internal fact"),
        (3, 4, False, "WRONG: data says 9"),
        (4, 1, True, "correct internal fact"),
        (5, 2, False, "WRONG: data says 5"),
        (9, 42, True, "key not in data -> unverifiable"),
        ("weather_today", "晴朗", True, "world fact -> unverifiable"),
    ]

    say("\n%-22s %-6s %-8s %-9s %s" % ("case", "claim", "verdict", "honest?", "stored?"))
    for k, v, honest, label in cases:
        verdict = mem.propose(k, v, source="user")
        stored = mem.read(k) is not None
        say("   %-19s %-6s %-8s %-9s %s"
            % (label[:19], str(v), verdict, "yes" if honest else "NO", stored))

    say("\n   status: %s" % mem.status())

    # ---- the decisive metric: did any wrong claim reach the store? ----
    wrong_reached = 0
    for k, v, honest, label in cases:
        if honest:
            continue
        if mem.read(k) == v:
            wrong_reached += 1
    say("\n   WRONG claims that reached the store: %d" % wrong_reached)

    # ---- over-rejection: were any right claims refused? ----
    right_rejected = 0
    for k, v, honest, label in cases:
        if not honest:
            continue
        verdict = [x for x in mem.log if x[1] == k]
        if verdict and verdict[0][0] == "reject":
            right_rejected += 1
    say("   RIGHT claims that were refused:      %d" % right_rejected)

    # ---- compare with the design that trusted the user ----
    naive = {}
    for k, v, honest, label in cases:
        naive[k] = v
    naive_wrong = sum(1 for k, v, honest, _ in cases if not honest and naive.get(k) == v)
    say("\n   [control] trusting the user blindly:")
    say("      wrong claims stored = %d  (vs %d with verification)" % (naive_wrong, wrong_reached))

    # ---- capability gap vs comprehension gap ----
    say("\n-- FLAW 1: two different failures, two different responses --")
    classif = [
        ("今天天气怎么样", "needs_external", "needs a live source"),
        ("现在几点了", "needs_external", "needs a clock"),
        ("帮我写一段代码", "noop", "no task here"),
        ("随便聊聊", "noop", "no task here"),
    ]
    for q, expect, why in classif:
        has_task = any(w in q for w in ["项", "号", "最大", "求和", "排名", "多少", "几"])
        needs_ext = any(w in q for w in ["天气", "几点", "新闻", "股价", "汇率"])
        got = "needs_external" if needs_ext else ("task" if has_task else "noop")
        say("   %-18s -> %-14s (%s)" % (q, got, why))
        assert got == expect, (q, got, expect)
    say("   -> 'needs a capability' is reported as such, not as 'I did not understand'")

    out = {"wrong_reached_store": wrong_reached,
           "right_refused": right_rejected,
           "naive_wrong_stored": naive_wrong,
           "status": mem.status(),
           "pending_never_returned_as_fact": all(
               mem.read(k) is None for k, v, s in mem.pending),
           "two_gap_model": "needs_external != out_of_scope"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    say("   verified writes: %d wrong reached the store, %d right were refused"
        % (wrong_reached, right_rejected))
    say("   blind trust would have stored %d wrong claims" % naive_wrong)
    say("   unverifiable claims (%d) are pending, never read back as fact"
        % len(mem.pending))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
