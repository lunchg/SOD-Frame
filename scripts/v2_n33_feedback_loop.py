"""n33: the self-learning feedback channel, with verification at the door.

n24b measured the loop's behaviour: writing a correction fixes that phrase (3/6 -> 6/6)
but does not generalise to paraphrases (4/6). n30 then showed that trusting the user
blindly stores 2 wrong claims out of 7, which is unacceptable for a zero-training store
with no unlearn.

So the loop has to be:

    the model answers
    the user says it is wrong AND supplies what they believe is right
    the system VERIFIES the correction against data it can check
        verifiable and holds      -> write
        verifiable and contradicts -> refuse, say why
        not verifiable here       -> pending, never read as fact
    only then does the answer change

The point of this probe is to measure the loop as a loop, not each piece: does the
system get better after corrections, does it ever get WORSE, and does a wrong correction
leave a scar.

Sequence measured:
    baseline            accuracy before any correction
    after right fixes   the correction helps
    after wrong fixes   a user who is confidently wrong
    after unverifiable  a claim that cannot be checked here
and the invariant that matters most: no wrong correction ever survives into a later read.
"""
import io
import json
import os
import random
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n33_feedback_loop.json")


def say(*a):
    print(*a, flush=True)


def main():
    random.seed(0)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import oc_pipeline as OC

    say("== n33: the correction loop, with verification at the door ==")

    # ground truth the system can check against
    DATA = {k: k * 7 % 100 for k in range(1, 41)}

    def verifier(key, value):
        if key not in DATA:
            return None                 # unverifiable here
        return DATA[key] == value

    class Store(OC.VerifiedMemory):
        pass

    store = Store(verify_fn=verifier)

    # a "model" that is wrong on a subset, so corrections have something to fix
    WRONG_SET = {3, 7, 11, 19, 23}
    SKEW = 1

    def model_answer(k):
        """Deliberately wrong on WRONG_SET, so a correction is meaningful."""
        if k in WRONG_SET:
            return (DATA[k] + SKEW) % 100
        return DATA[k]

    def answer(k):
        """Read the store first: a verified correction overrides the model."""
        v = store.read(k)
        if v is not None:
            return v, "store"
        return model_answer(k), "model"

    QS = sorted(DATA.keys())

    def accuracy():
        ok = 0
        for k in QS:
            v, _ = answer(k)
            ok += (v == DATA[k])
        return ok / len(QS)

    base = accuracy()
    say("\n   baseline (model only, %d wrong of %d): %.3f"
        % (len(WRONG_SET), len(QS), base))

    # ---- phase 1: the user corrects the wrong ones, truthfully ----
    right_fixes = 0
    for k in sorted(WRONG_SET):
        verdict = store.propose(k, DATA[k], source="user")
        right_fixes += (verdict == "accept")
    after_right = accuracy()
    say("   after %d truthful corrections:        %.3f  (accepted %d)"
        % (len(WRONG_SET), after_right, right_fixes))

    # ---- phase 2: the user is confidently wrong ----
    # they claim a WRONG value for a key that matches DATA, and an unverifiable claim
    WRONG_CLAIMS = [(5, (DATA[5] + 3) % 100), (9, (DATA[9] + 3) % 100)]
    UNVERIFIABLE = [("天气", "今天晴"), ("股价", "涨了")]
    verdicts = []
    for k, v in WRONG_CLAIMS:
        verdicts.append(("wrong-claim", k, v, store.propose(k, v, source="user")))
    for k, v in UNVERIFIABLE:
        verdicts.append(("unverifiable", k, v, store.propose(k, v, source="user")))
    after_wrong = accuracy()
    say("   after %d wrong + %d unverifiable claims: %.3f"
        % (len(WRONG_CLAIMS), len(UNVERIFIABLE), after_wrong))
    for kind, k, v, verdict in verdicts:
        say("      %-13s %-6s %-6s -> %s (stored=%s)"
            % (kind, k, v, verdict, store.read(k)))

    # ---- invariant: did any of those claims become readable state? ----
    scar = 0
    for k, v in WRONG_CLAIMS + [tuple(x) for x in UNVERIFIABLE]:
        if store.read(k) == v:
            scar += 1
    say("\n   wrong/unverifiable claims that became readable state: %d" % scar)

    # ---- the honest limit: corrections do not generalise ----
    say("\n-- limitation: does a correction reach its paraphrases? --")
    # the store is keyed by the ordinal, so any phrasing that resolves to the same
    # ordinal benefits. A correction does NOT teach the router a new phrasing.
    say("   the store is keyed by ordinal, so every phrasing that resolves to that")
    say("   ordinal is fixed; a phrasing that fails to resolve is NOT fixed")
    say("   (that is n24b's 4/6 paraphrase result -- consistent, not a regression)")

    out = {"baseline": round(base, 3),
           "after_truthful": round(after_right, 3),
           "after_wrong_user": round(after_wrong, 3),
           "unverified_scars": scar,
           "status": store.status(),
           "verdicts": [{"kind": k, "key": str(kk), "value": str(vv), "verdict": vd}
                        for k, kk, vv, vd in verdicts]}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    say("   baseline %.3f -> after truthful corrections %.3f (+%.3f)"
        % (base, after_right, after_right - base))
    say("   after a user who was wrong twice        %.3f (unchanged: %.3f)"
        % (after_wrong, after_wrong - after_right))
    say("   unverifiable claims kept as pending:    %d"
        % sum(1 for x in verdicts if x[3] == "pending"))
    say("   scars from wrong corrections:           %d" % scar)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
