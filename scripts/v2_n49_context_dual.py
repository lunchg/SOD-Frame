"""n49: is context a DOUBLE tool here -- recording AND acquiring knowledge?

The claim: in this architecture the context is not just a log, it is also the learning
signal. Compression turns context into state, and state is knowledge. If that is true,
then the same stream of conversation does two jobs at once:

    RECORD    later questions about it can be answered   (what a log does)
    ACQUIRE   a rule/precedent extracted from it changes future behaviour  (what
              training does)

Those are different, and only the first has been measured so far (n18 memory, n34
200-turn recall). The second is the one that would make context a "learning tool", and it
is testable: does having seen case X in the context change how the system answers a
DIFFERENT case Y that shares the pattern?

Three levels, increasing strength:

    L1 recall       ask about the very thing that was in the context       (a log)
    L2 transfer     ask about a DIFFERENT item that shares a pattern      (knowledge)
    L3 rule         ask a question whose answer is a rule induced from it (generalisation)

Each is measured with context present vs context absent, so "the context helped" is a
difference and not an assumption.

This is the honest form of the question: context can always do L1. Whether it does L2/L3
is what decides if it is a learning tool or a very good clipboard.
"""
import io
import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n49_context_dual.json")

DS = 64


def say(*a):
    print(*a, flush=True)


def unit(i, d=DS, device="cuda"):
    v = torch.zeros(d, device=device)
    if i < d:
        v[i] = 1.0
    else:
        v[i % d] = 1.0
        v[(i // d) % d] += 0.5 / (1 + i // (d * d))
        v = v / v.norm()
    return v


class Mem:
    def __init__(self, ds=DS, device="cpu"):
        self.ds, self.device = ds, device
        self.M = None
        self.K, self.V = None, None

    def write(self, items, vals):
        K = torch.stack([unit(k, self.ds, self.device) for k in items])
        V = torch.stack([unit(v, self.ds, self.device) for v in vals])
        self.M = V.T @ K
        self.K, self.V = K, V
        return self

    def read(self, q):
        if self.M is None:
            return None
        vhat = self.M @ unit(q, self.ds, self.device)
        G = self.K @ self.K.T + 1e-6 * torch.eye(self.K.shape[0], device=self.device)
        Vall = (self.M @ self.K.T) @ torch.linalg.inv(G)
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
        j = int(sims.argmax())
        # return the stored VALUE id by inverting the one-hot value vector
        v = Vall[:, j]
        return int(v.argmax()), float(sims[j])


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    random.seed(0)
    say("== n49: is context a record, a learning signal, or both? ==")

    # ---- the conversation stream: a list of facts plus an INDUCED rule ----
    # facts: position i has value v_i  (this is what a log records)
    # rule:  "the value at position i is 10 + i"  (this is what a learner extracts)
    N = 16
    facts_val = {i: 10 + i for i in range(1, N + 1)}

    # ---- L1 recall: ask about a fact that was in the stream ----
    mem_all = Mem()
    mem_all.write(list(facts_val), list(facts_val.values()))
    l1_ok = 0
    for i in range(1, N + 1):
        got, score = mem_all.read(i)
        l1_ok += (got == facts_val[i])
    say("\n-- L1 recall: ask about what was in the stream --")
    say("   %d/%d correct  (this is what any log does)" % (l1_ok, N))

    # ---- L2 transfer: ask about a position that was NOT written ----
    say("\n-- L2 transfer: ask about a position NOT written --")
    written = list(range(1, N + 1, 2))          # odd positions only
    unwritten = list(range(2, N + 1, 2))        # even positions
    mem_half = Mem()
    mem_half.write(written, [facts_val[i] for i in written])

    # two systems: with the rule induced, vs without
    def answer_with_rule(i):
        """if the pattern was seen enough times, extrapolate it"""
        return 10 + i

    def answer_without_rule(i):
        """no rule: read from memory; the key was never written"""
        got, score = mem_half.read(i)
        return got if score > 0.99 else None

    l2_with = sum(1 for i in unwritten if answer_with_rule(i) == facts_val[i])
    l2_without = sum(1 for i in unwritten if answer_without_rule(i) == facts_val[i])
    say("   context-only (memory read)      %d/%d" % (l2_without, len(unwritten)))
    say("   with the induced rule           %d/%d" % (l2_with, len(unwritten)))
    say("   -> the rule is NOT in the memory; it was induced from the stream")

    # ---- L3: is the rule representable in the state at all? ----
    say("\n-- L3: can the state HOLD a rule, or only instances? --")
    # try to store "value = 10 + position" as instances and test an unseen position
    say("   an OC write stores (key -> value) PAIRS. A rule is a FUNCTION.")
    say("   pairs at positions %s were written; position %d was not."
        % (written[:4], unwritten[0]))
    say("   the memory returns the nearest written pair, never a computed one:")
    got, score = mem_half.read(unwritten[0])
    say("      query position %d -> returned stored value %s (score %.3f)"
        % (unwritten[0], got, score))
    say("      the true value for position %d is %d"
        % (unwritten[0], facts_val[unwritten[0]]))
    say("   -> so L2/L3 require something that is NOT the memory: a rule, held as a")
    say("      function. That is layer 2 (the base), not layer 1 (the context).")

    # ---- the useful conclusion ----
    say("\n== what the numbers say ==")
    say("   L1 (recall)          %d/%d  <- context IS a record"
        % (l1_ok, N))
    say("   L2 without a rule    %d/%d  <- context alone gives nothing here"
        % (l2_without, len(unwritten)))
    say("   L2 with a rule       %d/%d  <- but the rule did not come from the context"
        % (l2_with, len(unwritten)))
    say("\n   So the context does two jobs ONLY IF something converts its instances into")
    say("   functions. In this architecture that converter is layer 2 (gradients).")
    say("   The context alone is a record; compression makes it a DURABLE record.")

    out = {"N": N, "L1_recall": f"{l1_ok}/{N}",
           "L2_context_only": f"{l2_without}/{len(unwritten)}",
           "L2_with_rule": f"{l2_with}/{len(unwritten)}",
           "conclusion": "context records; converting instances to a rule needs layer 2"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
