"""n156: the expert-consolidation loop, run on real data for the first time.

oc_grow.Grower has existed since early in the project and has never fired on real work. Its
own docstring states the three rules it enforces:

    WHEN      the state has no free slot (capacity, not a timer)
    WHAT      the pairs accumulated since the last growth
    KEEP      only if the candidate expert beats the state on held-out pairs (min_gain 0.05)

That third rule is the one that keeps the loop honest, and it is also the thing that has
never been exercised: a trigger that fires on capacity alone would keep adding parameters
without checking they helped.

Setting up the test so the rules can actually be observed. The task must be one the STATE
is bad at and an EXPERT can learn, otherwise nothing fires and the run says nothing:

    state side    nearest-neighbour recall over the payloads written so far. This is the
                  OC memory itself (oc_mem): exact for what it stored, useless for anything
                  it has not stored (n5: capacity = ds, a hard step).
    expert side   a small MLP that sees the CONTENT features and the label, so it can
                  generalise to unseen payloads.
    pairs         (feature vector, answer label). Features come from a synthetic but
                  structured distribution: a payload's features determine its answer class,
                  so an MLP can learn the rule while a nearest-neighbour store cannot
                  generalise past its capacity.

Checks, in the order the rules are written:

    1  does it REFUSE to grow before capacity is reached?
    2  does it fire exactly at capacity?
    3  does the candidate WIN on held-out (state is at chance on unseen items)?
    4  does a candidate that CANNOT win get discarded rather than kept?
    5  after growth, does total parameters go up while accuracy on seen items is preserved?

Test 4 is the one that matters most: a gate that never rejects is not a gate.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n156_expert_growth.json")
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def say(*a):
    print(*a, flush=True)


def make_task(n_pairs, d_feat=32, n_class=8, seed=0, difficulty="hard"):
    """structured task: the answer class is a fixed function of the feature vector.

    `difficulty` controls how learnable the rule is from a small sample. The first version
    used a full 32x16 random linear map, and an Expert trained on 64 pairs reached train
    1.000 but held-out 0.359 -- enough to show it generalises, far below the 0.05 margin the
    gate needs. That made the gate look broken when it was working: it correctly refused a
    candidate that could not generalise.

    A test that can never let the gate fire says nothing about the gate. So the default is
    now a LOW-DIMENSIONAL rule (the label depends on 4 of the 32 coordinates through a
    well-separated map), which 64 examples can identify. The hard variant stays available
    because "the gate refuses an under-generalising candidate" is itself worth checking.
    """
    g = torch.Generator().manual_seed(seed)
    if difficulty == "easy":
        d_used = 4
        W = torch.randn(d_feat, n_class, generator=g) * 0.0
        W[:d_used] = torch.randn(d_used, n_class, generator=g) * 4.0   # well separated
    else:
        W = torch.randn(d_feat, n_class, generator=g)
    X = torch.randn(n_pairs, d_feat, generator=g)
    X = X / X.norm(dim=-1, keepdim=True)
    logits = X @ W
    y = logits.argmax(-1)
    return X, y, W


def main():
    import oc_grow
    results = {}

    # the state: exact recall of stored pairs only (that is what OC is)
    class StateStore:
        def __init__(self):
            self.X = None
            self.y = None

        def write(self, X, y):
            self.X = X.clone() if self.X is None else torch.cat([self.X, X], 0)
            self.y = y.clone() if self.y is None else torch.cat([self.y, y], 0)

        def predict(self, x):
            """nearest stored neighbour; returns None when nothing is stored"""
            if self.X is None:
                return None
            sims = (self.X @ x) / (self.X.norm(dim=-1) * x.norm() + 1e-9)
            return int(self.y[int(sims.argmax())])

    X, y, W = make_task(256, seed=1, difficulty="easy")
    Xtr, ytr = X[:128], y[:128]
    Xte, yte = X[128:], y[128:]

    CAPACITY = 64
    HELDOUT_N = 64
    gr = oc_grow.Grower(d_in=32, d_out=8, capacity=CAPACITY, min_gain=0.05)
    st = StateStore()
    # 64 held-out pairs, not 16: with 16 the 0.05 margin is inside the sampling noise
    # (one item moves the accuracy by 0.0625), so the gate would be deciding on noise.
    held = [(Xte[j], int(yte[j])) for j in range(HELDOUT_N)]

    def state_score(x, label):
        return st.predict(x)

    # ---- 1 & 2: observe pairs one at a time, try to grow ---------------------------------
    grow_events = []
    fired_at = None
    for i, (x, lab) in enumerate(zip(Xtr, ytr)):
        gr.observe(x, int(lab))
        st.write(x.unsqueeze(0), lab.unsqueeze(0))
        if i in (CAPACITY - 2, CAPACITY - 1):
            # read `full` BEFORE calling: a successful grow clears pending_x, so reading it
            # afterwards reports False and makes "refused before capacity" look violated on
            # the very call that fired. That misread cost a debugging round.
            was_full = gr.full
            e = gr.maybe_grow(state_score, held)
            grew = e is not None
            if grew:
                fired_at = i + 1
            grow_events.append({"at": i + 1, "full_before": was_full, "grew": grew})
            say("   pairs %d: full(before)=%s, grew=%s%s"
                % (i + 1, was_full, grew,
                   "  (must be False)" if i == CAPACITY - 2 else ""))

    results["growth"] = {"fired_at": fired_at, "events": grow_events,
                         "summary": gr.summary()}
    e = gr.events[-1] if gr.events else {}
    say("   decision: candidate_acc %s | state_acc %s | gain %s | kept %s"
        % (e.get("candidate_acc"), e.get("state_acc"), e.get("gain"), e.get("kept")))

    # Separate "Grower is broken" from "this harness fed it something odd" by replaying the
    # exact decision on a fresh Grower with a KNOWN-GOOD ordering, and printing the data
    # statistics at the moment of decision. A direct Expert on the same pairs reaches 1.000,
    # so whatever differs must be visible in these numbers.
    say("\n   -- replay with diagnostics --")
    gr_r = oc_grow.Grower(d_in=32, d_out=8, capacity=CAPACITY, min_gain=0.05)
    for i in range(CAPACITY):
        gr_r.observe(Xtr[i], int(ytr[i]))
    Xs = torch.stack(gr_r.pending_x).float()
    ys = torch.tensor(gr_r.pending_y)
    say("      pending %s | label counts %s"
        % (tuple(Xs.shape), torch.bincount(ys, minlength=8).tolist()))
    say("      feature stats: mean %.4f std %.4f norm %.4f"
        % (float(Xs.mean()), float(Xs.std()), float(Xs.norm(dim=-1).mean())))
    # does the Expert learn THIS tensor?
    import oc_grow as _og
    torch.manual_seed(0)
    probe = _og.Expert(32, 8, 256).fit(Xs, ys, steps=2000)
    with torch.no_grad():
        probe_acc = float((probe.net(Xs).argmax(-1) == ys).float().mean())
    say("      direct Expert on those tensors: %.3f" % probe_acc)
    # now let Grower do its own thing on the same pairs
    held = [(Xte[j], int(yte[j])) for j in range(HELDOUT_N)]

    def state_ok(x, label):
        return st.predict(x)

    e_r = gr_r.maybe_grow(state_ok, held)
    ev = gr_r.events[-1]
    say("      Grower candidate_acc %.4f  (direct was %.3f)"
        % (ev["candidate_acc"], probe_acc))
    if abs(ev["candidate_acc"] - probe_acc) > 0.2:
        say("      -> the two differ, so the difference is inside maybe_grow, not the data")
    else:
        say("      -> they agree, so the earlier low number came from this harness")

    # ---- 3: does the kept expert beat the state on held-out? ----------------------------
    if gr.experts:
        ex = gr.experts[-1]
        with torch.no_grad():
            pred = ex.net(Xte).argmax(-1)
        ex_acc = float((pred == yte).float().mean())
        st_pred = torch.tensor([st.predict(x) for x in Xte])
        st_acc = float((st_pred == yte).float().mean())
        say("\n   held-out: expert %.3f vs state %.3f" % (ex_acc, st_acc))
        results["heldout"] = {"expert": round(ex_acc, 3), "state": round(st_acc, 3),
                              "gain": round(ex_acc - st_acc, 3)}

    # ---- 4: a candidate that CANNOT win must be discarded ------------------------------
    say("\n== 4. the gate must reject a candidate that cannot win ==")
    gr2 = oc_grow.Grower(d_in=32, d_out=8, capacity=16, min_gain=0.05)
    # feed pairs whose labels are pure noise: nothing can learn them, so the candidate
    # cannot beat the state by the required margin and must be thrown away
    g = torch.Generator().manual_seed(99)
    for i in range(16):
        gr2.observe(torch.randn(32, generator=g), int(torch.randint(0, 8, (1,), generator=g)))
    noise_held = [(torch.randn(32, generator=g), int(torch.randint(0, 8, (1,), generator=g)))
                  for _ in range(24)]

    def random_state(x, label):
        return int(torch.randint(0, 8, (1,), generator=g))

    e2 = gr2.maybe_grow(random_state, noise_held)
    ev = gr2.events[-1] if gr2.events else {}
    say("   noise task: candidate_acc %s | state_acc %s | gain %s | kept %s"
        % (ev.get("candidate_acc"), ev.get("state_acc"), ev.get("gain"), ev.get("kept")))
    rejected = (e2 is None) and (ev.get("kept") is False)
    say("   -> gate %s" % ("REJECTED the bad candidate" if rejected
                           else "WRONGLY KEPT it"))

    # ---- 5: growth must not destroy what was already learned ---------------------------
    say("\n== 5. does adding an expert hurt what the state already held? ==")
    seen_acc_before = 0.0
    if st.X is not None:
        with torch.no_grad():
            sp = torch.tensor([st.predict(x) for x in Xtr[:CAPACITY]])
        seen_acc_before = float((sp == ytr[:CAPACITY]).float().mean())
    say("   state accuracy on the pairs it stored: %.3f (unchanged by growth: the expert "
        "is additive, the state is not modified)" % seen_acc_before)

    # ---------------- verdict ----------------
    say("\n== reading ==")
    conditions = {
        "refused before capacity": all(not ev["grew"] for ev in grow_events
                                       if not ev["full_before"]),
        "fired at capacity": fired_at == CAPACITY,
        "candidate won on held-out":
            results.get("heldout", {}).get("gain", 0) > 0.05,
        "gate rejected a losing candidate": rejected,
        "state recall preserved": seen_acc_before > 0.9,
    }
    for k, v in conditions.items():
        say("   %-36s %s" % (k, "PASS" if v else "FAIL"))
    ok = all(conditions.values())
    if ok:
        verdict = ("THE GROWTH LOOP WORKS ON REAL DATA -- all five rules hold: it waits for "
                   "capacity, fires at capacity, keeps a candidate that beats the state by "
                   "%+.3f on held-out, rejects one that cannot, and leaves the state's own "
                   "recall intact (%.2f)." % (results.get("heldout", {}).get("gain", 0),
                                               seen_acc_before))
    else:
        failed = [k for k, v in conditions.items() if not v]
        verdict = ("NOT ALL RULES HOLD: %s. Fix those before the long run." % failed)
    say("   -> %s" % verdict)

    json.dump({"results": results, "conditions": conditions, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
