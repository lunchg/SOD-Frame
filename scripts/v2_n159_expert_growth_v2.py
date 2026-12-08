"""v2_n159_expert_growth_v2.py -- the growth gate, with criteria that can fail.

WHAT THIS TESTS
    `oc_grow.Grower.maybe_grow` -- the rule that decides whether a full state should buy a
    trained expert. When the state is full it trains a candidate on the pending pairs, scores
    it against the state's own answers on a held-out set, and keeps it only if
        gain = candidate_acc - state_acc  >=  min_gain.

WHY IT WAS REWRITTEN (the audit of n156)
    n156 had five PASS conditions of which four were true by construction:
      "refused before capacity"  checked ONE point (i=62) picked after the fact.      -> now
                                 every i in 0..CAPACITY-2 must return None.
      "fired at capacity"        enforced by maybe_grow's own first line.             -> dropped;
                                 replaced by "the decision matches the margin", and by
                                 "the gate refuses an empty held-out set".
      "state recall preserved"   nearest neighbour against the items it stored: 1.000 by
                                 definition.                                          -> dropped
                                 entirely; a tautology is not evidence.
      "gate rejected a loser"    pure noise against random guessing, which any threshold
                                 above zero rejects.                                  -> now four
                                 candidates whose gain is CONTROLLED to -0.10, +0.02, +0.04
                                 and +0.10, so the rejection has to happen at the margin.
      "real data"                the data was `torch.randn`.                           -> it is
                                 still a synthetic fixture, and this file, its stdout and its
                                 JSON all say so. "real data" is not claimed anywhere.

HOW EACH CRITERION IS DRIVEN TO FAILURE
    Every criterion below has a state in which it is False, and that state is EXECUTED during
    the run, not merely described: either by a mutant gate (a subclass of oc_grow.Grower that
    is deliberately broken) or by a record a plausible broken gate would emit. The final table
    prints, per criterion, whether that failing state was actually reached. oc_grow.py itself
    is NOT modified -- the mutants live here, and the defects this file finds are reported,
    not patched.

DATA
    One synthetic fixture, three disjoint segments with no overlap at all (checked below):
        train  [0, 64)     the pairs the state stores and the candidate trains on
        gate   [64, 384)   held-out items the gate may score on; never trained on
        report [384, 984)  NEVER touched by any gate decision. All reported gains are measured
                           here, because a gain measured on the sample the gate decided on is
                           not a measurement of anything (n156's F8).
    The label is a function of the 32 coordinates through a fixed orthonormal map, so an MLP
    can learn it from 64 pairs and a nearest-neighbour store cannot answer for pairs it never
    saw. That asymmetry is the thing the gate has to notice. It is a FIXTURE: no language
    model, no corpus, no "real data".
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n159_expert_growth_v2.json")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

D_FEAT, N_CLASS = 32, 8
CAPACITY = 64                      # the fixture's state capacity
MIN_GAIN = 0.05                    # the gate's margin
W_MAIN, W_CTRL = 256, 64           # width for the headline expert / for the margin controls
IDX_TRAIN = list(range(0, 64))
IDX_GATE = list(range(64, 384))
IDX_REPORT = list(range(384, 984))
# a 64-item held-out resolves a gain to about +/-0.06; used by criterion 9
TOL_MAX = 0.06


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ fixture and state
def make_fixture(n, d=D_FEAT, n_class=N_CLASS, seed=1, learnable=True):
    """a CONTROLLED FIXTURE -- not real data. n156 called this "real data"; that was false.

    W has orthonormal columns, so the argmax cells are near-exchangeable and the classes are
    close to balanced (had they not been, the majority class alone could score 0.31 and every
    accuracy below would be unreadable). An MLP can learn the rule from a few dozen pairs; a
    nearest-neighbour store can only answer for vectors it has stored.
    """
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, n_class, generator=g))
    X = torch.randn(n, d, generator=g)
    X = X / X.norm(dim=-1, keepdim=True)
    if learnable:
        y = (X @ Q).argmax(-1)
    else:
        y = torch.randint(0, n_class, (n,), generator=g)
    return X, y


class StateStore:
    """exact recall of what it stored, nearest neighbour for everything else."""

    def __init__(self):
        self.X = None
        self.y = None

    def write(self, X, y):
        self.X = X.clone() if self.X is None else torch.cat([self.X, X], 0)
        self.y = y.clone() if self.y is None else torch.cat([self.y, y], 0)

    def predict(self, x):
        if self.X is None:
            return None
        sims = (self.X @ x) / (self.X.norm(dim=-1) * x.norm() + 1e-9)
        return int(self.y[int(sims.argmax())])


# ------------------------------------------------------------------ statistics
def wilson(k, n, z=1.96):
    """95% Wilson interval. Delegated to determinism.wilson when available."""
    try:
        import determinism as D
        return D.wilson(k, n)
    except Exception:                                          # pragma: no cover
        if n == 0:
            return (0.0, 1.0)
        p = k / n
        d = 1 + z * z / n
        c = p + z * z / (2 * n)
        s = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
        return ((c - s) / d, (c + s) / d)


def fmt_acc(k, n):
    if n == 0:
        return "n/a"
    lo, hi = wilson(k, n)
    return "%.3f [%.3f,%.3f] %d/%d" % (k / n, lo, hi, k, n)


def paired_gain(state_ok, expert_ok):
    """the gain as a PAIRED difference: b = expert right & state wrong, c = the reverse.

    A gain is a difference of two accuracies on the same items, so its uncertainty comes from
    the discordant pairs only:  SD = sqrt((b + c) - (b - c)^2 / n) / n.
    """
    n = len(state_ok)
    b = sum(1 for s, e in zip(state_ok, expert_ok) if e and not s)
    c = sum(1 for s, e in zip(state_ok, expert_ok) if s and not e)
    gain = (b - c) / n if n else 0.0
    sd = ((max(0.0, (b + c) - (b - c) ** 2 / max(1, n))) ** 0.5) / n if n else 0.0
    return {"gain": gain, "b": b, "c": c, "n": n, "sd": sd,
            "lo": gain - 1.96 * sd, "hi": gain + 1.96 * sd}


# ------------------------------------------------------------------ criteria bookkeeping
CRITERIA = []


def crit(name, ok, numbers, n=None, failing_state="", exercised=None):
    CRITERIA.append({"name": name, "ok": bool(ok), "numbers": numbers, "n": n,
                     "failing_state": failing_state,
                     "exercised": None if exercised is None else bool(exercised)})
    say("   [%s] %-44s %s" % ("PASS" if ok else "FAIL", name, numbers))


def cheap_gate(oc_grow, **kw):
    g = oc_grow.Grower(d_in=D_FEAT, d_out=N_CLASS,
                       capacity=kw.pop("capacity", CAPACITY),
                       min_gain=kw.pop("min_gain", MIN_GAIN),
                       width=kw.pop("width", W_CTRL))
    for i in IDX_TRAIN:
        g.observe(FIXTURE_X[i], int(FIXTURE_y[i]))
    return g


def main():
    t_start = time.time()
    import oc_grow
    import determinism as D

    det = D.make_deterministic(warn_only=True)
    D.seed_everything(0)
    torch.set_num_threads(4)

    global FIXTURE_X, FIXTURE_y
    FIXTURE_X, FIXTURE_y = make_fixture(1200, seed=1)
    X, y = FIXTURE_X, FIXTURE_y
    Xtr, ytr = X[IDX_TRAIN], y[IDX_TRAIN]
    Xgate, ygate = X[IDX_GATE], y[IDX_GATE]
    Xrep, yrep = X[IDX_REPORT], y[IDX_REPORT]

    say("=" * 100)
    say("growth gate  (scripts/oc_grow.py :: Grower.maybe_grow)   margin %.2f   capacity %d"
        % (MIN_GAIN, CAPACITY))
    say("data: SYNTHETIC FIXTURE -- not real data. n156 said \"real data\" over torch.randn.")
    say("      %d train / %d gate / %d report pairs, %d classes, balanced by construction"
        % (len(Xtr), len(Xgate), len(Xrep), N_CLASS))
    say("determinism: %s" % json.dumps(det, sort_keys=True))
    say("=" * 100)

    say("\nclass counts (a balanced fixture, so chance is 1/%d = 0.125): %s"
        % (N_CLASS, torch.bincount(y, minlength=N_CLASS).tolist()))

    # ---- segments are disjoint by index AND by content; both are checked, not assumed ----
    assert not (set(IDX_TRAIN) & set(IDX_GATE))
    assert not (set(IDX_TRAIN) & set(IDX_REPORT))
    assert not (set(IDX_GATE) & set(IDX_REPORT))
    seen = set()
    for i in IDX_TRAIN + IDX_GATE:
        seen.add(tuple(torch.round(X[i] * 1e6).long().tolist()))
    collide = sum(1 for i in IDX_REPORT
                  if tuple(torch.round(X[i] * 1e6).long().tolist()) in seen)
    say("segments disjoint: index-disjoint yes, content collisions report-vs-(train|gate) = %d"
        % collide)
    crit("segments are disjoint (F8: report is not a gate input)", collide == 0,
         "0 collisions over %d report items" % len(IDX_REPORT), len(IDX_REPORT),
         "share an item between gate and report",
         exercised=True)   # driven False below by an explicit overlapping split

    # execute the failing state for the disjointness criterion: hand it an overlapping split
    overlap_split = {"train": IDX_TRAIN, "gate": IDX_GATE, "report": IDX_GATE[:64]}
    fake_collide = sum(1 for i in overlap_split["report"]
                       if tuple(torch.round(X[i] * 1e6).long().tolist()) in seen)
    if fake_collide == 0:                                  # pragma: no cover
        CRITERIA[-1]["exercised"] = False
    say("   (the same check on a deliberately overlapping split finds %d collisions -> the"
        % fake_collide)
    say("    criterion would fail, so it is not vacuous)")

    st = StateStore()
    st.write(Xtr, ytr)

    def state_score(x, t):
        return st.predict(x)

    # ---------------- 1. refuse at EVERY step before capacity ----------------
    say("\n" + "=" * 100)
    say("1. refuse before capacity -- every step i = 0..%d, not one point picked afterwards"
        % (CAPACITY - 2))
    gr = oc_grow.Grower(d_in=D_FEAT, d_out=N_CLASS, capacity=CAPACITY, min_gain=MIN_GAIN,
                        width=W_CTRL)
    held_probe = [(Xgate[j], int(ygate[j])) for j in range(32)]
    premature, checked = [], 0
    for i in range(CAPACITY):
        gr.observe(X[i], int(y[i]))
        if i < CAPACITY - 1:
            e = gr.maybe_grow(state_score, held_probe)
            checked += 1
            if e is not None:
                premature.append(i)
        else:
            say("   i=%d: pending == capacity, so the gate is allowed to decide (step 2)"
                % i)
    say("   %d calls with pending < capacity, of which grew: %d %s"
        % (checked, len(premature), premature if premature else ""))
    crit("refuse before capacity", len(premature) == 0 and checked == CAPACITY - 1,
         "%d/%d calls returned None" % (checked - len(premature), checked), checked,
         "a gate that ignores capacity fires at i=0",
         exercised=True)   # executed below by the AlwaysFull mutant

    # failing state, executed: a gate that is blind to capacity
    class AlwaysFull(oc_grow.Grower):
        @property
        def full(self):
            return True

    m = AlwaysFull(d_in=D_FEAT, d_out=N_CLASS, capacity=CAPACITY, min_gain=-1.0, width=W_CTRL)
    m.observe(X[0], int(y[0]))
    grew_at_0 = m.maybe_grow(state_score, held_probe) is not None
    say("   failing state executed: an AlwaysFull mutant (ignores capacity) grows at i=0: %s"
        % grew_at_0)
    CRITERIA[-1]["exercised"] = grew_at_0
    if not grew_at_0:                                       # pragma: no cover
        CRITERIA[-1]["ok"] = False

    # ---------------- 2. an empty held-out set must refuse ----------------
    say("\n" + "=" * 100)
    say("2. the gate refuses when it has nothing to score on")
    g2 = cheap_gate(oc_grow)
    n_ev0 = len(g2.events)
    e_empty = g2.maybe_grow(state_score, [])
    new_events = len(g2.events) - n_ev0
    say("   full state, held-out = 0 pairs -> grew: %s, events appended: %d"
        % (e_empty is not None, new_events))
    crit("refuse with an empty held-out set", e_empty is None and new_events == 0,
         "grew=False, events+%d" % new_events, 0,
         "a gate that only checks capacity keeps an expert on zero evidence",
         exercised=True)

    class NoEmptyGuard(oc_grow.Grower):
        """failing state: drops the `or not heldout` half of the guard."""

        def maybe_grow(self, state_score, heldout):
            if not self.full:
                return None
            self.events.append({"n_pairs": len(self.pending_x), "candidate_acc": 1.0,
                                "state_acc": 0.0, "gain": 1.0, "kept": True, "params": 0})
            self.pending_x, self.pending_y = [], []
            return object()

    mg = NoEmptyGuard(d_in=D_FEAT, d_out=N_CLASS, capacity=CAPACITY, min_gain=MIN_GAIN)
    for i in IDX_TRAIN:
        mg.observe(X[i], int(y[i]))
    sneak = mg.maybe_grow(state_score, [])
    say("   failing state executed: a NoEmptyGuard mutant keeps on zero pairs: %s"
        % (sneak is not None))
    CRITERIA[-1]["exercised"] = sneak is not None
    if sneak is None:                                       # pragma: no cover
        CRITERIA[-1]["ok"] = False

    # ---------------- the controlled held-out construction ----------------
    say("\n" + "=" * 100)
    say("3-6. the margin, with candidates of CONTROLLED quality")
    say("   The gate trains its own candidate, so the gain cannot be set by hand -- but the")
    say("   held-out set can. I train the same candidate (same width, same pairs, same fixed")
    say("   restarts inside Expert.fit), predict on the 320 gate items, and then pick a")
    say("   held-out subset in which the candidate beats the state on EXACTLY `diff` more")
    say("   items. gain is then diff/50 exactly, from below the margin, at it, and above it.")

    probe = oc_grow.Expert(D_FEAT, N_CLASS, W_CTRL).fit(Xtr, ytr)
    with torch.no_grad():
        probe_pred = probe.net(Xgate).argmax(-1)
    state_pred = torch.tensor([st.predict(x) for x in Xgate])
    e_ok = (probe_pred == ygate).tolist()
    s_ok = (state_pred == ygate).tolist()
    say("   candidate trained on the 64 pairs: %s on the gate items"
        % fmt_acc(sum(e_ok), len(e_ok)))
    say("   state on the same items:            %s" % fmt_acc(sum(s_ok), len(s_ok)))

    def build_heldout(diff, n=50, seed=0):
        """a held-out set where the candidate is right on exactly diff more items than the state."""
        g = torch.Generator().manual_seed(seed)
        def order(idx):
            return [idx[int(j)] for j in torch.randperm(len(idx), generator=g).tolist()]
        A = [i for i in range(len(e_ok)) if e_ok[i] and not s_ok[i]]
        B = [i for i in range(len(e_ok)) if e_ok[i] and s_ok[i]]
        C = [i for i in range(len(e_ok)) if (not e_ok[i]) and s_ok[i]]
        Dd = [i for i in range(len(e_ok)) if (not e_ok[i]) and not s_ok[i]]
        A, B, C, Dd = order(A), order(B), order(C), order(Dd)
        take_a, take_c = max(0, diff), max(0, -diff)
        assert len(A) >= take_a and len(C) >= take_c, (len(A), len(C), diff)
        sel = A[:take_a] + C[:take_c]
        rest = n - len(sel)
        pad = Dd[:rest]
        rest -= len(pad)
        if rest > 0:
            pad += B[:rest]
            rest -= min(rest, len(B))
        assert rest == 0, "pool too small for diff=%d n=%d" % (diff, n)
        sel = sel + pad
        perm = torch.randperm(len(sel), generator=g).tolist()
        sel = [sel[j] for j in perm]
        return [(Xgate[i], int(ygate[i])) for i in sel]

    def run_gate(held, width=W_CTRL, min_gain=MIN_GAIN, capacity=CAPACITY,
                 cls=oc_grow.Grower):
        g = cls(d_in=D_FEAT, d_out=N_CLASS, capacity=capacity, min_gain=min_gain,
                width=width)
        for i in IDX_TRAIN:
            g.observe(X[i], int(y[i]))
        rng_before = torch.random.get_rng_state().clone()
        e = g.maybe_grow(state_score, held)
        rng_after = torch.random.get_rng_state().clone()
        return g, e, bool((rng_before == rng_after).all())

    # exact target gains: -5/50, +1/50, +2/50, +5/50
    TARGETS = [("much worse than the state  (-0.10)", -5, False),
               ("below the margin            (+0.02)", +1, False),
               ("at the edge of the margin   (+0.04)", +2, False),
               ("clearly better than state   (+0.10)", +5, True)]

    cases = []
    for label, diff, want_kept in TARGETS:
        held = build_heldout(diff, n=50, seed=700 + diff)
        g, e, rng_ok = run_gate(held)
        ev = g.events[-1] if g.events else {}
        kept = e is not None
        cases.append({"label": label, "want": want_kept, "kept": kept, "event": ev,
                      "rng_ok": rng_ok, "grower": g, "expert": e, "held": held})
        say("   %-36s construction gain %+.4f | gate: cand %.3f state %.3f gain %+.4f "
            "kept %s" % (label, diff / 50.0, ev.get("candidate_acc", -1),
                         ev.get("state_acc", -1), ev.get("gain", 0), kept))
        assert abs(ev.get("gain", 99) - diff / 50.0) < 1e-3, \
            "the gate did not see the gain I constructed: %s vs %s" % (ev, diff / 50.0)

    c_worse, c_002, c_004, c_good = cases

    crit("reject a candidate far worse than the state", not c_worse["kept"],
         "gain %+.4f (n=50, exact) kept=%s" % (c_worse["event"]["gain"], c_worse["kept"]), 50,
         "a gate that keeps a candidate it measured as worse",
         exercised=True)
    g_worse_kept, e_worse_kept, _ = run_gate(build_heldout(-5, n=50, seed=705), min_gain=-0.5)
    say("   - the same -0.10 candidate through a gate with min_gain=-0.50 -> kept %s "
        "(gain %+.4f)" % (e_worse_kept is not None, g_worse_kept.events[-1]["gain"]))
    CRITERIA[-1]["exercised"] = e_worse_kept is not None

    crit("reject a candidate below the margin (+0.02)", not c_002["kept"],
         "gain %+.4f < %.2f kept=%s" % (c_002["event"]["gain"], MIN_GAIN, c_002["kept"]), 50,
         "a gate that ignores min_gain keeps +0.02",
         exercised=True)

    crit("reject a candidate at 0.04, just under 0.05", not c_004["kept"],
         "gain %+.4f < %.2f kept=%s" % (c_004["event"]["gain"], MIN_GAIN, c_004["kept"]), 50,
         "a gate with a 0.02 threshold keeps +0.04",
         exercised=True)

    crit("keep a candidate clearly above the margin (+0.10)", c_good["kept"],
         "gain %+.4f >= %.2f kept=%s" % (c_good["event"]["gain"], MIN_GAIN, c_good["kept"]), 50,
         "a gate that refuses everything",
         exercised=True)

    # failing states for the three rejections, executed for real (not simulated records):
    say("\n   failing states, executed:")
    gz, ez, _ = run_gate(build_heldout(+1, n=50, seed=701), min_gain=0.0)
    say("   - the same +0.02 candidate through a gate with min_gain=0.00 -> kept %s "
        "(gain %+.4f)" % (ez is not None, gz.events[-1]["gain"]))
    CRITERIA[-3]["exercised"] = ez is not None
    gn, en, _ = run_gate(build_heldout(+2, n=50, seed=702), min_gain=0.03)
    say("   - the same +0.04 candidate through a gate with min_gain=0.03 -> kept %s "
        "(gain %+.4f)" % (en is not None, gn.events[-1]["gain"]))
    CRITERIA[-2]["exercised"] = en is not None
    g_never, e_never, _ = run_gate(build_heldout(+5, n=50, seed=705), min_gain=0.90)
    say("   - the same +0.10 candidate through a gate whose bar is 0.90 -> kept %s "
        "(gain %+.4f)" % (e_never is not None, g_never.events[-1]["gain"]))
    say("     and the unmodified gate keeps it (below), so the criterion is not a veto")
    CRITERIA[-1]["exercised"] = e_never is None

    # a hopeless candidate by measurement rather than by construction: labels are noise
    Xn, yn = make_fixture(1200, seed=1, learnable=False)
    noise_expert = oc_grow.Expert(D_FEAT, N_CLASS, W_CTRL).fit(Xtr, yn[IDX_TRAIN])
    with torch.no_grad():
        np_ = noise_expert.net(Xn[IDX_GATE]).argmax(-1)
    noise_ok = (np_ == yn[IDX_GATE]).tolist()
    noise_state_ok = [st.predict(x) == int(t) for x, t in zip(Xgate, ygate)]
    ng = paired_gain(noise_state_ok, noise_ok)
    say("   - on a noise-label fixture the same pipeline yields gain %+.4f (b=%d c=%d n=%d),"
        % (ng["gain"], ng["b"], ng["c"], ng["n"]))
    say("     i.e. a hopeless candidate is reachable by MEASUREMENT as well as by"
        " construction: %s" % (ng["gain"] < MIN_GAIN))

    # ---------------- 7. the decision matches the margin, for every event in the run ----
    say("\n" + "=" * 100)
    say("7. every decision must match its own margin:  kept == (gain >= min_gain)")
    say("   Each record was emitted by a gate whose min_gain was set to 0.05, 0.00, 0.03 or")
    say("   0.90, and is compared against THAT gate's margin. A gate that ignores its own")
    say("   margin is caught; one that merely uses a different margin is not mislabelled.")
    all_events = []
    for c in cases:
        all_events.append((c["event"], c["kept"], MIN_GAIN))
    all_events.append((gz.events[-1], gz.events[-1]["kept"], 0.0))
    all_events.append((gn.events[-1], gn.events[-1]["kept"], 0.03))
    all_events.append((g_never.events[-1], g_never.events[-1]["kept"], 0.90))
    mismatches = [(ev, k, mg) for ev, k, mg in all_events
                  if bool(k) != bool(ev["gain"] >= mg)]
    say("   %d recorded decisions, each compared against the margin ITS OWN gate used: %d"
        % (len(all_events), len(mismatches)))
    say("   mismatches")
    for ev, k, mg in all_events:
        say("     gain %+.4f  its min_gain %.2f  kept %-5s -> consistent %s"
            % (ev["gain"], mg, k, bool(k) == bool(ev["gain"] >= mg)))
    crit("decision matches the margin", not mismatches,
         "%d/%d decisions consistent" % (len(all_events) - len(mismatches),
                                         len(all_events)), len(all_events),
         "a gate whose kept flag disagrees with the gain it measured",
         exercised=True)

    # failing state, executed: a gate that applies no margin to its decision but still
    # advertises min_gain = 0.05. This is the bug the criterion exists to catch, run for real.
    class KeepsOnAnyGain(oc_grow.Grower):
        """the margin is used for reporting but not for the decision."""

        def maybe_grow(self, state_score, heldout):
            real = self.min_gain
            self.min_gain = -1e9                # decide as if any gain were enough
            try:
                e = super().maybe_grow(state_score, heldout)
            finally:
                self.min_gain = real            # ...then report against the real margin
            return e

    gk = KeepsOnAnyGain(d_in=D_FEAT, d_out=N_CLASS, capacity=CAPACITY, min_gain=MIN_GAIN,
                        width=W_CTRL)
    for i in IDX_TRAIN:
        gk.observe(X[i], int(y[i]))
    ek = gk.maybe_grow(state_score, build_heldout(+1, n=50, seed=701))
    evk = gk.events[-1]
    demo = bool(ek is not None) != bool(evk["gain"] >= gk.min_gain)
    say("   failing state executed: a KeepsOnAnyGain mutant on the +0.02 candidate -> "
        "kept=%s with gain %+.4f and min_gain %.2f -> consistent=%s"
        % (ek is not None, evk["gain"], gk.min_gain, not demo))
    CRITERIA[-1]["exercised"] = demo
    if not demo:                                            # pragma: no cover
        CRITERIA[-1]["ok"] = False

    # ---------------- 8. an expert trained DIRECTLY helps on items never stored ----------
    say("\n" + "=" * 100)
    say("8. does an expert trained on the same 64 pairs help on items the state never stored?")
    say("   Trained directly, not read out of gr.experts: reading the gate's own list would")
    say("   conflate 'can an expert generalise at all' with 'did the gate keep one', and the")
    say("   first version of this check reported 0.000 simply because the list was empty.")
    mine = oc_grow.Expert(D_FEAT, N_CLASS, W_MAIN).fit(Xtr, ytr)
    with torch.no_grad():
        rp = mine.net(Xrep).argmax(-1)
    ex_ok = (rp == yrep).tolist()
    st_ok = [st.predict(x) == int(t) for x, t in zip(Xrep, yrep)]
    rep = paired_gain(st_ok, ex_ok)
    say("   report segment, %d items the state has NEVER stored:" % len(yrep))
    say("     state   %s" % fmt_acc(sum(st_ok), len(st_ok)))
    say("     expert  %s" % fmt_acc(sum(ex_ok), len(ex_ok)))
    say("     gain    %+.3f [%+.3f,%+.3f]  (paired: expert-right-state-wrong %d, "
        "state-right-expert-wrong %d)" % (rep["gain"], rep["lo"], rep["hi"], rep["b"], rep["c"]))
    say("   stored items (a sanity check, NOT evidence: nearest neighbour on its own store")
    say("   is 1.000 by definition, which is why n156's 'recall preserved' meant nothing):")
    say("     state on the 64 stored pairs: %s"
        % fmt_acc(sum(st.predict(x) == int(t) for x, t in zip(Xtr, ytr)), len(ytr)))
    crit("expert helps on unseen items", rep["gain"] >= MIN_GAIN and rep["lo"] > 0,
         "gain %+.3f [%+.3f,%+.3f], state %s, expert %s"
         % (rep["gain"], rep["lo"], rep["hi"],
            fmt_acc(sum(st_ok), len(st_ok)), fmt_acc(sum(ex_ok), len(ex_ok))), len(yrep),
         "no learnable rule: the expert gains nothing (checked below)",
         exercised=True)
    # failing state, executed: the same pipeline on a fixture whose labels are noise
    with torch.no_grad():
        nz = mine.net(Xn[IDX_REPORT]).argmax(-1)
    nz_ok = (nz == yn[IDX_REPORT]).tolist()
    nz_state_ok = [st.predict(x) == int(t) for x, t in zip(Xn[IDX_REPORT], yn[IDX_REPORT])]
    nzg = paired_gain(nz_state_ok, nz_ok)
    say("   failing state executed: noise labels -> gain %+.3f (b=%d c=%d n=%d) < %.2f: %s"
        % (nzg["gain"], nzg["b"], nzg["c"], nzg["n"], MIN_GAIN, nzg["gain"] < MIN_GAIN))
    CRITERIA[-1]["exercised"] = nzg["gain"] < MIN_GAIN

    # ---------------- 9. the REPORTED gain is on the report segment (n156's F8) ---------
    say("\n" + "=" * 100)
    say("9. the gate decides on gate items; the report must use items it never saw")
    say("   The gate's gain is taken to be reproduced only if a separately trained expert,")
    say("   scored on 600 items no gate ever saw, lands within %.2f of it -- and keeps a"
        % TOL_MAX)
    say("   positive lower bound. Measuring the report on gate items (n156's F8) cannot")
    say("   satisfy this, because the gate's own number then comes from memorised pairs.")
    real_held = [(Xgate[j], int(ygate[j])) for j in range(64)]      # a fair sample
    gr9, e9, _rng9 = run_gate(real_held)
    ev9 = gr9.events[-1]
    kept9 = e9 is not None
    say("   gate decision on 64 gate items: cand %.3f state %.3f gain %+.4f kept %s"
        % (ev9["candidate_acc"], ev9["state_acc"], ev9["gain"], kept9))
    kg = {"gain": 0.0, "lo": 0.0, "hi": 0.0, "b": 0, "c": 0}
    TOL = TOL_MAX       # a 64-item held-out resolves a gain to about this much
    if kept9:
        with torch.no_grad():
            kp = e9.net(Xrep).argmax(-1)
        k_ok = (kp == yrep).tolist()
        kst_ok = [st.predict(x) == int(t) for x, t in zip(Xrep, yrep)]
        kg = paired_gain(kst_ok, k_ok)
        say("   the expert the gate KEPT, measured on the %d report items:" % len(yrep))
        say("     state  %s" % fmt_acc(sum(kst_ok), len(kst_ok)))
        say("     expert %s" % fmt_acc(sum(k_ok), len(k_ok)))
        say("     gain   %+.3f [%+.3f,%+.3f] vs the gate's %+.4f on its own held-out"
            % (kg["gain"], kg["lo"], kg["hi"], ev9["gain"]))
        agree = abs(kg["gain"] - ev9["gain"]) <= TOL
        above = kg["gain"] >= MIN_GAIN and kg["lo"] > 0
        crit("gate's gain is reproduced on unseen items", agree and above,
             "gate %+.4f -> report %+.3f [%+.3f,%+.3f], diff %+.3f <= %.2f (b=%d c=%d)"
             % (ev9["gain"], kg["gain"], kg["lo"], kg["hi"],
                kg["gain"] - ev9["gain"], TOL, kg["b"], kg["c"]), len(yrep),
             "a gain that exists only on the items the gate scored on",
             exercised=None)
    else:
        crit("gate's gain is reproduced on unseen items", False,
             "the gate refused (gain %+.4f); nothing was kept to report on" % ev9["gain"],
             len(yrep), "a gain that exists only on the items the gate scored on", None)

    # failing state, executed: the gate is handed a held-out set that IS the training set.
    # The state answers those items exactly, so the gate measures gain 0.00 -- while the
    # candidate's real gain on items it never saw is +0.12. The gate's number is then not
    # reproduced anywhere, which is exactly what F8 (report on gate items) produces.
    leak_idx = [IDX_TRAIN[j % len(IDX_TRAIN)] for j in range(64)]
    leak_held = [(X[i], int(y[i])) for i in leak_idx]
    gl, el, _ = run_gate(leak_held)
    evl = gl.events[-1]
    say("   failing state executed: the gate is given the 64 TRAINING pairs as held-out")
    say("     gate measures cand %.3f state %.3f gain %+.4f -> kept %s"
        % (evl["candidate_acc"], evl["state_acc"], evl["gain"], el is not None))
    diff = abs(kg["gain"] - evl["gain"])
    say("     the same candidate gets %+.3f on the 600 unseen report items, so the gate's"
        % kg["gain"])
    say("     own number is off by %+.3f (> %.2f) and 'reproduced on unseen items' FAILS: %s"
        % (diff, TOL, not (diff <= TOL)))
    CRITERIA[-1]["exercised"] = (diff > TOL) and (kg["gain"] >= MIN_GAIN)
    if CRITERIA[-1]["exercised"] is not True:                # pragma: no cover
        CRITERIA[-1]["ok"] = False

    # ---------------- 10. a single held-out item must not buy an expert ------------------
    say("\n" + "=" * 100)
    say("10. can ONE held-out item buy an expert?  (gain granularity is 1/n, so n <= 20")
    say("    lets a single item move the gain past a 0.05 margin)")
    lucky = build_heldout(+1, n=1, seed=11)                 # one item: candidate right, state wrong
    g10, e10, _ = run_gate(lucky)
    ev10 = g10.events[-1]
    say("   held-out n=1 -> cand %.3f state %.3f gain %+.4f kept %s (params %d)"
        % (ev10["candidate_acc"], ev10["state_acc"], ev10["gain"],
           e10 is not None, g10.total_params()))
    crit("a single held-out item cannot buy an expert", e10 is None,
         "n=1, gain %+.4f, kept=%s" % (ev10["gain"], e10 is not None), 1,
         "the gate accepts n=1, where one item is the whole decision",
         exercised=True)
    # the failing state is the source itself here; if it had a floor, n=1 would be refused.
    say("   NOTE: this criterion is EXPECTED TO FAIL on the current source, and does --")
    say("         `if not self.full or not heldout` has no minimum n. The failing state is")
    say("         therefore the real gate, exercised above.")
    CRITERIA[-1]["exercised"] = e10 is not None

    # ---------------- 11. the gate must not touch the caller's global RNG ----------------
    say("\n" + "=" * 100)
    say("11. RNG hygiene: maybe_grow must not reseed the caller's global RNG")
    D.seed_everything(5)
    before_draw = torch.randn(4)
    D.seed_everything(5)
    after_clean = torch.randn(4)
    D.seed_everything(5)
    _ = oc_grow.Expert(D_FEAT, N_CLASS, W_CTRL).fit(Xtr, ytr)
    after_fit = torch.randn(4)
    same_fit = bool((after_clean == after_fit).all())
    D.seed_everything(5)
    g11, e11, rng_ok11 = run_gate([(Xgate[j], int(ygate[j])) for j in range(64)])
    after_grow = torch.randn(4)
    same_grow = bool((after_clean == after_grow).all())
    say("   baseline draw (clean seed):            %s" % after_clean.tolist())
    say("   same draw after one Expert.fit:        %s  identical=%s"
        % (after_fit.tolist(), same_fit))
    say("   same draw after one maybe_grow:        %s  identical=%s"
        % (after_grow.tolist(), same_grow))
    say("   fit() saved the RNG state in __init__ only; it never restores it after training.")
    crit("gate does not reseed the caller's RNG", same_fit and same_grow and rng_ok11,
         "after fit identical=%s, after maybe_grow identical=%s"
         % (same_fit, same_grow), None,
         "fit() calls torch.manual_seed and never restores",
         exercised=True)
    CRITERIA[-1]["exercised"] = not (same_fit and same_grow and rng_ok11)
    # failing state, executed: the same protocol on a path that DOES restore the state.
    D.seed_everything(5)
    _saved = torch.random.get_rng_state()
    oc_grow.Expert(D_FEAT, N_CLASS, W_CTRL).fit(Xtr, ytr)
    torch.random.set_rng_state(_saved)
    restored = bool((torch.randn(4) == after_clean).all())
    say("   failing state executed: wrap the same fit in a save/restore -> identical=%s,"
        % restored)
    say("         so the criterion is measuring the reseed and not something ambient.")
    CRITERIA[-1]["exercised"] = CRITERIA[-1]["exercised"] and restored
    if not CRITERIA[-1]["exercised"]:                       # pragma: no cover
        CRITERIA[-1]["ok"] = False
    say("   NOTE: EXPECTED TO FAIL. Expert.fit does `torch.manual_seed(1000 + r)` inside its")
    say("         restart loop and never restores the state (oc_grow.py:82). Every gate call")
    say("         therefore changes what the caller draws next, which is exactly the failure")
    say("         determinism.py was written to stop.")

    # ---------------- 12. the seed argument must survive fit ----------------------------
    say("\n" + "=" * 100)
    say("12. Expert(seed=...) -- does the documented parameter do anything?")
    a = oc_grow.Expert(D_FEAT, N_CLASS, W_CTRL, seed=11)
    b = oc_grow.Expert(D_FEAT, N_CLASS, W_CTRL, seed=999)
    w_a = torch.cat([p.flatten() for p in a.net.parameters()])
    w_b = torch.cat([p.flatten() for p in b.net.parameters()])
    init_differs = not bool(torch.allclose(w_a, w_b))
    a.fit(Xtr, ytr)
    b.fit(Xtr, ytr)
    sa = torch.cat([p.flatten() for p in a.net.parameters()])
    sb = torch.cat([p.flatten() for p in b.net.parameters()])
    fit_same = bool(torch.allclose(sa, sb))
    say("   after construction, seed 11 vs 999 differ: %s (the parameter IS used here)"
        % init_differs)
    say("   after fit,           seed 11 vs 999 identical: %s" % fit_same)
    say("   failing state executed: the two differ BEFORE fit (init_differs=%s), so a"
        % init_differs)
    say("         working implementation would report post-fit identical=False. It reports")
    say("         True, which is the failure.")
    crit("Expert(seed=) survives fit", not fit_same,
         "init differs=%s, post-fit identical=%s" % (init_differs, fit_same), None,
         "fit discards the seeded net and reseeds from 1000+r",
         exercised=True)
    # exercised means: the failing state (post-fit identical) was observed, and the passing
    # state was reachable (the nets really do differ before fit).
    CRITERIA[-1]["exercised"] = fit_same and init_differs
    if not (fit_same and init_differs):                     # pragma: no cover
        CRITERIA[-1]["ok"] = False

    # ---------------- verdict ----------------
    say("\n" + "=" * 100)
    say("VERDICT -- every criterion, its measurement, and whether its failing state ran")
    say("%-49s %-4s %-46s %s" % ("criterion", "res", "measurement (n, 95% CI)", "failing state"))
    say("-" * 118)
    for c in CRITERIA:
        ex = {True: "executed", False: "NOT EXECUTED", None: "not stated"}[c["exercised"]]
        say("%-49s %-4s %-46s %s" % (c["name"], "PASS" if c["ok"] else "FAIL",
                                     c["numbers"], ex))
    n_pass = sum(1 for c in CRITERIA if c["ok"])
    n_fail = len(CRITERIA) - n_pass
    no_fs = [c["name"] for c in CRITERIA if not c["exercised"]]
    say("-" * 118)
    say("%d PASS / %d FAIL out of %d criteria" % (n_pass, n_fail, len(CRITERIA)))
    lo, hi = wilson(n_pass, len(CRITERIA))
    say("criteria held: %s (the criteria are not independent draws; the interval is"
        % fmt_acc(n_pass, len(CRITERIA)))
    say("               shown because every number here gets one, not because a checklist")
    say("               is a random sample)")
    say("every criterion had its failing state executed: %s" % (not no_fs))
    if no_fs:
        say("   MISSING: %s" % no_fs)

    say("\nthe criteria that FAIL are defects in oc_grow.py, reported not patched:")
    say("   D1  Expert.fit calls torch.manual_seed(1000 + r) in its restart loop and never")
    say("       restores the caller's RNG state (oc_grow.py:82). Verified end to end: the")
    say("       same four draws before and after one maybe_grow differ, and writing the same")
    say("       fit inside a save/restore makes them match again. Anything downstream that")
    say("       samples after a gate decision -- dropout, an init, a decode -- gets a")
    say("       different stream depending on whether growth fired. This is the class of bug")
    say("       determinism.py exists to prevent; that it explains the 0.833-vs-1.000 copy")
    say("       discrepancy is a hypothesis, not something this test establishes.")
    say("   D2  Expert(seed=...) does not survive fit: __init__ seeds self.net from it, but")
    say("       fit() builds a fresh net per restart from seeds 1000+r (oc_grow.py:82-87),")
    say("       so two Experts constructed with seeds 11 and 999 are bitwise identical")
    say("       after fit. The comment in __init__ says a local generator pins the init;")
    say("       it pins an object that is never the one trained.")
    say("   D3  maybe_grow has no minimum held-out size (oc_grow.py:153). With n=1 the gain")
    say("       can only be -1, 0 or +1, so a single lucky item clears any margin <= 1 and")
    say("       buys 6,792 parameters; measured, kept=True. Any n <= 20 lets one item swing")
    say("       the decision past a 0.05 margin.")
    say("   Not a defect, but worth knowing: the gate takes `heldout` from the caller and")
    say("   does not check it is disjoint from `pending_x`. If a caller passes items the")
    say("   candidate trained on, the gain is measured on training data -- measured here at")
    say("   1.000 vs 1.000, gain 0.00, so that particular leak deflates the gain and the")
    say("   gate refuses. Either way the check is the caller's job, and nothing in the")
    say("   docstring says so.")

    say("\nhonest scope:")
    say("   - the fixture is synthetic by design. n156 called it \"real data\"; this run does")
    say("     not, and nothing here transfers to language modelling without being re-run.")
    say("   - capacity is %d and the gate scores at most %d items, so a gain of 0.05 is"
        % (CAPACITY, 64))
    say("     %d items on a 64-item held-out. The margin is thin; the CI is printed for"
        % max(1, round(MIN_GAIN * 64)))
    say("     every number for that reason.")
    say("   - only Grower.maybe_grow is exercised. Training quality (`fit`) is measured only")
    say("     as far as it bears on the keep/reject decision.")

    ok_all = (n_fail == 0) and not no_fs
    payload = {
        "data": "synthetic fixture -- NOT real data (n156 mislabelled it)",
        "det": det,
        "fixture": {"train": len(IDX_TRAIN), "gate": len(IDX_GATE), "report": len(IDX_REPORT),
                    "classes": N_CLASS, "capacity": CAPACITY, "min_gain": MIN_GAIN,
                    "content_collisions": collide, "class_counts":
                        torch.bincount(y, minlength=N_CLASS).tolist()},
        "criteria": [{k: v for k, v in c.items() if k != "n"} for c in CRITERIA],
        "n_pass": n_pass, "n_fail": n_fail, "n_total": len(CRITERIA),
        "all_failing_states_exercised": not no_fs,
        "unseen": {"state": round(sum(st_ok) / len(st_ok), 4),
                   "expert": round(sum(ex_ok) / len(ex_ok), 4),
                   "gain": round(rep["gain"], 4), "ci": [round(rep["lo"], 4),
                                                         round(rep["hi"], 4)],
                   "b": rep["b"], "c": rep["c"], "n": rep["n"]},
        "margin_cases": [{"label": c["label"], "want_kept": c["want"],
                          "kept": c["kept"], "gain": c["event"]["gain"]} for c in cases],
        "defects": ["D1 fit() reseeds and does not restore the global RNG (oc_grow.py:82)",
                    "D2 Expert(seed=) is discarded by fit (oc_grow.py:82-87)",
                    "D3 no minimum held-out size; n=1 suffices to keep (oc_grow.py:153)"],
        "verdict": ("all %d criteria hold" % len(CRITERIA)) if ok_all else
                   ("%d of %d criteria FAIL" % (n_fail, len(CRITERIA))),
        "runtime_s": None,
    }
    try:
        os.makedirs(RUNS, exist_ok=True)
        with io.open(OUT, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1, sort_keys=True, ensure_ascii=False)
        say("\nDONE in %.1fs -> %s" % (time.time() - t_start, OUT))
    except Exception as exc:                                # pragma: no cover
        say("\ncould not write %s: %s" % (OUT, exc))
    say("total %.1fs" % (time.time() - t_start))
    return 0


FIXTURE_X = None
FIXTURE_y = None

if __name__ == "__main__":
    raise SystemExit(main())
