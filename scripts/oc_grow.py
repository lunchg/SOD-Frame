"""oc_grow.py -- the growth trigger: when the state is full, train an expert from it.

This is the loop's missing link. n79 measured the two ends:

    context -> state      384 KB, 1536 items, no loss within capacity
    state   -> expert     +148,224 parameters, but only if someone TRAINS it

Nothing triggered that training. This module does, and it enforces the rules the earlier
probes established, rather than inventing new ones:

    WHEN TO GROW   the state has no free slot            (TRAIN_ROUTE R3: capacity, not time)
    WHAT TO TRAIN  the pairs accumulated since last growth
    HOW MANY       one expert per ds items               (n5: capacity = ds, a hard step)
    WHEN TO STOP   the candidate expert must beat the state on held-out items,
                   otherwise growing added parameters without adding ability

That last condition is the one that keeps the loop honest: n76/n77 measured that a conversion
can be worthless (0/32 both ways when the input has no structure). A trigger that fires on
capacity alone would keep adding parameters and never check they helped.

The gate is therefore:
    train a candidate expert on the accumulated pairs
    score it on items NOT given to it, against the state's own answer
    keep it only if it wins; otherwise keep accumulating
"""
from __future__ import annotations

import json
import os
from typing import Callable, Optional

import torch
import torch.nn as nn


class Expert:
    """one trained module: the parameter the loop grows by"""

    def __init__(self, d_in: int, d_out: int, width: int = 256,
                 seed: Optional[int] = None) -> None:
        self.d_in, self.d_out, self.width = d_in, d_out, width
        # INITIALISATION MUST NOT DEPEND ON THE GLOBAL RNG.
        # Measured: the same Expert.fit call reaches train accuracy 1.000 when the caller
        # has just seeded, and 0.125 when the global RNG happens to land on a bad init --
        # with identical data and identical steps. Grower's keep/reject decision therefore
        # depended on unrelated code that had run before it, which makes the gate a coin
        # flip on an unlucky seed rather than a measurement of the candidate.
        # A local generator pins the init so the decision is about the data.
        params = None
        if seed is None:
            params = torch.random.get_rng_state()
            torch.manual_seed(0)
        else:
            params = torch.random.get_rng_state()
            torch.manual_seed(int(seed))
        try:
            self.net = nn.Sequential(
                nn.Linear(d_in, width), nn.Tanh(),
                nn.Linear(width, width), nn.Tanh(),
                nn.Linear(width, d_out),
            )
        finally:
            torch.random.set_rng_state(params)
        self.trained = False
        self.score: Optional[float] = None

    def fit(self, X: torch.Tensor, y: torch.Tensor, steps: int = 2000,
            lr: float = 3e-3, restarts: int = 3) -> "Expert":
        """train, retrying from a few fixed initialisations and keeping the best.

        Measured: with identical data and 2000 steps, a candidate reached train accuracy
        0.125 on one init and 1.000 on another. A single init therefore measures the luck of
        the initialisation, not whether the data is learnable -- and Grower's keep/reject
        gate is built on that measurement. `restarts` makes the gate ask "can an expert
        learn this at all", which is the question it is supposed to be asking.

        Two defects found by the growth test's determinism check (v2_n159) and fixed here:

        D1  the loop called `torch.manual_seed(1000+r)` and never restored the global RNG, so
            every fit silently changed the random stream for all code that ran afterwards.
            The surrounding state is now saved and restored.

        D2  `Expert(seed=...)` was decorative: it fixed the init of `self.net`, but `fit`
            immediately rebuilt a NEW network for every restart and trained those, so the
            seed-pinned network was never the one returned. The first restart now trains
            `self.net` itself; later restarts use fixed seeds as before. Without this the
            constructor argument had no effect at all.
        """
        ce = nn.CrossEntropyLoss()
        rng_state = torch.random.get_rng_state()
        best_state = None
        best_loss = float("inf")
        try:
            for r in range(max(1, restarts)):
                if r == 0:
                    net = self.net                      # the seed-pinned one
                else:
                    torch.manual_seed(1000 + r)
                    net = nn.Sequential(
                        nn.Linear(self.d_in, self.width), nn.Tanh(),
                        nn.Linear(self.width, self.width), nn.Tanh(),
                        nn.Linear(self.width, self.d_out),
                    )
                opt = torch.optim.Adam(net.parameters(), lr=lr)
                for _ in range(steps):
                    loss = ce(net(X), y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    final = float(ce(net(X), y))
                if final < best_loss:
                    best_loss = final
                    best_state = {k: v.detach().clone()
                                  for k, v in net.state_dict().items()}
        finally:
            # D1: put the stream back, so the caller's randomness is not disturbed
            torch.random.set_rng_state(rng_state)
        self.net.load_state_dict(best_state)
        self.trained = True
        return self

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.net(X)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def state_dict(self):
        return self.net.state_dict()


class Grower:
    """watches the state, and trains an expert when the state is full AND a candidate wins.

    Parameters
    ----------
    capacity     items one state holds (n5: ds per block; 1536 for the 6x4 model state)
    min_gain     the candidate must beat the state by this fraction on held-out items,
                 or it is discarded and the pairs keep accumulating
    """

    def __init__(self, d_in: int, d_out: int, capacity: int,
                 min_gain: float = 0.05, width: int = 256) -> None:
        self.d_in, self.d_out = d_in, d_out
        self.capacity = capacity
        self.min_gain = min_gain
        self.width = width
        self.pending_x: list[torch.Tensor] = []
        self.pending_y: list[int] = []
        self.experts: list[Expert] = []
        self.events: list[dict] = []

    # ---------- accumulating ----------
    def observe(self, x: torch.Tensor, y: int) -> None:
        """record one (input, answer) pair from the stream"""
        self.pending_x.append(x.detach().clone())
        self.pending_y.append(int(y))

    @property
    def full(self) -> bool:
        return len(self.pending_x) >= self.capacity

    # ---------- the trigger ----------
    def maybe_grow(self, state_score: Callable[[torch.Tensor, int], Optional[int]],
                   heldout: list[tuple[torch.Tensor, int]],
                   min_heldout: int = 20) -> Optional[Expert]:
        """train a candidate expert and keep it only if it beats the state.

        `state_score(x, y)` returns what the STATE would answer, or None.
        `heldout` are pairs the candidate is scored on, never trained on.

        D3: there was no minimum on the held-out set, so with n=1 the gain can only be
        -1, 0 or +1 -- and +1 clears min_gain=0.05 trivially, spending 6792 parameters on
        the evidence of a single pair. The gate now refuses to decide below `min_heldout`
        and says so, rather than returning a number that looks like a measurement.
        """
        if not self.full or not heldout:
            return None
        if len(heldout) < min_heldout:
            self.events.append({
                "n_pairs": len(self.pending_x),
                "rejected_reason": "heldout too small (%d < %d): a gain over so few pairs "
                                   "is not evidence" % (len(heldout), min_heldout),
                "candidate_acc": None, "state_acc": None, "gain": None, "kept": False,
                "params": 0})
            return None

        X = torch.stack(self.pending_x).float()
        y = torch.tensor(self.pending_y)

        # the candidate is trained on the accumulated pairs only
        cand = Expert(self.d_in, self.d_out, self.width).fit(X, y)

        Xh = torch.stack([h[0] for h in heldout]).float()
        yh = torch.tensor([h[1] for h in heldout])
        with torch.no_grad():
            cand_pred = cand.net(Xh).argmax(-1)
        cand_acc = float((cand_pred == yh).float().mean())

        state_ok = 0
        for (hx, hy), cp in zip(heldout, cand_pred.tolist()):
            sv = state_score(hx, hy)
            state_ok += (sv == hy)
        state_acc = state_ok / len(heldout)

        gain = cand_acc - state_acc
        kept = gain >= self.min_gain
        self.events.append({
            "n_pairs": len(self.pending_x),
            "candidate_acc": round(cand_acc, 4),
            "state_acc": round(state_acc, 4),
            "gain": round(gain, 4),
            "kept": kept,
            "params": cand.n_params() if kept else 0,
        })

        if kept:
            cand.score = cand_acc
            self.experts.append(cand)
            self.pending_x, self.pending_y = [], []
            return cand
        return None

    # ---------- reporting ----------
    def total_params(self) -> int:
        return sum(e.n_params() for e in self.experts)

    def summary(self) -> dict:
        return {"experts": len(self.experts),
                "grown_params": self.total_params(),
                "pending": len(self.pending_x),
                "capacity": self.capacity,
                "events": self.events}


if __name__ == "__main__":
    # smoke test: a rule the state cannot learn, so growth must fire
    torch.manual_seed(0)
    d = 32
    n_classes = 64

    def make_x(i):
        g = torch.Generator().manual_seed(7 + i)
        v = torch.randn(d, generator=g)
        return v / v.norm()

    def rule(i):
        return (i * 13 + 5) % n_classes

    gr = Grower(d_in=d, d_out=n_classes, capacity=32, min_gain=0.05)

    seen = []
    for i in range(1, 33):
        x, y = make_x(i), rule(i)
        gr.observe(x, y)
        seen.append((x, y))

    # the state can only return answers it stored, so on unseen items it is at chance
    def state_score(x, y):
        # emulate: the state returns the nearest stored item's answer
        best, best_sim = None, -2
        for (sx, sy) in seen:
            sim = float(torch.nn.functional.cosine_similarity(
                x.unsqueeze(0), sx.unsqueeze(0)))
            if sim > best_sim:
                best, best_sim = sy, sim
        return best

    held = [(make_x(100 + i), rule(100 + i)) for i in range(16)]
    print("pending:", len(gr.pending_x), " full:", gr.full)
    e = gr.maybe_grow(state_score, held)
    print(json.dumps(gr.summary(), indent=1))
    print("\ngrew an expert:", e is not None)
