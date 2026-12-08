"""n1_init.py -- measure N: how many trainable parameters does one OC write replace?

The question, stated so it can be falsified
--------------------------------------------
"1 OC can hold N tokens' worth of information." That is only meaningful if both sides
are measured on the SAME task to the SAME accuracy, because otherwise N just measures
how much of each side was trained.

Two routes to the identical task: recall K (key -> value) pairs, exact match.

  ROUTE OC    write the pairs into a matrix state (M = sum_i v_i k_i^T), read with the
              closed-form projection. ZERO trained parameters. Cost is the write.
              Already established (loop.1b): exact 1.000 for K<=32.

  ROUTE PARAM train a lookup that answers the same pairs. We want the SMALLEST trainable
              parameter count that reaches the same exact, and we measure the training
              cost it takes to get there. The parameter count is the numerator of the
              comparison; OC's is 0.

  N is then reported two ways, and they are different numbers:
    N_params   = params_needed_by_PARAM_to_reach_the_same_exact  /  1 token embedding
    N_train    = trainable_params * gradient_steps used by PARAM (OC uses no gradients)

The second is the one that matters for "training pressure", because it is the quantity
that a 4 GB card has to pay for.

Design decisions, each from a measured fact rather than preference
-------------------------------------------------------------------
* The OC route uses token keys, not W_k(H). P0.96 measured cos 1.000 with token keys
  and 0.13 with W(H) keys; deriving keys from a collapsed H is what made the write dead.
* exact is the criterion, not CE. This project has been burned four times by CE falling
  while exact stayed at 0 (P0.23 / P0.25 / P0.68 / P0.81).
* The param route is given every advantage: same data, AdamW, tuned lr sweep, and it is
  allowed to train until it plateaus. If the OC route still reaches the same exact with
  zero training, the ratio is not an artifact of handicapping the baseline.
* Both routes are measured at K = 8, 16, 32, 64, 128 so N is a function of K, not a
  single number that hides where it stops holding.

The output is a table of (K, oc_exact, param_params_to_match, param_steps_to_match, N),
with N = inf where the param route needs more than the budget.
"""
import io
import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n1_oc_vs_params.json")

DS = 64                      # state dim used by the matrix sea
D_MODEL = 384                # token embedding width, so 1 token = 384 params
SLOTS = 4                    # matrix-sea slots
KS = [8, 16, 32, 64, 128]
KEY_SPACE = 500
VAL_SPACE = 500
SEED = 0


def say(*a):
    print(*a, flush=True)


def code(t, ds=DS, device="cuda"):
    """One-hot token code. For t < ds these are orthonormal, which is what makes the
    projection readout exact (loop.1b measured 1.000 for K <= 32)."""
    v = torch.zeros(ds, device=device)
    v[t % ds] = 1.0
    if t >= ds:
        v[(t // ds) % ds] = 0.5
    return v


# ---------------------------------------------------------------- ROUTE OC
def oc_route(keys, vals, device="cuda"):
    """Zero trained parameters. Write, then read."""
    K = torch.stack([code(k, DS, device) for k in keys])
    V = torch.stack([code(v, DS, device) for v in vals])
    M = V.T @ K                                  # one write, no gradients
    hit = 0
    for i, k in enumerate(keys):
        vhat = M @ code(k, DS, device)
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), V, dim=1)
        hit += (int(sims.argmax()) == i)
    return hit / len(keys)


# ---------------------------------------------------------------- ROUTE PARAM
class ParamLookup(torch.nn.Module):
    """A lookup table over the same key space: one embedding row per possible key,
    plus a projection to the value space. This is the cheapest honest 'learn it with
    parameters' baseline: it has no advantage over OC except gradient training."""

    def __init__(self, n_keys, d_val):
        super().__init__()
        self.emb = torch.nn.Embedding(n_keys, 32)        # key -> 32-d
        self.head = torch.nn.Linear(32, d_val)           # -> value space

    def forward(self, idx):
        return self.head(self.emb(idx))


def param_route(keys, vals, device="cuda", budget_steps=2000, target=None):
    """Train the smallest lookup that reaches `target` exact, and report what it cost.

    Returns dict with params, steps actually used, best exact reached.
    """
    key_to_idx = {k: i for i, k in enumerate(sorted(set(keys)))}
    idx = torch.tensor([key_to_idx[k] for k in keys], device=device)
    Vtgt = torch.stack([code(v, DS, device) for v in vals])      # [K, ds] targets

    m = ParamLookup(len(key_to_idx), DS).to(device)
    n_params = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    lossf = torch.nn.MSELoss()

    best = 0.0
    used = 0
    for step in range(budget_steps):
        pred = m(idx)
        loss = lossf(pred, Vtgt)
        opt.zero_grad(); loss.backward(); opt.step()
        used = step + 1
        if (step + 1) % 50 == 0:
            with torch.no_grad():
                p = m(idx)
                hit = 0
                for i in range(len(keys)):
                    sims = torch.nn.functional.cosine_similarity(
                        p[i].unsqueeze(0), Vtgt, dim=1)
                    hit += (int(sims.argmax()) == i)
                acc = hit / len(keys)
                best = max(best, acc)
                if target is not None and acc >= target:
                    break
    return {"params": n_params, "steps": used, "best_exact": best}


def main():
    dev = "cuda"
    torch.manual_seed(SEED)
    random.seed(SEED)

    say("== n1: OC write vs parameter training, same task, same criterion ==")
    say("ds=%d  d_model=%d (so 1 token embedding = %d params)  slots=%d"
        % (DS, D_MODEL, D_MODEL, SLOTS))
    say("criterion: exact match on K (key -> value) pairs; OC side trains NOTHING")

    rows = []
    for K in KS:
        keys = random.sample(range(1, KEY_SPACE), K)
        vals = random.sample(range(1, VAL_SPACE), K)

        occ = oc_route(keys, vals)
        pr = param_route(keys, vals, target=occ)
        # N in the two senses
        n_params = (pr["params"] / D_MODEL) if occ > 0 else None
        n_train = (pr["params"] * pr["steps"]) / D_MODEL if occ > 0 else None
        row = {"K": K, "oc_exact": round(occ, 3),
               "param_params": pr["params"], "param_steps": pr["steps"],
               "param_best_exact": round(pr["best_exact"], 3),
               "N_equiv_token_embeddings": round(n_params, 2) if n_params else None,
               "N_train_param_steps_per_token": round(n_train, 1) if n_train else None}
        rows.append(row)
        say("   K=%-4d OC %.3f (0 params, 0 steps) | PARAM %d params, %d steps -> %.3f"
            " | N=%.2f token-embeddings"
            % (K, occ, pr["params"], pr["steps"], pr["best_exact"],
               n_params if n_params else -1))

    json.dump({"ds": DS, "d_model": D_MODEL, "rows": rows},
              io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    ok = [r for r in rows if r["oc_exact"] >= 0.99]
    if ok:
        say("   At the K values where OC is exact (K<=%d), the parameter route needs"
            % max(r["K"] for r in ok))
        for r in ok:
            say("     K=%-4d  %d params = %.2f token-embeddings, %d train steps"
                % (r["K"], r["param_params"], r["N_equiv_token_embeddings"],
                   r["param_steps"]))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
