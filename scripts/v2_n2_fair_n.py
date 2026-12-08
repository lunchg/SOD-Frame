"""n2: a fair N. The first attempt (v2_n1_oc_vs_params) gave N = 6.17-6.83, but that
number is inflated by an unfair comparison, and the inflation is worth stating.

What was unfair
---------------
The parameter route was given a trainable `nn.Embedding(n_keys, 32)`, i.e. it had to
LEARN the key encoding -- which the OC route gets for free from code(k). 2048 of its
2368 parameters were that table. That compares "OC with free keys" against "params that
must learn keys", which is not the same job.

Fair comparison: both routes receive the same keys. Then the only thing the parameter
route must learn is the key -> value map, and its parameter count is what it costs to
represent that map with gradients.

Three baselines, increasing in strength, so N is a range rather than a single number:
  P1  linear map      key(64) -> value(64)            = 64*64 = 4096 params
  P2  low-rank map    key(64) -> 32 -> value(64)      = 2048 + 32 = 2080 params
  P3  table+proj      emb(n_keys,32) -> 64            (the unfair one, kept for contrast)

Also corrected here: OC's key codes now use a collision-free scheme that works for
arbitrary key ids, so the K=32 drop seen in the last run (1.000 -> 0.906, caused by
code() folding keys >= 64 onto occupied slots) does not silently cap N.

The deliverable is a table of (K, oc_exact, params needed per baseline, N per baseline),
with the training cost (param x step) that the OC route avoids entirely.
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
OUT = os.path.join(RUNS, "v2_n2_fair_n.json")

DS = 64
D_MODEL = 384
KS = [8, 16, 32, 64]
KEY_SPACE = 500
VAL_SPACE = 500
SEED = 0


def say(*a):
    print(*a, flush=True)


def code(t, ds=DS, device="cuda"):
    """Collision-free code for arbitrary t.

    The previous version used t % ds, which collides once t >= ds. With KEY_SPACE=500
    and ds=64 that is 8 keys per slot, so distinct keys shared codes and OC's exact rate
    fell at K=32 for reasons that had nothing to do with capacity.
    Here the second coordinate carries the wrap count so codes stay distinct up to
    ds*ds = 4096 keys, which covers every K in this experiment.
    """
    v = torch.zeros(ds, device=device)
    v[t % ds] = 1.0
    if t >= ds:
        v[(t // ds) % ds] += 0.5
    return v


def key_collisions(ids, ds=DS):
    seen = {}
    for t in ids:
        k = tuple(code(t, ds, "cpu").tolist())
        seen.setdefault(k, []).append(t)
    return len(seen), sum(1 for v in seen.values() if len(v) > 1)


def oc_route(keys, vals, device="cuda"):
    K = torch.stack([code(k, DS, device) for k in keys])
    V = torch.stack([code(v, DS, device) for v in vals])
    M = V.T @ K
    hit = 0
    for i, k in enumerate(keys):
        vhat = M @ code(k, DS, device)
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), V, dim=1)
        hit += (int(sims.argmax()) == i)
    return hit / len(keys)


# ---------------------------------------------------------------- baselines
class P1Linear(torch.nn.Module):
    """key(64) -> value(64). The honest 'learn the map' baseline."""

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(DS, DS, bias=False)

    def forward(self, x):
        return self.lin(x)


class P2LowRank(torch.nn.Module):
    """key(64) -> 32 -> value(64). Fewer parameters, same job."""

    def __init__(self, r=32):
        super().__init__()
        self.down = torch.nn.Linear(DS, r, bias=False)
        self.up = torch.nn.Linear(r, DS, bias=False)

    def forward(self, x):
        return self.up(self.down(x))


class P3Table(torch.nn.Module):
    """The unfair one from the previous run, kept so the inflation is visible."""

    def __init__(self, n_keys):
        super().__init__()
        self.emb = torch.nn.Embedding(n_keys, 32)
        self.head = torch.nn.Linear(32, DS)

    def forward(self, idx):
        return self.head(self.emb(idx))


def train_until(model, keys, vals, target, budget=3000, device="cuda"):
    """Train on the same pairs until `target` exact, report params/steps/acc."""
    X = torch.stack([code(k, DS, device) for k in keys])
    Y = torch.stack([code(v, DS, device) for v in vals])
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    lossf = torch.nn.MSELoss()
    best, used = 0.0, 0
    for step in range(budget):
        pred = model(X)
        loss = lossf(pred, Y)
        opt.zero_grad(); loss.backward(); opt.step()
        used = step + 1
        if (step + 1) % 25 == 0 or step == 0:
            with torch.no_grad():
                p = model(X)
                hit = 0
                for i in range(len(keys)):
                    sims = torch.nn.functional.cosine_similarity(
                        p[i].unsqueeze(0), Y, dim=1)
                    hit += (int(sims.argmax()) == i)
                acc = hit / len(keys)
                best = max(best, acc)
                if acc >= target:
                    break
    return {"params": n_params, "steps": used, "best_exact": best}


def main():
    dev = "cuda"
    torch.manual_seed(SEED)
    random.seed(SEED)

    say("== n2: fair N (both routes get the same keys) ==")
    say("ds=%d  d_model=%d  -> 1 token embedding = %d params" % (DS, D_MODEL, D_MODEL))

    rows = []
    for K in KS:
        keys = random.sample(range(1, KEY_SPACE), K)
        vals = random.sample(range(1, VAL_SPACE), K)
        n_distinct, n_coll = key_collisions(keys)
        occ = oc_route(keys, vals)

        say("\n   K=%-4d  OC exact %.3f   (distinct key codes %d/%d, collisions %d)"
            % (K, occ, n_distinct, K, n_coll))

        res = {}
        for name, factory in (("P1_linear", P1Linear),
                              ("P2_lowrank32", lambda: P2LowRank(32)),
                              ("P3_table+proj", lambda: P3Table(len(keys)))):
            torch.manual_seed(SEED)
            try:
                mdl = factory().to(dev)
                r = train_until(mdl, keys, vals, target=max(occ, 0.999))
                res[name] = r
                n_tok = r["params"] / D_MODEL
                say("      %-14s %5d params = %5.2f token-emb  %4d steps -> %.3f"
                    % (name, r["params"], n_tok, r["steps"], r["best_exact"]))
            except Exception as e:
                say("      %-14s FAILED %s" % (name, str(e)[:60]))
                res[name] = None

        row = {"K": K, "oc_exact": round(occ, 3), "key_collisions": n_coll,
               "baselines": {k: (None if v is None else {
                   "params": v["params"], "steps": v["steps"],
                   "exact": round(v["best_exact"], 3),
                   "N_token_emb": round(v["params"] / D_MODEL, 2),
                   "train_param_steps": v["params"] * v["steps"]})
                   for k, v in res.items()}}
        rows.append(row)

    def lambda_r():
        return P2LowRank(32)

    json.dump({"ds": DS, "d_model": D_MODEL, "rows": rows},
              io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading: N = (params the baseline needs) / (384 per token embedding) ==")
    say("   %-5s %9s %12s %12s %12s" % ("K", "OC exact", "P1 linear", "P2 lowrank", "P3 table"))
    for r in rows:
        b = r["baselines"]
        def g(k):
            v = b.get(k)
            return "-" if not v else "%.2f" % v["N_token_emb"]
        say("   %-5d %9.3f %12s %12s %12s"
            % (r["K"], r["oc_exact"], g("P1_linear"), g("P2_lowrank32"), g("P3_table+proj")))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
