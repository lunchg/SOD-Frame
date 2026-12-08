"""n5: is OC's capacity full or not? Answer by measuring the capacity curve properly.

The contradiction to resolve first
----------------------------------
The same (ds=64, K=32) has measured 1.000 (loop.1b), 0.906 (n2) and 0.938 (n4).
That spread cannot be capacity -- it is the key ENCODING changing between runs:

    loop.1b  key space 1..200   with code(t) = onehot(t%ds) [+0.5 at t//ds % ds]
    n2/n4    key space 1..500   -> more keys wrap past ds, codes are no longer
                                   one-hot (norm sqrt(1.25) instead of 1) and
                                   lose orthogonality, which is exactly what the
                                   projection readout depends on

So "capacity" cannot be quoted without fixing the encoding. This probe holds the
encoding fixed and sweeps K for several ds, which is the only way to get a curve:

    keys are the first K integers 0..K-1   (no wrap: K <= ds*ds)
    code    = one-hot at key index, L2-normalised  (orthonormal set while K <= ds)
    readout = projection (v_hat = M q) and gram, both zero-training
    exact   = nearest written value by cosine == own index

Two capacities are then reported separately, because they answer different questions:

    K_orth   the largest K with exact >= 0.99  when codes are orthonormal (K <= ds)
    K_beyond the largest K with exact >= 0.99 for K > ds, where codes MUST overlap
             in one ds-dimensional space -- this is where "is it full" shows up

If K_beyond stays 0, capacity is capped at ds and the state is FULL at K=ds: adding
storage (more slots) is then the only lever, which is a structural answer.
If K_beyond > 0, the capacity exceeds ds and N should be measured as a curve, not a
point.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n5_capacity_curve.json")

KS_RELATIVE = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]   # multiples of ds
DSS = [32, 64, 128]


def say(*a):
    print(*a, flush=True)


def code(i, ds, device="cuda"):
    """Orthonormal for i < ds. For i >= ds, fold deterministically but KEEP unit norm so
    the only thing that degrades is orthogonality, not scale."""
    v = torch.zeros(ds, device=device)
    if i < ds:
        v[i] = 1.0
    else:
        v[i % ds] = 1.0
        v[(i // ds) % ds] += 0.5 / (1 + i // (ds * ds))
        v = v / v.norm()
    return v


def run(K, ds, device="cuda"):
    idx = list(range(K))
    Kt = torch.stack([code(i, ds, device) for i in idx])
    # values: distinct codes from the same space, shifted so no accidental alignment
    Vt = torch.stack([code((i * 7919) % (ds * ds) if ds * ds > 1 else 0, ds, device)
                      for i in idx])
    M = Vt.T @ Kt

    # orthonormality of the key set
    G = Kt @ Kt.T
    off = G - torch.diag(torch.diagonal(G))
    orth_err = float(off.abs().max())

    def exact_proj():
        hit = 0
        for i in range(K):
            vhat = M @ Kt[i]
            sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vt, dim=1)
            hit += (int(sims.argmax()) == i)
        return hit / K

    def exact_gram():
        Gk = Kt @ Kt.T + 1e-6 * torch.eye(K, device=device)
        Vall = (M @ Kt.T) @ torch.linalg.inv(Gk)
        hit = 0
        for i in range(K):
            vhat = M @ Kt[i]
            sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
            hit += (int(sims.argmax()) == i)
        return hit / K

    return {"K": K, "ds": ds, "K_over_ds": round(K / ds, 2),
            "orth_error": round(orth_err, 6),
            "proj": round(exact_proj(), 3), "gram": round(exact_gram(), 3)}


def main():
    torch.manual_seed(0)
    say("== n5: OC capacity curve, encoding held fixed ==")
    say("code = unit one-hot for i<ds (orthonormal), folded-but-unit for i>=ds")

    rows = []
    for ds in DSS:
        say("\n-- ds=%d --" % ds)
        say("   %6s %8s %10s %8s %8s" % ("K", "K/ds", "orth_err", "proj", "gram"))
        for mult in KS_RELATIVE:
            K = max(4, int(ds * mult))
            r = run(K, ds)
            rows.append(r)
            say("   %6d %8.2f %10.6f %8.3f %8.3f"
                % (r["K"], r["K_over_ds"], r["orth_error"], r["proj"], r["gram"]))

    json.dump({"rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading: where does exact fall below 0.99? ==")
    for ds in DSS:
        sub = [r for r in rows if r["ds"] == ds]
        ok = [r for r in sub if max(r["proj"], r["gram"]) >= 0.99]
        k_ok = max((r["K"] for r in ok), default=0)
        say("   ds=%-4d largest K with exact>=0.99: %-5d (= %.2f x ds)"
            % (ds, k_ok, k_ok / ds if ds else 0))

    say("\n== is the state FULL at K=ds? ==")
    for ds in DSS:
        sub = [r for r in rows if r["ds"] == ds]
        at = next((r for r in sub if r["K"] >= ds), None)
        beyond = [r for r in sub if r["K"] > ds]
        if at:
            say("   ds=%-4d at K=ds: %.3f   beyond ds: %s"
                % (ds, max(at["proj"], at["gram"]),
                   ", ".join("K=%d:%.2f" % (r["K"], max(r["proj"], r["gram"]))
                             for r in beyond)))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
