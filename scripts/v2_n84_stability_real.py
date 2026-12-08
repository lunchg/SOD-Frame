"""n84: the stability test n83 failed to run -- with keys that are NOT orthogonal.

n83 used torch.eye as the key basis, so the Gram matrix was the identity and its condition
number was exactly 1.0 for every ds. Under that condition nothing can go wrong: G^-1 = I, no
inversion error exists, and the "100% at ds=2048" result says nothing about real use.

Real keys are near-orthogonal at best and correlated at worst. Conditions measured here:

    A  random unit keys            typical case for content addressing
    B  correlated keys             rho in {0, 0.5, 0.9, 0.99} -- deliberate overlap
    C  clustered keys              many keys drawn from few directions

For each: exact recall at full capacity, condition number, and whether float64 rescues it.
The point is to find the ds at which it actually breaks, and what fixes it, since that is
the question "how do we keep it stable" is really asking.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n84_stability_real.json")


def say(*a):
    print(*a, flush=True)


def gram_and_exact(K, V, dtype=torch.float32):
    """fit M from (K, V) and measure exact recall at full capacity"""
    K = K.to(dtype)
    V = V.to(dtype)
    M = V.T @ K
    G = K @ K.T + 1e-6 * torch.eye(K.shape[0], dtype=dtype)
    cond = float(torch.linalg.cond(G))
    Vall = (M @ K.T) @ torch.linalg.inv(G)
    ok = 0
    for i in range(K.shape[0]):
        sims = torch.nn.functional.cosine_similarity(
            (M @ K[i]).unsqueeze(0), Vall.T, dim=1)
        ok += (int(sims.argmax()) == i)
    return ok, cond


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n84: stability with keys that are NOT orthogonal ==")

    DS_LIST = (64, 128, 256, 512, 1024)
    rows = []

    # ---------- A: random unit keys ----------
    say("\n-- A: random unit keys, full capacity K = ds --")
    say("   %-6s %-10s %-10s %12s" % ("ds", "f32", "f64", "cond"))
    for ds in DS_LIST:
        g = torch.Generator().manual_seed(ds)
        K = torch.randn(ds, ds, generator=g)
        K = K / K.norm(dim=1, keepdim=True)
        V = torch.eye(ds)
        ok32, cond = gram_and_exact(K, V, torch.float32)
        ok64, _ = gram_and_exact(K, V, torch.float64)
        rows.append({"case": "random", "ds": ds, "f32": ok32, "f64": ok64,
                     "cond": cond})
        say("   %-6d %-10s %-10s %12.1f"
            % (ds, "%d/%d" % (ok32, ds), "%d/%d" % (ok64, ds), cond))

    # ---------- B: correlated keys ----------
    say("\n-- B: correlated keys (rho = overlap with a shared component) --")
    say("   %-6s %-6s %-10s %-10s %12s" % ("ds", "rho", "f32", "f64", "cond"))
    for ds in (128, 512):
        for rho in (0.0, 0.5, 0.9, 0.99):
            g = torch.Generator().manual_seed(ds + int(rho * 100))
            shared = torch.randn(1, ds, generator=g)
            shared = shared / shared.norm()
            R = torch.randn(ds, ds, generator=g)
            R = R / R.norm(dim=1, keepdim=True)
            K = (1 - rho) * R + rho * shared
            K = K / K.norm(dim=1, keepdim=True)
            V = torch.eye(ds)
            ok32, cond = gram_and_exact(K, V, torch.float32)
            ok64, _ = gram_and_exact(K, V, torch.float64)
            rows.append({"case": "correlated", "ds": ds, "rho": rho,
                         "f32": ok32, "f64": ok64, "cond": cond})
            say("   %-6d %-6.2f %-10s %-10s %12.1f"
                % (ds, rho, "%d/%d" % (ok32, ds), "%d/%d" % (ok64, ds), cond))

    # ---------- C: clustered ----------
    say("\n-- C: clustered keys (drawn from few directions) --")
    for ds in (256, 1024):
        n_clusters = 8
        g = torch.Generator().manual_seed(ds + 7)
        centers = torch.randn(n_clusters, ds, generator=g)
        centers = centers / centers.norm(dim=1, keepdim=True)
        idx = torch.randint(0, n_clusters, (ds,), generator=g)
        K = centers[idx] + 0.05 * torch.randn(ds, ds, generator=g)
        K = K / K.norm(dim=1, keepdim=True)
        V = torch.eye(ds)
        ok32, cond = gram_and_exact(K, V, torch.float32)
        ok64, _ = gram_and_exact(K, V, torch.float64)
        rows.append({"case": "clustered", "ds": ds, "clusters": n_clusters,
                     "f32": ok32, "f64": ok64, "cond": cond})
        say("   ds=%-5d f32 %-10s f64 %-10s cond %.1e"
            % (ds, "%d/%d" % (ok32, ds), "%d/%d" % (ok64, ds), cond))

    # ---------- the verdict ----------
    say("\n== where it actually breaks ==")
    broken32 = [r for r in rows if r["f32"] < r["ds"]]
    saved64 = [r for r in broken32 if r["f64"] == r["ds"]]
    say("   cases where f32 was not exact      : %d/%d" % (len(broken32), len(rows)))
    say("   of those, f64 rescued              : %d" % len(saved64))
    for r in broken32[:6]:
        say("      %-10s ds=%-5d rho=%-5s f32 %d/%-5d f64 %d/%-5d cond %.1e"
            % (r["case"], r["ds"], r.get("rho", "-"), r["f32"], r["ds"],
               r["f64"], r["ds"], r["cond"]))

    out = {"rows": rows, "broken_f32": len(broken32),
           "rescued_by_f64": len(saved64)}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
