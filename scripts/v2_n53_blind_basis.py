"""n53: the blind-basis control that n52 was missing.

n52's comparison gave the closed-form method a polynomial basis {x, x^2, x^3, 1} and then
reported that it solved the quadratic 0.0000. That is not a fair test of "can a closed
form learn an unknown-form rule": x^2 was IN the basis, so the rule's form was known to
the method in advance. n50 already showed what happens when the form is known -- of
course it works.

The honest control is a BLIND basis: a set of functions chosen without looking at the
rule. Three blind bases are used, all of which a person could pick without knowing the
target:

    B_rand   random Fourier features  sin(w x + p) with random w, p
    B_rbf    Gaussian bumps at fixed positions
    B_cheb   Chebyshev polynomials up to degree 8 (a generic smooth basis)

If a blind basis solves R3/R4, then "unknown form" was not really unknown and layer 2 is
not needed. If it does not, n52's conclusion stands with a proper control.

The decisive number is the same as before: mean abs error on the interleaved test set,
judged against 2% of the target's std.
"""
import io
import json
import os
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n53_blind_basis.json")


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n53: blind-basis control -- is 'unknown form' really unknown? ==")

    X_all = torch.linspace(-1, 1, 240).unsqueeze(1)
    perm = torch.arange(240)
    tr_idx = perm[perm % 4 != 3]
    te_idx = perm[perm % 4 == 3]
    Xtr, Xte = X_all[tr_idx], X_all[te_idx]

    RULES = {
        "R3_piecewise": lambda x: torch.where(x < 0.6, x, 2 * x - 0.6),
        "R4_sine": lambda x: torch.sin(6 * x),
    }

    # ---- blind bases: fixed BEFORE seeing the targets ----
    torch.manual_seed(1234)
    W = torch.randn(64, 1) * 3.0                 # random frequencies
    P = torch.rand(64) * 6.283                   # random phases
    CENTERS = torch.linspace(-1, 1, 32)

    def B_fourier(x):
        return torch.sin(x @ W.T + P)

    def B_rbf(x):
        return torch.exp(-((x - CENTERS) ** 2) / 0.05)

    def B_cheb(x):
        cols = [torch.ones_like(x)]
        if True:
            cols.append(x)
        t0, t1 = torch.ones_like(x), x
        for _ in range(7):
            t2 = 2 * x * t1 - t0
            cols.append(t2)
            t0, t1 = t1, t2
        return torch.cat(cols, dim=1)

    BASES = {"B_fourier64": B_fourier, "B_rbf32": B_rbf, "B_cheb9": B_cheb}

    def mlp_fit(Xtr, ytr, Xte, yte, steps=6000):
        net = nn.Sequential(nn.Linear(1, 128), nn.Tanh(),
                            nn.Linear(128, 128), nn.Tanh(),
                            nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        for _ in range(steps):
            loss = ((net(Xtr) - ytr) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        with torch.no_grad():
            return float((net(Xte) - yte).abs().mean())

    results = {}
    for name, f in RULES.items():
        ytr, yte = f(Xtr), f(Xte)
        std = float(yte.std())
        thr = 0.02 * std
        row = {"std": round(std, 3), "threshold": round(thr, 4)}
        say("\n-- %s (std %.3f, threshold %.4f) --" % (name, std, thr))

        for bname, B in BASES.items():
            A = B(Xtr)
            w = torch.linalg.lstsq(A, ytr).solution
            e = float((B(Xte) @ w - yte).abs().mean())
            row[bname] = round(e, 4)
            say("   %-12s closed-form err %.4f  %s"
                % (bname, e, "OK" if e < thr else "fail"))

        e_mlp = mlp_fit(Xtr, ytr, Xte, yte)
        row["mlp"] = round(e_mlp, 4)
        say("   %-12s gradient err    %.4f  %s"
            % ("MLP", e_mlp, "OK" if e_mlp < thr else "fail"))
        results[name] = row

    # ---- verdict ----
    say("\n== verdict ==")
    blind_solves = []
    grad_only = []
    for name, row in results.items():
        thr = row["threshold"]
        blind_ok = [(k, v) for k, v in row.items()
                    if k.startswith("B_") and isinstance(v, float) and v < thr]
        grad_ok = row["mlp"] < thr
        if blind_ok:
            blind_solves.append((name, blind_ok))
        if grad_ok and not blind_ok:
            grad_only.append(name)
        say("   %-14s blind basis solved: %-30s gradient: %s"
            % (name, blind_ok or "none", "OK" if grad_ok else "fail"))

    say("\n   rules solved by a blind basis : %s" % (blind_solves or "none"))
    say("   rules solved ONLY by gradients: %s" % (grad_only or "none"))
    say("")
    if grad_only:
        say("   -> n52's conclusion holds under a proper control:")
        say("      an unknown-form rule is not solvable by a guessed basis, but is by")
        say("      gradients. Layer 2 is needed for exactly that class.")
    else:
        say("   -> a blind basis sufficed; n52's conclusion was an artifact of giving")
        say("      the closed form the right basis in advance.")

    json.dump({"results": results, "blind_solves": [b[0] for b in blind_solves],
               "gradient_only": grad_only,
               "note": "bases fixed before seeing targets"},
              io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
