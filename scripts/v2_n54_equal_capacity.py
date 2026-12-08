"""n54: what does layer 2 actually buy, measured at equal capacity?

n53 showed a rich blind basis lets a closed form fit an unknown-form rule, which made
"layer 2 is required for unknown forms" false as stated. But that comparison was unfair in
the OTHER direction: the closed-form method was given 64 basis functions, i.e. 64 free
parameters, while the MLP had ~35,000. So n53 did not compare equal capacity either.

This probe fixes the capacity axis, which is the one that decides which layer is worth
paying for:

    same number of free parameters
    same training data (interleaved split, interpolation only)
    same rule set, including one the basis provably cannot represent

The decisive comparison is at EQUAL PARAMETER COUNT:

    closed form with P basis functions      P parameters, one pass, zero gradients
    MLP with P parameters                   P parameters, many gradient steps

If the closed form matches the MLP at equal P, layer 2 buys nothing for these rules. If
the MLP wins at equal P, layer 2 buys representational power per parameter -- which is a
real, quotable result rather than an artifact of giving one side 500x more capacity.

Also measured: the extrapolation regime, where a basis of compact support and a network
can differ qualitatively. That is reported separately because n52 learned the hard way
that mixing interpolation and extrapolation in one number hides which one is being tested.
"""
import io
import json
import os
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n54_equal_capacity.json")


def say(*a):
    print(*a, flush=True)


def count_params(mod):
    return sum(p.numel() for p in mod.parameters())


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n54: what does layer 2 buy at EQUAL parameter count? ==")

    X_all = torch.linspace(-1, 1, 240).unsqueeze(1)
    perm = torch.arange(240)
    Xtr, Xte = X_all[perm % 4 != 3], X_all[perm % 4 == 3]
    XEX = torch.linspace(1.05, 1.5, 40).unsqueeze(1)      # extrapolation region

    RULES = {
        "R3_piecewise": lambda x: torch.where(x < 0.6, x, 2 * x - 0.6),
        "R4_sine":      lambda x: torch.sin(6 * x),
        "R5_product":   lambda x: torch.sin(6 * x) * x,
    }

    # MLP sized so its parameter count is close to a target
    def mlp_with_budget(target):
        for width in range(4, 512, 2):
            net = nn.Sequential(nn.Linear(1, width), nn.Tanh(),
                                nn.Linear(width, width), nn.Tanh(),
                                nn.Linear(width, 1))
            if count_params(net) >= target:
                return net, width
        return net, -1

    results = {}
    for name, f in RULES.items():
        ytr, yte = f(Xtr), f(Xte)
        std = float(yte.std())
        thr = 0.02 * std
        row = {"std": round(std, 3), "threshold": round(thr, 4), "by_budget": {}}
        say("\n-- %s (std %.3f, threshold %.4f) --" % (name, std, thr))

        for P in (8, 16, 32, 64):
            # closed form: P random Fourier features (blind), fit by lstsq
            torch.manual_seed(100 + P)
            Wf = torch.randn(P, 1) * 3.0
            Pf = torch.rand(P) * 6.283

            def B(x):
                return torch.sin(x @ Wf.T + Pf)

            w = torch.linalg.lstsq(B(Xtr), ytr).solution
            e_cf = float((B(Xte) @ w - yte).abs().mean())
            e_cf_ex = float((B(XEX) @ w - f(XEX)).abs().mean())

            # MLP with the SAME parameter budget
            net, width = mlp_with_budget(P)
            opt = torch.optim.Adam(net.parameters(), lr=3e-3)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4000)
            for _ in range(4000):
                loss = ((net(Xtr) - ytr) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            with torch.no_grad():
                e_mlp = float((net(Xte) - yte).abs().mean())
                e_mlp_ex = float((net(XEX) - f(XEX)).abs().mean())

            mp = count_params(net)
            row["by_budget"][P] = {
                "closed_form_par": P, "closed_form_test": round(e_cf, 4),
                "closed_form_extrap": round(e_cf_ex, 4),
                "mlp_par": mp, "mlp_width": width,
                "mlp_test": round(e_mlp, 4), "mlp_extrap": round(e_mlp_ex, 4),
                "cf_ok": e_cf < thr, "mlp_ok": e_mlp < thr}
            say("   budget ~%-3d | closed(%2d par) test %.4f extrap %.3f %-4s"
                " | mlp(%d par) test %.4f extrap %.3f %-4s"
                % (P, P, e_cf, e_cf_ex, "OK" if e_cf < thr else "fail",
                   mp, e_mlp, e_mlp_ex, "OK" if e_mlp < thr else "fail"))
        results[name] = row

    # ---- verdict at equal capacity ----
    say("\n== verdict at equal parameter budget ==")
    cf_wins = mlp_wins = ties = 0
    for name, row in results.items():
        say("   %s:" % name)
        for P, r in row["by_budget"].items():
            c, m = r["cf_ok"], r["mlp_ok"]
            if c and not m:
                cf_wins += 1
                tag = "closed form wins"
            elif m and not c:
                mlp_wins += 1
                tag = "MLP wins"
            elif c and m:
                ties += 1
                tag = "both ok"
            else:
                tag = "both fail"
            say("      P=%-3d %s" % (P, tag))
    say("\n   closed-form wins %d, MLP wins %d, both ok %d (cells: %d)"
        % (cf_wins, mlp_wins, ties, sum(len(r["by_budget"]) for r in results.values())))

    # ---- extrapolation, reported separately ----
    say("\n== extrapolation (x in 1.05..1.5, outside training) ==")
    for name, row in results.items():
        # keys are the integer budgets, not strings
        r = row["by_budget"][64]
        say("   %-14s closed %.3f   mlp %.3f"
            % (name, r["closed_form_extrap"], r["mlp_extrap"]))

    json.dump(results, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
