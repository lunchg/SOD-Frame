"""n55: does the closed form's advantage survive in higher dimensions?

n54 measured a 1-D setting where the closed form (P Fourier features, one least-squares
pass) beat an equal-parameter MLP 7-0. Two confounds were named: the basis was Fourier,
which suits sine targets, and the input was 1-D.

Dimension is the confound that matters most, because it changes the CURSE OF
DIMENSIONALITY in opposite directions for the two methods:

    closed form   needs enough samples to fit P parameters. In d dimensions the surface
                  gets sparse exponentially fast, so a fixed P stops covering it.
    MLP           shares weights across the input, so its sample requirement grows more
                  slowly in d.

So the prediction to test is concrete: as d grows, a FIXED-P closed form should degrade
faster than an equal-parameter MLP. If that happens, layer 2's value is dimensional
scaling, not rule-fitting -- a much more defensible statement than n54's.

Measured for d in {1, 2, 4, 8, 16, 32, 64}:
    closed form with P Fourier features        P params, one lstsq pass
    MLP with approximately P parameters        P params, gradient descent
    same N training samples for both (N fixed, so sample density per dimension falls)

The sample budget is held FIXED rather than scaled with d, because that is the regime an
on-device model actually faces: it does not get exponentially more examples when the
input gets wider.
"""
import io
import json
import os
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n55_high_dim.json")


def say(*a):
    print(*a, flush=True)


def count_params(mod):
    return sum(p.numel() for p in mod.parameters())


def mlp_budget(d, target):
    """an MLP whose parameter count is close to target, given input width d"""
    best, best_w = None, None
    for width in range(2, 256, 2):
        net = nn.Sequential(nn.Linear(d, width), nn.Tanh(),
                            nn.Linear(width, width), nn.Tanh(),
                            nn.Linear(width, 1))
        p = count_params(net)
        if best is None or abs(p - target) < abs(best - target):
            best, best_w = p, net
        if p > 4 * target:
            break
    return best_w, best


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n55: closed form vs equal-parameter MLP as dimension grows ==")

    N_TRAIN = 2000          # fixed, so density per dimension falls as d rises
    N_TEST = 500
    P = 64                  # parameter budget for both

    RULES = {
        # a rule that is NOT a pure sinusoid: sum of a sinusoid and a product
        "norm_sin": lambda X: torch.sin(3 * X.sum(-1, keepdim=True)),
        "mixed":    lambda X: (torch.sin(2 * X[:, :1]) * X[:, -1:].clamp(-2, 2)
                               + 0.5 * X.sum(-1, keepdim=True)),
    }

    rows = []
    for d in (1, 2, 4, 8, 16, 32, 64):
        Xtr = torch.randn(N_TRAIN, d) * 0.5
        Xte = torch.randn(N_TEST, d) * 0.5
        for name, f in RULES.items():
            ytr, yte = f(Xtr), f(Xte)
            std = float(yte.std())
            thr = 0.02 * std

            # closed form: P random Fourier features over a random projection
            torch.manual_seed(1000 + d)
            Wf = torch.randn(P, d) / max(1.0, d ** 0.5)
            Pf = torch.rand(P) * 6.283

            def B(X):
                return torch.sin(X @ Wf.T + Pf)

            w = torch.linalg.lstsq(B(Xtr), ytr).solution
            e_cf = float((B(Xte) @ w - yte).abs().mean())

            # MLP with the same budget
            net, mp = mlp_budget(d, P)
            opt = torch.optim.Adam(net.parameters(), lr=3e-3)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3000)
            for _ in range(3000):
                loss = ((net(Xtr) - ytr) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            with torch.no_grad():
                e_mlp = float((net(Xte) - yte).abs().mean())

            rel_cf = e_cf / max(1e-9, std)
            rel_mlp = e_mlp / max(1e-9, std)
            rows.append({"d": d, "rule": name, "std": round(std, 3),
                         "closed_par": P, "closed_err": round(e_cf, 4),
                         "closed_rel": round(rel_cf, 4),
                         "mlp_par": mp, "mlp_err": round(e_mlp, 4),
                         "mlp_rel": round(rel_mlp, 4),
                         "cf_ok": e_cf < thr, "mlp_ok": e_mlp < thr})
            say("   d=%-3d %-9s std %.2f | closed %.4f (rel %.3f) %-4s"
                " | mlp(%d) %.4f (rel %.3f) %-4s"
                % (d, name, std, e_cf, rel_cf, "OK" if e_cf < thr else "fail",
                   mp, e_mlp, rel_mlp, "OK" if e_mlp < thr else "fail"))

    # ---- the trend: does the closed form degrade faster? ----
    say("\n== does the closed form degrade faster with dimension? ==")
    say("   %-4s %-9s %10s %10s %8s" % ("d", "rule", "closed_rel", "mlp_rel", "winner"))
    win = {"closed": 0, "mlp": 0, "tie": 0}
    for r in rows:
        if r["closed_rel"] < r["mlp_rel"] * 0.9:
            w = "closed"
        elif r["mlp_rel"] < r["closed_rel"] * 0.9:
            w = "mlp"
        else:
            w = "tie"
        win[w] += 1
        say("   %-4d %-9s %10.4f %10.4f %8s"
            % (r["d"], r["rule"], r["closed_rel"], r["mlp_rel"], w))

    say("\n   totals: closed %d, mlp %d, tie %d" % (win["closed"], win["mlp"], win["tie"]))

    # per-rule trend at the extremes
    say("\n   at d=1 vs d=64:")
    for name in RULES:
        a = next(r for r in rows if r["d"] == 1 and r["rule"] == name)
        b = next(r for r in rows if r["d"] == 64 and r["rule"] == name)
        say("   %-9s closed_rel %.3f -> %.3f (x%.1f)   mlp_rel %.3f -> %.3f (x%.1f)"
            % (name, a["closed_rel"], b["closed_rel"],
               b["closed_rel"] / max(1e-9, a["closed_rel"]),
               a["mlp_rel"], b["mlp_rel"],
               b["mlp_rel"] / max(1e-9, a["mlp_rel"])))

    json.dump({"rows": rows, "wins": win, "N_train": N_TRAIN, "P": P},
              io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
