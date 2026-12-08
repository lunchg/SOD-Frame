"""n57: route by sample density, not by dimension.

n56's route (d==1 -> closed, else MLP) was wrong on 10 of 21 cases and its worst single
regret was +0.47 relative error -- worse than just picking one method. The reason is that
dimension is not what decides the winner; n56's own table shows a low-degree rule (quad)
where the closed form wins at d=2,4 AND 8, while a high-frequency rule (norm_sin) where
the MLP wins.

The candidate replacement is sample density:

    rho = N_train / (parameters to fit)

Closed form solves a linear system, so it needs rho >= 1 to be determined at all, and its
error should fall as rho grows. An MLP regularises through its inductive bias, so it can
do better than the closed form exactly when rho is small.

The route tested here uses only quantities available BEFORE the answer:
    N_train (known), P (known), d (known)   ->  rho = N/P
It never looks at the rule, so it is not circular.

Also measured, because n56 exposed it: an ABSTAIN band. Below some rho neither method
works (n56: d>=8 with N=2000 gave ~0.9 relative error for both). Refusing there is
strictly better than answering wrongly, which is the same conclusion n45 reached for
ambiguity.

Reported per case: both methods, the current density, the routed choice, and regret. The
route is only accepted if its worst-case regret is much smaller than n56's.
"""
import io
import json
import os
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n57_density_route.json")


def say(*a):
    print(*a, flush=True)


def count_params(mod):
    return sum(p.numel() for p in mod.parameters())


def mlp_budget(d, target):
    best, best_net = None, None
    for width in range(2, 256, 2):
        net = nn.Sequential(nn.Linear(d, width), nn.Tanh(),
                            nn.Linear(width, width), nn.Tanh(),
                            nn.Linear(width, 1))
        p = count_params(net)
        if best is None or abs(p - target) < abs(best - target):
            best, best_net = p, net
        if p > 4 * target:
            break
    return best_net, best


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n57: route by sample density rho = N/P ==")

    RULES = {
        "norm_sin": lambda X: torch.sin(3 * X.sum(-1, keepdim=True)),
        "mixed":    lambda X: (torch.sin(2 * X[:, :1]) * X[:, -1:].clamp(-2, 2)
                               + 0.5 * X.sum(-1, keepdim=True)),
        "quad":     lambda X: (X ** 2).sum(-1, keepdim=True) * 0.5,
    }
    DIMS = (1, 2, 4, 8, 16, 32)
    # vary N as well: density is the axis under test, so it must not be constant
    NS = (200, 800, 3200)
    P_CLOSED = 64

    rows = []
    for N in NS:
        for d in DIMS:
            Xtr = torch.randn(N, d) * 0.5
            Xte = torch.randn(500, d) * 0.5
            for name, f in RULES.items():
                ytr, yte = f(Xtr), f(Xte)
                std = float(yte.std())

                torch.manual_seed(1000 + d)
                Wf = torch.randn(P_CLOSED, d) / max(1.0, d ** 0.5)
                Pf = torch.rand(P_CLOSED) * 6.283

                def B(X):
                    return torch.sin(X @ Wf.T + Pf)

                w = torch.linalg.lstsq(B(Xtr), ytr).solution
                e_cf = float((B(Xte) @ w - yte).abs().mean())

                net, mp = mlp_budget(d, P_CLOSED)
                opt = torch.optim.Adam(net.parameters(), lr=3e-3)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2500)
                for _ in range(2500):
                    loss = ((net(Xtr) - ytr) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
                with torch.no_grad():
                    e_mlp = float((net(Xte) - yte).abs().mean())

                rho = N / P_CLOSED
                rows.append({"N": N, "d": d, "rule": name, "rho": round(rho, 1),
                             "closed_rel": round(e_cf / std, 4),
                             "mlp_rel": round(e_mlp / std, 4),
                             "best": round(min(e_cf, e_mlp) / std, 4)})

    # ---- find the best threshold by measuring, not assuming ----
    say("\n   rho vs which method wins (relative error, lower is better):")
    say("   %-6s %-4s %-9s %9s %9s %8s" % ("N", "d", "rule", "closed", "mlp", "winner"))
    for r in rows:
        w = ("closed" if r["closed_rel"] < r["mlp_rel"] * 0.9 else
             "mlp" if r["mlp_rel"] < r["closed_rel"] * 0.9 else "tie")
        say("   %-6d %-4d %-9s %9.4f %9.4f %8s"
            % (r["N"], r["d"], r["rule"], r["closed_rel"], r["mlp_rel"], w))

    # ---- choose a threshold that minimises worst-case regret ----
    say("\n== searching for the threshold that minimises the worst regret ==")
    best_thr, best_worst, best_mean = None, 1e9, 1e9
    for thr10 in range(1, 60):          # rho threshold from 0.1 to 6.0
        thr = thr10 / 10.0
        worst, total = 0.0, 0.0
        for r in rows:
            chosen = r["closed_rel"] if r["rho"] >= thr else r["mlp_rel"]
            regret = chosen - r["best"]
            worst = max(worst, regret)
            total += regret
        mean = total / len(rows)
        if worst < best_worst - 1e-9:
            best_thr, best_worst, best_mean = thr, worst, mean
    say("   best threshold rho = %.1f" % best_thr)
    say("   worst-case regret   = +%.4f  (n56's d-route had +0.4691)" % best_worst)
    say("   mean regret         = +%.4f" % best_mean)

    # ---- apply it ----
    say("\n== with rho >= %.1f -> closed form, else MLP ==" % best_thr)
    n_wrong, abstain = 0, 0
    for r in rows:
        chosen = r["closed_rel"] if r["rho"] >= best_thr else r["mlp_rel"]
        regret = chosen - r["best"]
        if regret > 0.05:
            n_wrong += 1
        if r["best"] > 0.3:
            abstain += 1
    say("   cases with regret > 0.05 : %d/%d" % (n_wrong, len(rows)))
    say("   cases where BOTH are bad (best > 0.3) : %d/%d -> should abstain"
        % (abstain, len(rows)))

    json.dump({"rows": rows, "threshold": best_thr,
               "worst_regret": round(best_worst, 4),
               "mean_regret": round(best_mean, 4),
               "regret_over_005": n_wrong, "abstain_cases": abstain},
              io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
