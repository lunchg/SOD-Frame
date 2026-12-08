"""n56: implement the hybrid (d=1 closed form, d>=2 MLP) and check it beats both.

The decision to take from n54/n55:

    d = 1   closed form wins   (n54: 7-0 at equal parameters)
    d >= 2  MLP wins           (n55: 8-2, and the gap widens with d)

A routing rule is only worth adopting if the ROUTED system is at least as good as the best
single method on every case. If the hybrid is merely "sometimes right", it is a liability,
because a wrong route is worse than a fixed choice.

So this probe measures three systems on the same cases and reports:

    always_closed    the closed form everywhere
    always_mlp       the MLP everywhere
    hybrid           d==1 -> closed, d>=2 -> MLP

and the decisive number is the hybrid's regret: how much worse it is than the
per-case-best method. Zero regret means the route is correct on every case measured.

One more thing has to be checked before routing is safe: the rule must be decidable from
the INPUT ALONE. Dimension is known before the answer is, so this route is legal -- unlike
routes that need to know the answer to choose a method. That property is stated and
asserted in the code, not assumed.
"""
import io
import json
import os
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n56_hybrid_route.json")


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


def fit_closed(Xtr, ytr, d, P=64, seed=0):
    torch.manual_seed(seed)
    Wf = torch.randn(P, d) / max(1.0, d ** 0.5)
    Pf = torch.rand(P) * 6.283

    def B(X):
        return torch.sin(X @ Wf.T + Pf)

    w = torch.linalg.lstsq(B(Xtr), ytr).solution
    return lambda X: B(X) @ w


def fit_mlp(Xtr, ytr, d, P=64, steps=3000):
    net, mp = mlp_budget(d, P)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        loss = ((net(Xtr) - ytr) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net, mp


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n56: the hybrid route, validated ==")

    RULES = {
        "norm_sin": lambda X: torch.sin(3 * X.sum(-1, keepdim=True)),
        "mixed":    lambda X: (torch.sin(2 * X[:, :1]) * X[:, -1:].clamp(-2, 2)
                               + 0.5 * X.sum(-1, keepdim=True)),
        "quad":     lambda X: (X ** 2).sum(-1, keepdim=True) * 0.5,
    }
    DIMS = (1, 2, 4, 8, 16, 32, 64)
    N_TRAIN, N_TEST = 2000, 500

    rows = []
    for d in DIMS:
        Xtr = torch.randn(N_TRAIN, d) * 0.5
        Xte = torch.randn(N_TEST, d) * 0.5
        for name, f in RULES.items():
            ytr, yte = f(Xtr), f(Xte)
            std = float(yte.std())

            cf = fit_closed(Xtr, ytr, d, seed=1000 + d)
            with torch.no_grad():
                e_cf = float((cf(Xte) - yte).abs().mean())

            net, mp = fit_mlp(Xtr, ytr, d)
            with torch.no_grad():
                e_mlp = float((net(Xte) - yte).abs().mean())

            # ---- the route: dimension is known from the INPUT, before any answer ----
            assert d >= 1, "dimension must be positive"
            route = "closed" if d == 1 else "mlp"
            e_hyb = e_cf if route == "closed" else e_mlp

            best_single = min(e_cf, e_mlp)
            regret = e_hyb - best_single
            rows.append({"d": d, "rule": name, "std": round(std, 3),
                         "closed_rel": round(e_cf / std, 4),
                         "mlp_rel": round(e_mlp / std, 4),
                         "route": route,
                         "hybrid_rel": round(e_hyb / std, 4),
                         "regret_rel": round(regret / std, 4)})
            say("   d=%-3d %-9s closed %.4f  mlp %.4f  route=%-6s hybrid %.4f  regret %+.4f"
                % (d, name, e_cf / std, e_mlp / std, route, e_hyb / std, regret / std))

    # ---- did the route ever regret? ----
    say("\n== route quality ==")
    bad = [r for r in rows if r["regret_rel"] > 1e-6]
    say("   cases: %d" % len(rows))
    say("   cases where the route was NOT the per-case best: %d" % len(bad))
    for r in bad:
        say("      d=%d %s: chose %s, closed %.4f vs mlp %.4f"
            % (r["d"], r["rule"], r["route"], r["closed_rel"], r["mlp_rel"]))

    # ---- hybrid vs always-single ----
    sum_cf = sum(r["closed_rel"] for r in rows) / len(rows)
    sum_mlp = sum(r["mlp_rel"] for r in rows) / len(rows)
    sum_hyb = sum(r["hybrid_rel"] for r in rows) / len(rows)
    say("\n   mean relative error:")
    say("      always closed %.4f" % sum_cf)
    say("      always mlp    %.4f" % sum_mlp)
    say("      hybrid        %.4f" % sum_hyb)
    say("   hybrid is best: %s" % (sum_hyb <= min(sum_cf, sum_mlp) + 1e-9))

    # ---- the property that makes the route legal ----
    say("\n   the route uses ONLY the input dimension, which is known before the answer.")
    say("   a route that needed the answer to pick a method would be circular and unusable.")

    json.dump({"rows": rows, "regret_cases": len(bad),
               "mean_rel": {"closed": round(sum_cf, 4), "mlp": round(sum_mlp, 4),
                            "hybrid": round(sum_hyb, 4)},
               "route": "d==1 -> closed form; d>=2 -> MLP"},
              io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
