"""n59: route by cross-validation -- the only legal selector not yet tried.

n56 (route by d), n57 (route by rho) and n58 (predict solvability) all failed for the same
reason: what decides the winner is the rule's form, and no quantity computable from
N, P, d reveals it.

Cross-validation does not need to know the rule's form. It measures the two methods on data
held out from their OWN training, so it observes which one actually generalises better on
this particular problem. It is still legal -- it never touches the test answers.

The route:
    split the training data into fold A and fold B
    fit closed form on A, score on B
    fit MLP        on A, score on B
    pick the lower score, refit that method on ALL training data
    evaluate on the test split

Critical detail: the final model is refit on all of training data. Using the fold model
directly would throw away samples and make the comparison unfair to whichever method
suffers more from less data -- that would recreate n53's mistake in a different place.

Reported: per case, the CV scores, the pick, the test error, and the regret against the
per-case best. The route is accepted only if worst-case regret is small; anything else
stays unused.
"""
import io
import json
import os
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n59_cv_route.json")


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


P = 64


def fit_closed(Xtr, ytr, d, seed):
    torch.manual_seed(seed)
    Wf = torch.randn(P, d) / max(1.0, d ** 0.5)
    Pf = torch.rand(P) * 6.283

    def B(X):
        return torch.sin(X @ Wf.T + Pf)

    w = torch.linalg.lstsq(B(Xtr), ytr).solution
    return lambda X: B(X) @ w


def fit_mlp(Xtr, ytr, d, steps=2500):
    net, mp = mlp_budget(d, P)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        loss = ((net(Xtr) - ytr) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n59: route by cross-validation ==")

    RULES = {
        "norm_sin": lambda X: torch.sin(3 * X.sum(-1, keepdim=True)),
        "mixed":    lambda X: (torch.sin(2 * X[:, :1]) * X[:, -1:].clamp(-2, 2)
                               + 0.5 * X.sum(-1, keepdim=True)),
        "quad":     lambda X: (X ** 2).sum(-1, keepdim=True) * 0.5,
    }
    DIMS = (1, 2, 4, 8, 16)
    NS = (400, 1600)

    rows = []
    for N in NS:
        for d in DIMS:
            torch.manual_seed(2000 + d)
            Xtr = torch.randn(N, d) * 0.5
            Xte = torch.randn(500, d) * 0.5
            for name, f in RULES.items():
                ytr, yte = f(Xtr), f(Xte)
                std = float(yte.std())

                # ---- CV on the training data only ----
                n_a = int(N * 0.75)
                Xa, ya = Xtr[:n_a], ytr[:n_a]
                Xb, yb = Xtr[n_a:], ytr[n_a:]

                cfA = fit_closed(Xa, ya, d, seed=1000 + d)
                with torch.no_grad():
                    cv_cf = float((cfA(Xb) - yb).abs().mean()) / float(yb.std())

                mlpA = fit_mlp(Xa, ya, d)
                with torch.no_grad():
                    cv_mlp = float((mlpA(Xb) - yb).abs().mean()) / float(yb.std())

                pick = "closed" if cv_cf <= cv_mlp else "mlp"

                # ---- refit the picked method on ALL training data ----
                if pick == "closed":
                    m = fit_closed(Xtr, ytr, d, seed=1000 + d)
                    with torch.no_grad():
                        e_pick = float((m(Xte) - yte).abs().mean())
                else:
                    m = fit_mlp(Xtr, ytr, d)
                    with torch.no_grad():
                        e_pick = float((m(Xte) - yte).abs().mean())

                # ---- both methods on the test split, for the regret ----
                cf_full = fit_closed(Xtr, ytr, d, seed=1000 + d)
                with torch.no_grad():
                    e_cf = float((cf_full(Xte) - yte).abs().mean())
                mlp_full = fit_mlp(Xtr, ytr, d)
                with torch.no_grad():
                    e_mlp = float((mlp_full(Xte) - yte).abs().mean())

                best = min(e_cf, e_mlp)
                regret = e_pick - best
                rows.append({"N": N, "d": d, "rule": name,
                             "cv_closed": round(cv_cf, 4), "cv_mlp": round(cv_mlp, 4),
                             "pick": pick,
                             "test_closed": round(e_cf, 4), "test_mlp": round(e_mlp, 4),
                             "test_pick": round(e_pick, 4),
                             "closed_rel": round(e_cf / std, 4),
                             "mlp_rel": round(e_mlp / std, 4),
                             "regret_rel": round(regret / std, 4)})
                say("   N=%-5d d=%-3d %-9s cv %.4f vs %.4f -> %-6s | test %.4f (best %.4f)"
                    " regret %+.4f"
                    % (N, d, name, cv_cf, cv_mlp, pick, e_pick / std, best / std,
                       regret / std))

    # ---- route quality ----
    say("\n== route quality ==")
    regrets = [r["regret_rel"] for r in rows]
    picks = [r["pick"] for r in rows]
    say("   cases %d   picked closed %d / mlp %d"
        % (len(rows), picks.count("closed"), picks.count("mlp")))
    say("   mean regret   %+.4f" % (sum(regrets) / len(regrets)))
    say("   worst regret  %+.4f" % max(regrets))
    over = [r for r in rows if r["regret_rel"] > 0.05]
    say("   cases with regret > 0.05 : %d/%d" % (len(over), len(rows)))
    for r in over:
        say("      N=%d d=%d %s: picked %s, closed %.4f vs mlp %.4f"
            % (r["N"], r["d"], r["rule"], r["pick"],
               r["closed_rel"], r["mlp_rel"]))

    # ---- did CV predict the test winner? ----
    correct_pick = 0
    for r in rows:
        test_better = "closed" if r["closed_rel"] < r["mlp_rel"] else "mlp"
        correct_pick += (r["pick"] == test_better)
    say("\n   CV predicted the test winner in %d/%d cases (%.0f%%)"
        % (correct_pick, len(rows), 100 * correct_pick / len(rows)))

    verdict = ("USABLE" if max(regrets) <= 0.10 else "NOT usable")
    say("\n   VERDICT: %s (worst regret %+.4f, threshold 0.10)"
        % (verdict, max(regrets)))
    say("   compare: n56 d-route +0.4691, n57 rho-route +0.7890")

    json.dump({"rows": rows, "mean_regret": round(sum(regrets) / len(regrets), 4),
               "worst_regret": round(max(regrets), 4),
               "cv_accuracy": round(correct_pick / len(rows), 3),
               "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
