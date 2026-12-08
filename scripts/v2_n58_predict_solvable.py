"""n58: predict whether EITHER method can do the job, using only pre-answer quantities.

n56 and n57 both tried to choose BETWEEN the closed form and the MLP and both failed,
because the deciding factor is the RULE's form, and knowing that means having solved the
problem. n57 exposed something usable instead: in 16 of 54 cases BOTH methods were bad
(best relative error > 0.3). Refusing those is a gain regardless of which method would
have been picked.

So the question changes from "which method" to "is this solvable at all". That is
predictable from quantities known before the answer:

    N     training samples          known
    P     parameters to fit         known
    d     input dimension           known

The obvious candidate is rho = N/P, but n57 showed rho alone does not order the outcomes.
The reason is that the effective difficulty also grows with d, so a density-like quantity
should include it. Two forms are tested, and the one with real predictive power wins:

    rho1 = N / P
    rho2 = N / (P * d)

Both are computed without looking at any target values, so a predictor using them is legal.

The measurement: for every case, is best_error > 0.3? Then how well does the predictor
separate the two classes? Reported as accuracy, precision and recall on the "unsolvable"
class, because wrongly REFUSING a solvable case is the error that costs capability.
"""
import io
import json
import os
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n58_predict_solvable.json")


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
    say("== n58: can we predict 'unsolvable' from N, P, d alone? ==")

    RULES = {
        "norm_sin": lambda X: torch.sin(3 * X.sum(-1, keepdim=True)),
        "mixed":    lambda X: (torch.sin(2 * X[:, :1]) * X[:, -1:].clamp(-2, 2)
                               + 0.5 * X.sum(-1, keepdim=True)),
        "quad":     lambda X: (X ** 2).sum(-1, keepdim=True) * 0.5,
    }
    DIMS = (1, 2, 4, 8, 16, 32)
    NS = (200, 800, 3200)
    P = 64

    rows = []
    for N in NS:
        for d in DIMS:
            torch.manual_seed(1000 + d)
            Xtr = torch.randn(N, d) * 0.5
            Xte = torch.randn(500, d) * 0.5
            for name, f in RULES.items():
                ytr, yte = f(Xtr), f(Xte)
                std = float(yte.std())

                Wf = torch.randn(P, d) / max(1.0, d ** 0.5)
                Pf = torch.rand(P) * 6.283

                def B(X):
                    return torch.sin(X @ Wf.T + Pf)

                w = torch.linalg.lstsq(B(Xtr), ytr).solution
                e_cf = float((B(Xte) @ w - yte).abs().mean()) / std

                net, mp = mlp_budget(d, P)
                opt = torch.optim.Adam(net.parameters(), lr=3e-3)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2500)
                for _ in range(2500):
                    loss = ((net(Xtr) - ytr) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
                with torch.no_grad():
                    e_mlp = float((net(Xte) - yte).abs().mean()) / std

                best = min(e_cf, e_mlp)
                rows.append({"N": N, "d": d, "rule": name, "P": P,
                             "closed": round(e_cf, 4), "mlp": round(e_mlp, 4),
                             "best": round(best, 4),
                             "unsolvable": best > 0.3,
                             "rho1": round(N / P, 2),
                             "rho2": round(N / (P * d), 3)})

    n_bad = sum(1 for r in rows if r["unsolvable"])
    say("\n   cases %d, unsolvable %d (%.0f%%)"
        % (len(rows), n_bad, 100 * n_bad / len(rows)))

    # ---- do the candidate predictors separate the classes? ----
    say("\n== predictor quality ==")
    results = {}
    for key in ("rho1", "rho2"):
        vals_solv = [r[key] for r in rows if not r["unsolvable"]]
        vals_bad = [r[key] for r in rows if r["unsolvable"]]
        lo_s = min(vals_solv) if vals_solv else 0
        hi_b = max(vals_bad) if vals_bad else 0
        say("\n   %s:  solvable range [%.3f, %.3f]   unsolvable range [%.3f, %.3f]"
            % (key, lo_s, max(vals_solv) if vals_solv else 0,
               min(vals_bad) if vals_bad else 0, hi_b))
        say("   overlap? %s" % ("YES" if min(vals_bad) < max(vals_solv) else "no"))

        # sweep the threshold, report the best accuracy and its confusion matrix
        best_acc, best_t = -1, None
        for t10 in range(0, 400):
            t = t10 / 100.0
            tp = fp = tn = fn = 0
            for r in rows:
                pred_bad = r[key] < t          # low density -> predicted unsolvable
                if pred_bad and r["unsolvable"]:
                    tp += 1
                elif pred_bad and not r["unsolvable"]:
                    fp += 1
                elif not pred_bad and r["unsolvable"]:
                    fn += 1
                else:
                    tn += 1
            acc = (tp + tn) / len(rows)
            if acc > best_acc:
                best_acc, best_t = acc, t
                best_cm = (tp, fp, tn, fn)
        tp, fp, tn, fn = best_cm
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        say("   best threshold %s < %.2f -> unsolvable" % (key, best_t))
        say("      accuracy %.3f   precision %.3f   recall %.3f" % (best_acc, prec, rec))
        say("      confusion: TP %d FP %d TN %d FN %d" % (tp, fp, tn, fn))
        say("      (FP = wrongly refusing a solvable case: %d)" % fp)
        results[key] = {"threshold": best_t, "accuracy": round(best_acc, 3),
                        "precision": round(prec, 3), "recall": round(rec, 3),
                        "fp": fp, "fn": fn}

    # ---- verdict ----
    say("\n== verdict ==")
    best_key = max(results, key=lambda k: results[k]["accuracy"])
    br = results[best_key]
    say("   best predictor: %s (acc %.3f)" % (best_key, br["accuracy"]))
    if br["accuracy"] >= 0.85 and br["fp"] <= 3:
        say("   -> usable abstain rule: refuse when %s < %.2f" % (best_key, br["threshold"]))
    else:
        say("   -> NOT usable: accuracy %.3f is too low, or it refuses %d solvable cases"
            % (br["accuracy"], br["fp"]))
        say("      an abstain rule that refuses solvable cases loses capability, so this")
        say("      one should not be wired in.")

    json.dump({"rows": rows, "n": len(rows), "n_unsolvable": n_bad,
               "predictors": results, "best": best_key},
              io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
