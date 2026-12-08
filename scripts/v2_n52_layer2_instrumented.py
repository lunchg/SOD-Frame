"""n52: fix the instrument first, then re-run n51's comparison.

n51 concluded "gradients lost everywhere", but its own numbers showed the MLP could not
even fit a LINE (R1: gradient error 1.727 on a target with |y| mean 16.08, i.e. 11%).
A ruler that cannot measure a straight line cannot be used to judge a curve. That is the
E2 failure and it invalidates n51's conclusion.

So this probe does the instrument check FIRST, as a gate:

    GATE  the MLP must reach < 1% error on a linear function.
          If it cannot, its score on every other function is meaningless and the
          comparison is not run.

Fixes applied after the gate passes:
    * normalise x to [-1,1] (the raw span -10..10 saturates tanh badly)
    * wider and deeper net, longer training, and a scheduler
    * report the TRAIN error and the TEST error separately, so "did not fit" and
      "did not generalise" are distinguishable
    * a stricter solve criterion: error < 2% of the target's own std, not 10% of mean|y|

Only then is the closed-form-vs-gradient comparison re-run.
"""
import io
import json
import os
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n52_layer2_instrumented.json")


def say(*a):
    print(*a, flush=True)


def make_mlp(depth=3, width=128):
    layers = [nn.Linear(1, width), nn.Tanh()]
    for _ in range(depth - 1):
        layers += [nn.Linear(width, width), nn.Tanh()]
    layers += [nn.Linear(width, 1)]
    return nn.Sequential(*layers)


def train_mlp(Xtr, ytr, steps=6000, lr=3e-3):
    mlp = make_mlp()
    opt = torch.optim.Adam(mlp.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        loss = ((mlp(Xtr) - ytr) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return mlp


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n52: gate the instrument, then re-run the comparison ==")

    # normalised input: this is the fix for the tanh saturation in n51.
    # The TRAIN/TEST split must INTERLEAVE, not take the tail of the span: a tail split
    # makes the test set a pure extrapolation region, and a neural net cannot extrapolate
    # beyond its training range by construction. The first attempt measured train 0.0003
    # vs test 0.095 and failed the gate for that reason alone -- the instrument was being
    # asked to extrapolate, not to interpolate.
    X_all = torch.linspace(-1, 1, 240).unsqueeze(1)
    perm = torch.arange(240)
    tr_idx = perm[perm % 4 != 3]        # interleaved 3:1
    te_idx = perm[perm % 4 == 3]
    Xtr, Xte = X_all[tr_idx], X_all[te_idx]
    # keep the same functional forms, expressed on the normalised axis
    RULES = {
        "R1_linear":    lambda x: 2 * x + 1,
        "R2_quadratic": lambda x: 3 * x ** 2,
        "R3_piecewise": lambda x: torch.where(x < 0.6, x, 2 * x - 0.6),
        "R4_sine":      lambda x: torch.sin(6 * x),
    }

    # ---------------- GATE ----------------
    say("\n-- GATE: can the MLP fit a line? (this must pass before anything else) --")
    ytr = RULES["R1_linear"](Xtr)
    yte = RULES["R1_linear"](Xte)
    mlp = train_mlp(Xtr, ytr)
    with torch.no_grad():
        tr_err = float((mlp(Xtr) - ytr).abs().mean())
        te_err = float((mlp(Xte) - yte).abs().mean())
    scale = float(yte.abs().mean())
    gate = te_err < 0.01 * scale
    say("   train |err| %.5f   test |err| %.5f   target |y| mean %.3f"
        % (tr_err, te_err, scale))
    say("   GATE (test err < 1%% of scale): %s" % ("PASS" if gate else "FAIL"))
    if not gate:
        say("   -> the MLP cannot even fit a line; every other score would be worthless.")
        say("   -> comparison NOT run.")
        json.dump({"gate": False, "train_err": tr_err, "test_err": te_err},
                  io.open(OUT, "w", encoding="utf-8"), indent=1)
        return

    # ---------------- comparison, with a stricter criterion ----------------
    say("\n-- comparison (criterion: test err < 2% of target std) --")
    results = {}
    for name, f in RULES.items():
        ytr, yte = f(Xtr), f(Xte)
        std = float(yte.std())
        A = torch.cat([Xtr, torch.ones_like(Xtr)], dim=1)
        w = torch.linalg.lstsq(A, ytr).solution
        Ate = torch.cat([Xte, torch.ones_like(Xte)], dim=1)
        e_lin = float((Ate @ w - yte).abs().mean())

        def basis(x):
            return torch.cat([x, x ** 2, x ** 3, torch.ones_like(x)], dim=1)
        B, Bte = basis(Xtr), basis(Xte)
        wb = torch.linalg.lstsq(B, ytr).solution
        e_bas = float((Bte @ wb - yte).abs().mean())

        m = train_mlp(Xtr, ytr, steps=6000)
        with torch.no_grad():
            e_mlp_tr = float((m(Xtr) - ytr).abs().mean())
            e_mlp = float((m(Xte) - yte).abs().mean())

        thr = 0.02 * std
        row = {"scale_std": round(std, 3),
               "linear": round(e_lin, 4), "basis3": round(e_bas, 4),
               "mlp_train": round(e_mlp_tr, 4), "mlp_test": round(e_mlp, 4),
               "linear_ok": e_lin < thr, "basis_ok": e_bas < thr,
               "mlp_ok": e_mlp < thr}
        results[name] = row
        say("\n   %-14s std %.3f  threshold %.4f" % (name, std, thr))
        say("      linear   %.4f  %s" % (e_lin, "ok" if row["linear_ok"] else "fail"))
        say("      basis3   %.4f  %s" % (e_bas, "ok" if row["basis_ok"] else "fail"))
        say("      mlp      %.4f (train %.4f)  %s"
            % (e_mlp, e_mlp_tr, "ok" if row["mlp_ok"] else "fail"))

    say("\n== who solves what ==")
    only_grad, only_closed, both, neither = [], [], [], []
    for name, r in results.items():
        g = r["mlp_ok"]
        c = r["linear_ok"] or r["basis_ok"]
        tag = ("BOTH" if g and c else "ONLY_GRADIENT" if g else
               "ONLY_CLOSED" if c else "NEITHER")
        say("   %-14s %s" % (name, tag))
        {"ONLY_GRADIENT": only_grad, "ONLY_CLOSED": only_closed,
         "BOTH": both, "NEITHER": neither}[tag].append(name)

    say("\n   only gradient solves : %s" % (only_grad or "none"))
    say("   only closed solves   : %s" % (only_closed or "none"))
    say("   both solve           : %s" % (both or "none"))
    say("   neither              : %s" % (neither or "none"))

    if only_grad:
        verdict = "layer 2 IS needed (see %s)" % only_grad
    elif neither:
        verdict = "inconclusive: %s unsolved by both" % neither
    else:
        verdict = "layer 2 NOT needed for these forms"
    say("\n   VERDICT: %s" % verdict)

    json.dump({"gate": True, "results": results, "only_gradient": only_grad,
               "only_closed": only_closed, "both": both, "neither": neither,
               "verdict": verdict, "criterion": "test err < 2% of target std"},
              io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
