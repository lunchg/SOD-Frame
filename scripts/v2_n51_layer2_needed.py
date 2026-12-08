"""n51: does layer 2 (gradients) actually buy anything for RULES?

Section 15 of the findings says: "when the rule ITSELF has to be learned from data, that
is layer 2". That was an inference, not a measurement, and the project's own rule (E3)
forbids shipping an inference as a finding. So this probe measures it.

The distinction that matters:

    KNOWN-FORM RULE   we know the rule is affine, so a closed-form fit determines it from
                      d+1 points. n50 measured this: 8/8 on unseen inputs.
    UNKNOWN-FORM RULE we are NOT told the form. Only examples are given. A closed-form
                      linear fit assumes linearity and will fail if the rule is not.

So the question is precisely: can anything derive an UNKNOWN-form rule from examples
without gradients?

Three learners, same data, same held-out test:

    L1 closed-form linear     one pass, zero gradients. Assumes linearity.
    L2 closed-form + basis    one pass per basis function. Assumes we guessed the basis.
    L3 gradient (MLP)         trained. Assumes nothing about the form.

The rules tested, in increasing "unknown-ness":

    R1 linear       y = 2x + 1                linear fit should work
    R2 quadratic    y = x^2                   linear fit should fail; basis fit works if
                                              x^2 is in the basis; MLP should work
    R3 piecewise    y = x if x<8 else 2x-8    neither linear nor a guessed basis
    R4 non-smooth   y = sin(3x)*5             smooth but trigonometric

If L3 (gradients) succeeds where L1/L2 fail on R3/R4, then layer 2 is genuinely needed
for unknown-form rules, and the claim is measured rather than asserted. If a closed-form
method with a rich basis also succeeds, then layer 2 is NOT needed for this class, and
the boundary moves.
"""
import io
import json
import math
import os
import random
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n51_layer2_needed.json")


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    random.seed(0)
    say("== n51: is layer 2 (gradients) actually needed for unknown-form rules? ==")

    X = torch.linspace(-10, 10, 200).unsqueeze(1)
    Xtr, Xte = X[:150], X[150:]

    RULES = {
        "R1_linear": lambda x: 2 * x + 1,
        "R2_quadratic": lambda x: x ** 2,
        "R3_piecewise": lambda x: torch.where(x < 8, x, 2 * x - 8),
        "R4_sine": lambda x: torch.sin(3 * x) * 5,
    }

    def err(pred, target):
        return float((pred - target).abs().mean())

    results = {}
    for name, f in RULES.items():
        ytr, yte = f(Xtr), f(Xte)
        row = {}

        # ---- L1 closed-form linear ----
        A = torch.cat([Xtr, torch.ones_like(Xtr)], dim=1)
        w = torch.linalg.lstsq(A, ytr).solution
        Ate = torch.cat([Xte, torch.ones_like(Xte)], dim=1)
        row["L1_linear"] = round(err(Ate @ w, yte), 3)

        # ---- L2 closed-form with a guessed basis ----
        # the basis a person would try for "some smooth curve": polynomial up to x^3
        def basis(x):
            return torch.cat([x, x ** 2, x ** 3, torch.ones_like(x)], dim=1)
        B, Bte = basis(Xtr), basis(Xte)
        wb = torch.linalg.lstsq(B, ytr).solution
        row["L2_basis_poly3"] = round(err(Bte @ wb, yte), 3)

        # ---- L3 gradients (MLP) ----
        mlp = nn.Sequential(nn.Linear(1, 64), nn.Tanh(),
                            nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        opt = torch.optim.Adam(mlp.parameters(), lr=1e-2)
        for step in range(3000):
            loss = ((mlp(Xtr) - ytr) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            row["L3_gradient_mlp"] = round(err(mlp(Xte), yte), 3)
        row["y_scale"] = round(float(yte.abs().mean()), 2)
        results[name] = row

        say("\n   %-14s (test-set |y| mean = %.2f)" % (name, row["y_scale"]))
        for k in ("L1_linear", "L2_basis_poly3", "L3_gradient_mlp"):
            say("      %-18s mean abs error %.3f" % (k, row[k]))

    # ---- the decision, per rule ----
    say("\n== where does layer 2 win? ==")
    verdict = {}
    for name, row in results.items():
        best_closed = min(row["L1_linear"], row["L2_basis_poly3"])
        grad = row["L3_gradient_mlp"]
        scale = row["y_scale"]
        # a method "solves" the rule when its error is under 10% of the output scale
        closed_ok = best_closed < 0.10 * scale
        grad_ok = grad < 0.10 * scale
        tag = ("BOTH_OK" if closed_ok and grad_ok else
               "ONLY_GRADIENT" if grad_ok else
               "NEITHER" if not closed_ok else "ONLY_CLOSED")
        verdict[name] = {"best_closed": round(best_closed, 3), "gradient": grad,
                         "closed_ok": closed_ok, "gradient_ok": grad_ok, "tag": tag}
        say("   %-14s closed %.3f (%s)  gradient %.3f (%s)  -> %s"
            % (name, best_closed, "ok" if closed_ok else "fail",
               grad, "ok" if grad_ok else "fail", tag))

    # ---- the answer ----
    only_grad = [k for k, v in verdict.items() if v["tag"] == "ONLY_GRADIENT"]
    both = [k for k, v in verdict.items() if v["tag"] == "BOTH_OK"]
    say("\n== what this establishes ==")
    say("   rules a closed form solves (given a guessed basis): %s" % (both or "none"))
    say("   rules ONLY gradients solve                        : %s" % (only_grad or "none"))
    if only_grad:
        say("   -> layer 2 IS needed for unknown-form rules, measured, not asserted")
    else:
        say("   -> layer 2 was NOT needed for any of these; the §15 boundary was too strict")

    out = {"results": results, "verdict": verdict,
           "only_gradient": only_grad, "both_ok": both,
           "criterion": "solved = mean abs error < 10% of test |y| mean"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
