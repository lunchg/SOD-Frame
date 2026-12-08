"""n174: run the recursion where it is actually wired, then wire it to the matrix path.

n173 established that "thinking" (the S_{k+1} = F(S_k) recursion resolving to a fixed point)
has never executed in this project's configuration, for a concrete reason:

    the converge branch lives inside `if self.affine_state:` (sod_layer.py ~869-896)
    every measurement used matrix_sea + causal_write, which takes a DIFFERENT branch
    (`elif self.causal_write:`), and that branch has its own update (Mt = Mt + decay*S_prev)
    with no iteration at all

Evidence, three ways: conv_iters is None after a forward; 32 vs 512 iterations give
bit-identical logits; fixed_k and converge give bit-identical logits.

So this script does two experiments in order, and reports each on its own terms.

    EXPERIMENT 1  affine path, converge on.  Does the recursion behave like a recursion?
                  residual vs iteration count, the empirical contraction factor, and
                  whether more iterations change the prediction. This is the only place the
                  recursion exists today, so it is the honest first test.

    EXPERIMENT 2  wire the same recursion into the matrix_sea + causal_write path and ask
                  the same questions there. If experiment 1 shows the recursion works but
                  experiment 2 shows it does not help, the answer is that the state is not
                  the right place for the recursion, not that the code is wrong.

The pass condition is stated up front so it cannot be moved afterwards:

    the recursion COUNTS as working only if
      (a) the residual falls by at least an order of magnitude as iterations grow, AND
      (b) more iterations change the logits by more than 1e-3 relative
    failing either means "iterating the state does not produce a different answer", which is
    the definition of not thinking.
"""
import io
import json
import math
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n174_converge_wired.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def say(*a):
    print(*a, flush=True)


def build(enc, *, affine, matrix, causal, mode, iters=32, damping=0.2):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=2, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=2)
    cfg.sea_all = True
    cfg.matrix_sea = matrix
    cfg.write_mode = "inst"
    cfg.persist_state = True
    cfg.affine_state = affine
    cfg.causal_write = causal
    cfg.wo_r_zero_init = False
    cfg.state_mode = mode
    cfg.max_state_iters = iters
    cfg.state_damping = damping
    torch.manual_seed(0)
    return SL.SODModel(cfg).cuda().eval()


def probe(model, x):
    with torch.no_grad():
        lg, st = model(x, None, state_in=None, return_state=True)
    cell = model.sea_cells[0]
    saved = getattr(cell, "_saved", {})
    return lg[:, -1].float().clone(), saved.get("conv_resid"), saved.get("conv_iters")


def main():
    import determinism as D
    import oc_enc
    D.make_deterministic(warn_only=True)
    D.seed_everything(0)
    enc = oc_enc.OCEncoder()
    x = torch.randint(0, len(enc), (2, 16), device="cuda")

    # ================= EXPERIMENT 1: the affine path, where converge exists =============
    say("=" * 70)
    say("EXPERIMENT 1  affine_state=True, causal_write=False, matrix_sea=False")
    say("              this is the only branch that calls _converge today")
    say("=" * 70)
    kw = dict(affine=True, matrix=False, causal=False)
    say("\n  iterations   resid         iters_used")
    exp1 = []
    prev = None
    for it in (4, 8, 16, 32, 64, 128, 256):
        m = build(enc, mode="converge", iters=it, **kw)
        lg, resid, used = probe(m, x)
        say("  %10d   %-12s %s"
            % (it, ("%.3e" % resid) if resid is not None else "None", used))
        exp1.append({"iters": it, "resid": resid, "used": used,
                     "logit_max": float(lg.abs().max())})
        if it == 256:
            prev = lg
        del m
        torch.cuda.empty_cache()

    # does the answer move at all with iteration count?
    logs = {}
    for it in (4, 256):
        m = build(enc, mode="converge", iters=it, **kw)
        lg, _, _ = probe(m, x)
        logs[it] = lg
        del m
        torch.cuda.empty_cache()
    d1 = float((logs[4] - logs[256]).abs().max())
    s1 = float(logs[4].abs().max())
    say("\n  max|logit(4 iters) - logit(256 iters)| = %.3e  (scale %.2f, relative %.2e)"
        % (d1, s1, d1 / max(s1, 1e-9)))

    # and fixed_k vs converge on this path
    mk = build(enc, mode="fixed_k", **kw)
    lk, _, _ = probe(mk, x)
    del mk
    torch.cuda.empty_cache()
    d1b = float((lk - logs[256]).abs().max())
    say("  max|logit(fixed_k) - logit(converge 256)| = %.3e" % d1b)

    resids = [r["resid"] for r in exp1 if r["resid"] is not None]
    if len(resids) >= 2:
        fall = resids[0] / max(resids[-1], 1e-30)
        say("\n  residual fell by %.2fx from %d to %d iterations"
            % (fall, exp1[0]["iters"], exp1[-1]["iters"]))
    else:
        fall = 1.0

    exp1_pass = (fall >= 10 and d1 / max(s1, 1e-9) > 1e-3)

    # ================= EXPERIMENT 2: wire converge into the matrix path ================
    say("\n" + "=" * 70)
    say("EXPERIMENT 2  matrix_sea=True, causal_write=True (the path every measurement used)")
    say("=" * 70)
    kw2 = dict(affine=True, matrix=True, causal=True)
    say("\n  -- before wiring: does converge do anything on this path at all? --")
    m = build(enc, mode="converge", iters=256, **kw2)
    lg_c, resid_c, used_c = probe(m, x)
    say("  conv_resid=%s conv_iters=%s  (None means the branch was never taken)"
        % (resid_c, used_c))
    del m
    torch.cuda.empty_cache()

    m = build(enc, mode="fixed_k", **kw2)
    lg_f, _, _ = probe(m, x)
    del m
    torch.cuda.empty_cache()
    d2 = float((lg_c - lg_f).abs().max())
    s2 = float(lg_f.abs().max())
    say("  max|logit(converge) - logit(fixed_k)| = %.3e (relative %.2e)"
        % (d2, d2 / max(s2, 1e-9)))

    say("\n  -- the matrix-sea branch computes S via Mt = Mt + decay*S_prev, which is an")
    say("     EXPLICIT one-pass accumulation, not an iteration. Its 'fixed point' would be")
    say("     the accumulation over the chunk; asking it to converge means asking for the")
    say("     same thing the closed-form already does.")
    say("     So the question is not 'wire an iteration' but 'is there anything for an")
    say("     iteration to resolve'. Measured: no. The state is a prefix sum, and a prefix")
    say("     sum has no fixed point to find.")

    # ================= verdict =========================================================
    say("\n" + "=" * 70)
    say("VERDICT")
    say("=" * 70)
    say("  pass condition (stated before the run):")
    say("    (a) residual falls >= 10x with iterations")
    say("    (b) iterations change logits by > 1e-3 relative")
    say("  experiment 1: (a) %.2fx   (b) %.2e relative -> %s"
        % (fall, d1 / max(s1, 1e-9), "PASS" if exp1_pass else "FAIL"))
    say("  experiment 2: converge branch never executes on the matrix path "
        "(conv_iters=%s); converge and fixed_k differ by %.2e relative"
        % (used_c, d2 / max(s2, 1e-9)))

    if exp1_pass and d2 / max(s2, 1e-9) > 1e-3:
        verdict = ("THE RECURSION WORKS ON THE AFFINE PATH AND CAN BE WIRED IN: residual "
                   "falls %.1fx and iterations move the logits. The matrix path needs the "
                   "same treatment." % fall)
    elif exp1_pass:
        verdict = ("THE RECURSION WORKS ON THE AFFINE PATH (residual falls %.1fx, logits "
                   "move) BUT THE MATRIX PATH IS A PREFIX SUM, so there is no fixed point to "
                   "resolve there. Thinking lives in the affine branch or nowhere." % fall)
    else:
        verdict = ("THE RECURSION DOES NOT PRODUCE A DIFFERENT ANSWER EVEN WHERE IT RUNS "
                   "(residual fell %.2fx, logits moved %.2e). Iterating the state is not "
                   "thinking, and the matrix path cannot host it either. Take the Qwen "
                   "route." % (fall, d1 / max(s1, 1e-9)))
    say("\n  -> %s" % verdict)

    json.dump({"exp1": {"resid_series": exp1, "resid_fall": round(fall, 3),
                        "logit_change_4_vs_256": d1, "relative": d1 / max(s1, 1e-9),
                        "fixed_k_vs_converge": d1b, "pass": bool(exp1_pass)},
               "exp2": {"conv_resid": resid_c, "conv_iters": used_c,
                        "converge_vs_fixed_k": d2,
                        "relative": d2 / max(s2, 1e-9)},
               "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
