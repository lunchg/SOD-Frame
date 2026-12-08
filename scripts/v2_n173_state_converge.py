"""n173: can the sea state actually "think" -- iterate to a fixed point?

The design promise of the matrix sea was that the state RECURSES: S_{k+1} = F(S_k) with F
built from the write/route/readout operators, and the "thought" of the layer is the fixed
point S* the recursion settles on. That is a different claim from "the state stores content",
which is what every earlier measurement actually tested.

Checking the code before measuring turned up the reason this was never tested:

    state_mode defaults to "fixed_k", which is the legacy P0.17 path -- a FIXED number of
    steps, not an iteration to convergence. Every measurement in this project
    (n120/n121/n131/n135/n153/n158/n165) ran with state_mode="fixed_k".
    "converge" exists and is the mode that means "think until stable"; it has never run.

So this measures the recursion on its own terms, with nothing else changed:

    1  does the residual DECREASE with iteration count? (if not, F is not a contraction
       and the "fixed point" is not a fixed point)
    2  what is the empirical Lipschitz constant of F? (this predicts how many iterations
       would be needed, and whether 32 is anywhere near enough)
    3  does the OUTPUT change between 32 iterations and 700? (if not, "thinking" has no
       effect even when it converges)
    4  how far apart are the fixed_k state and the converged state? (if they are the same,
       the two modes are aliases and the distinction is cosmetic)

Residual is reported relative to the state norm, which is the only scale that matters: an
absolute residual of 1e-2 sounds small and means nothing without the state's own magnitude.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n173_state_converge.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def say(*a):
    print(*a, flush=True)


def build(enc, state_mode, max_iters=32, damping=0.2):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=2, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=2)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    cfg.state_mode = state_mode
    cfg.max_state_iters = max_iters
    cfg.state_damping = damping
    torch.manual_seed(0)
    return SL.SODModel(cfg).cuda().eval()


def main():
    import determinism as D
    import oc_enc
    D.make_deterministic(warn_only=True)
    D.seed_everything(0)

    enc = oc_enc.OCEncoder()
    x = torch.randint(0, len(enc), (2, 32), device="cuda")
    say("prompt: %d tokens per sample, batch 2" % x.shape[1])

    # ---- 1. residual vs iteration count ------------------------------------------------
    say("\n== 1. does the residual decrease with iterations? ==")
    say("  %6s %14s %14s" % ("iters", "conv_resid", "state rel-change"))
    rows = []
    for iters in (4, 8, 32, 128, 512):
        m = build(enc, "converge", max_iters=iters, damping=0.2)
        with torch.no_grad():
            lg, st = m(x, None, state_in=None, return_state=True)
        resid = None
        for c in m.sea_cells:
            r = c._saved.get("conv_resid") if hasattr(c, "_saved") else None
            if r is not None:
                resid = float(r) if not torch.is_tensor(r) else float(r)
                break
        say("  %6d %14s" % (iters, ("%.3e" % resid) if resid is not None else "n/a"))
        rows.append({"iters": iters, "resid": resid})
        del m
        torch.cuda.empty_cache()

    # ---- 2. empirical Lipschitz and the implied iteration requirement -------------------
    say("\n== 2. how contractive is the update? ==")
    m = build(enc, "converge", max_iters=8, damping=0.2)
    cell = m.sea_cells[0]
    with torch.no_grad():
        h = torch.randn(1, 32, 384, device="cuda") * 0.5
        S = torch.randn(1, 4, 64, 64, device="cuda") * 0.1
        try:
            S1 = cell._update_once(S)
            diffs = []
            for _ in range(5):
                S2 = cell._update_once(S1)
                d_in = float((S1 - S).norm()) + 1e-12
                d_out = float((S2 - S1).norm())
                diffs.append(d_out / d_in)
                S, S1 = S1, S2
            lip = sum(diffs) / len(diffs)
        except Exception as e:
            lip = None
            say("  could not probe _update_once: %s: %s" % (type(e).__name__, str(e)[:60]))
    if lip is not None:
        say("  empirical Lipschitz ~ %.4f" % lip)
        damp = 0.2
        shrink = 1 - damp * (1 - lip)
        say("  damped contraction factor = 1 - %.1f*(1-%.3f) = %.4f" % (damp, lip, shrink))
        if 0 < shrink < 1:
            import math
            need = int(math.log(1e-4) / math.log(shrink)) if shrink > 0 else 10 ** 6
            say("  iterations to reach tol 1e-4: about %d  (max_state_iters is 32)" % need)
    del m
    torch.cuda.empty_cache()

    # ---- 3. does more thinking change the answer? --------------------------------------
    say("\n== 3. does the output change between 32 and 512 iterations? ==")
    outs = {}
    for iters in (32, 512):
        m = build(enc, "converge", max_iters=iters, damping=0.2)
        with torch.no_grad():
            lg, _ = m(x, None, state_in=None, return_state=True)
        outs[iters] = lg[:, -1].float().clone()
        del m
        torch.cuda.empty_cache()
    d = float((outs[32] - outs[512]).abs().max())
    scale = float(outs[32].abs().max())
    say("  max|logit(32 iters) - logit(512 iters)| = %.3e   (logit scale %.2f)" % (d, scale))
    say("  relative: %.2e" % (d / max(scale, 1e-9)))

    # ---- 4. fixed_k vs converge --------------------------------------------------------
    say("\n== 4. is 'fixed_k' different from 'converge'? ==")
    mk = build(enc, "fixed_k")
    mc = build(enc, "converge", max_iters=32, damping=0.2)
    with torch.no_grad():
        lk, _ = mk(x, None, state_in=None, return_state=True)
        lc, _ = mc(x, None, state_in=None, return_state=True)
    d2 = float((lk[:, -1].float() - lc[:, -1].float()).abs().max())
    say("  max|logit(fixed_k) - logit(converge)| = %.3e" % d2)
    say("  -> %s" % ("the two modes give the SAME output; the distinction is cosmetic"
                     if d2 < 1e-4 else "the modes genuinely differ"))
    del mk, mc
    torch.cuda.empty_cache()

    # ---------------- verdict ----------------
    say("\n== reading ==")
    list_rows = [r for r in rows if r["resid"] is not None]
    decreasing = (len(list_rows) >= 2 and
                  list_rows[-1]["resid"] < list_rows[0]["resid"])
    mod_changes = d / max(scale, 1e-9) > 1e-3
    say("  residual decreases with iterations: %s" % decreasing)
    if list_rows:
        say("    %s -> %s" % ("%.3e" % list_rows[0]["resid"],
                              "%.3e" % list_rows[-1]["resid"]))
    say("  more iterations change the answer: %s" % mod_changes)
    verdict = []
    if not decreasing:
        verdict.append("the recursion does not converge -- F is not a contraction at these "
                       "settings, so 'thinking to a fixed point' does not happen")
    if not mod_changes:
        verdict.append("even with 512 iterations the output is unchanged, so the extra "
                       "recursion has no effect on the prediction")
    if d2 < 1e-4:
        verdict.append("fixed_k and converge produce identical logits, which means every "
                       "measurement made under fixed_k also describes converge")
    verdict = " | ".join(verdict) if verdict else ("the recursion converges and matters: "
                                                   "iterations change the output")
    say("  -> %s" % verdict)

    json.dump({"resid_by_iters": rows, "lipschitz": lip if lip is not None else None,
               "output_change_32_vs_512": d, "logit_scale": scale,
               "fixed_k_vs_converge": d2, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
