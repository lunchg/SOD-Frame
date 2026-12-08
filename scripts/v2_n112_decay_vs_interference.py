"""n112: separate DECAY from INTERFERENCE, then test the delta rule as the fix.

Why n111's part B was wrong (my instrument, not the model):

  oc_mem.read() ranks candidates by COSINE. The decay factor a^(D-1) is a POSITIVE
  SCALAR multiplying the needle's term, so it cancels in cosine similarity. Decay
  therefore cannot by itself break a cosine readout. What breaks it is the
  projection of OTHER stored items onto the query key:

      M k0 = a^(D-1) v0 + sum_i w_i (k_i . k0) v_i
               ^signal        ^interference

  n111 mixed both effects and reported them as "decay", and never separated them,
  so four different `a` values came out identical -- which is the tell that the
  manipulated variable had no effect on the measured quantity.

This run measures the two effects independently:

  TEST 1  DECAY ONLY   fillers are keys orthogonal to the query key, so the
                       interference term is exactly zero. If cosine still falls,
                       decay is the cause. If it stays 1.000, decay is irrelevant
                       to a cosine readout -- which is the expected answer and
                       changes what has to be fixed.

  TEST 2  INTERFERENCE  fillers use ordinary random keys, as real text does.
                       This isolates the sum_i (k_i . k0) v_i term.

  TEST 3  THE FIX      the delta rule writes the RESIDUAL instead of the value:

                           M <- M + (v - M k) k^T

                       which is online least squares: after all writes, M k_i = v_i
                       holds in the least-squares sense rather than M being a pile
                       of superposed outer products. If interference is the real
                       limit, this is what removes it -- and it is the mechanism
                       DeltaNet / MoRAM use.
"""
import io
import json
import math
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n112_decay_vs_interference.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DS = 64
DEV = "cuda"


def say(*a):
    print(*a, flush=True)


def orthonormal_fillers(n, ds, seed):
    """n unit keys orthogonal to e0 and to each other (as far as ds allows)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    A = torch.randn(ds, n, device=DEV, generator=g)
    # remove the e0 component, then QR
    A[0, :] = 0.0
    Q, _ = torch.linalg.qr(A)
    return Q.T                                            # [n, ds], rows orthonormal


def random_fillers(n, ds, seed, rho=0.0):
    """n random unit keys; rho>0 gives them a shared component (real text is correlated)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    K = torch.randn(n, ds, device=DEV, generator=g)
    if rho > 0:
        c = torch.randn(ds, device=DEV, generator=g)
        c = c / c.norm()
        K = (1 - rho) * K + rho * c[None] * K.norm(dim=-1, keepdim=True)
    return K / K.norm(dim=-1, keepdim=True)


def build_accumulate(keys, vals, a):
    """what the project does now: superposition of outer products with decay."""
    D = keys.shape[0]
    e = (D - 1 - torch.arange(D, device=DEV)).float()
    w = torch.pow(torch.tensor(a, device=DEV), e)
    return (vals * w[:, None]).T @ keys


def build_delta(keys, vals, a):
    """delta rule: write the residual (v - M k), one item at a time."""
    M = torch.zeros(DS, DS, device=DEV)
    at = torch.tensor(a, device=DEV)
    for t in range(keys.shape[0]):
        k = keys[t]
        M = at * M
        resid = vals[t] - M @ k
        M = M + torch.outer(resid, k)
    return M


def retrieval(M, q, v_true, n_neg=32, seed=999):
    """does v_true win under cosine against random distractors?"""
    g = torch.Generator(device=DEV).manual_seed(seed)
    neg = torch.randn(n_neg, DS, device=DEV, generator=g)
    neg = neg / neg.norm(dim=-1, keepdim=True)
    vhat = M @ q
    c_pos = torch.nn.functional.cosine_similarity(vhat[None], v_true[None]).item()
    c_neg = torch.nn.functional.cosine_similarity(vhat[None], neg).max().item()
    return c_pos, c_neg, c_pos > c_neg


def test1_decay_only():
    say("== TEST 1: DECAY in isolation (fillers orthogonal to the query key) ==")
    say("   interference term is exactly zero here, so anything that falls is decay")
    say("   %9s %9s %12s %12s" % ("a", "D", "cos(needle)", "retrieved"))
    out = {}
    for a in (0.5, 0.9, 0.99, 0.999, 0.9999, 1.0):
        line = []
        for D in (1000, 10000, 100000):
            n = D - 1
            F = orthonormal_fillers(min(n, DS - 1), DS, 1)
            reps = (n + F.shape[0] - 1) // F.shape[0]
            keys = torch.cat([torch.zeros(1, DS, device=DEV)] + [F] * reps, 0)[:D]
            keys[0, 0] = 1.0                      # needle key = e0, orthogonal to all fillers
            g = torch.Generator(device=DEV).manual_seed(2)
            vals = torch.randn(D, DS, device=DEV, generator=g)
            vals = vals / vals.norm(dim=-1, keepdim=True)
            M = build_accumulate(keys, vals, a)
            cp, cn, ok = retrieval(M, keys[0], vals[0])
            line.append("%.4f" % cp)
            out["a%g_D%d" % (a, D)] = {"cos": round(cp, 4), "retrieved": bool(ok)}
        say("   %9g %9s %12s %12s"
            % (a, "1000/10000/100000", " / ".join(line),
               "see json"))
    say("\n   -> if cos stays ~1.000 for every a and every D, then DECAY DOES NOT")
    say("      destroy a cosine readout: it is a positive scalar and cancels.")
    return out


def test2_interference():
    say("\n== TEST 2: INTERFERENCE (ordinary random filler keys) ==")
    say("   this is what real text keys look like: every new item projects a little")
    say("   onto every query key, and the projections add up\n")
    say("   %6s %6s %9s %12s %12s %10s"
        % ("rho", "D", "a=1.0", "cos@a=1.0", "cos@a=0.999", "retrieved"))
    out = {}
    for rho in (0.0, 0.5, 0.9):
        for D in (256, 1024, 4096, 16384, 65536):
            keys = torch.cat([torch.zeros(1, DS, device=DEV),
                              random_fillers(D - 1, DS, 3, rho)], 0)
            keys[0] = 0.0
            keys[0, 0] = 1.0
            g = torch.Generator(device=DEV).manual_seed(4)
            vals = torch.randn(D, DS, device=DEV, generator=g)
            vals = vals / vals.norm(dim=-1, keepdim=True)
            M1 = build_accumulate(keys, vals, 1.0)
            c1, n1, ok1 = retrieval(M1, keys[0], vals[0])
            M2 = build_accumulate(keys, vals, 0.999)
            c2, n2, ok2 = retrieval(M2, keys[0], vals[0])
            say("   %6.2f %6d %9.4f %12.4f %12.4f %10s"
                % (rho, D, 1.0, c1, c2, "yes" if ok2 else "no"))
            out["rho%g_D%d" % (rho, D)] = {"cos_a1": round(c1, 4),
                                           "cos_a0999": round(c2, 4),
                                           "retrieved": bool(ok2)}
        say("")
    say("   -> cos falls as D grows with rho>0: this is the real context limit,")
    say("      and it is set by rank(interference), not by the decay factor.")
    return out


def test3_delta_fix():
    say("== TEST 3: THE DELTA RULE writes the residual instead of the value ==")
    say("   M <- a*M + (v - a*M k) k^T    (online least squares)\n")
    say("   %6s %6s %12s %12s %12s" % ("rho", "D", "accumulate", "delta", "verdict"))
    out = {}
    for rho in (0.0, 0.5, 0.9):
        for D in (256, 1024, 4096):
            keys = torch.cat([torch.zeros(1, DS, device=DEV),
                              random_fillers(D - 1, DS, 3, rho)], 0)
            keys[0] = 0.0
            keys[0, 0] = 1.0
            g = torch.Generator(device=DEV).manual_seed(4)
            vals = torch.randn(D, DS, device=DEV, generator=g)
            vals = vals / vals.norm(dim=-1, keepdim=True)
            ca, _, oka = retrieval(build_accumulate(keys, vals, 1.0), keys[0], vals[0])
            cd, _, okd = retrieval(build_delta(keys, vals, 1.0), keys[0], vals[0])
            say("   %6.2f %6d %12.4f %12.4f %12s"
                % (rho, D, ca, cd, "delta wins" if okd and not oka
                   else ("both ok" if okd and oka else ("both fail" if not okd else "acc only"))))
            out["rho%g_D%d" % (rho, D)] = {"accumulate_cos": round(ca, 4),
                                           "delta_cos": round(cd, 4),
                                           "accumulate_ok": bool(oka),
                                           "delta_ok": bool(okd)}
        say("")
    say("   -> if delta >> accumulate, the fix is the WRITE rule, not ds and not a.")
    return out


def main():
    r = {"decay_only": test1_decay_only(),
         "interference": test2_interference(),
         "delta_fix": test3_delta_fix()}
    json.dump(r, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("DONE -> %s" % OUT)


if __name__ == "__main__":
    main()
