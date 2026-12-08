"""n7: can a better ADDRESSING scheme recover K > ds, given rank(M) <= ds?

This answers "改寻址" before writing any code, because the answer decides whether it is
possible at all.

Measured facts this starts from (n5, n6):
    K <= ds : exact 1.000, rank(M)=K, keys orthonormal
    K >  ds : exact falls to 0.35-0.70, but cos(value) stays 0.93-0.97 and the value
              span keeps 100% energy, while rank(M) saturates at ds=64.
    oracle (best LINEAR readout, allowed to see answers) = 0.698 @ K=96, 0.539 @ K=128.

So: content is present, addressing is what fails. The question is whether a non-linear
addressing rule can do better than the linear oracle under rank <= ds.

Framing that makes it decidable
-------------------------------
M = sum_i v_i k_i^T, rank(M) <= ds. Reading item j means producing v_j from M and k_j.
Stack the K reads:
    A = M K^T          [ds, K]   each column = sum_i v_i (k_i . k_j)
    A = (V^T) G        with G = K K^T  [K, K]
So   V^T = A G^{-1},  which exists iff G is invertible.
    rank(G) <= min(K, ds).
For K > ds, rank(G) <= ds < K, so G is singular and G^{-1} does not exist. That is the
whole failure, and it is a counting fact: K unknowns, at most ds independent equations.

Three addressing schemes are compared, from most to least clever:
  S1  plain Gram inverse          (current)
  S2  truncated SVD / pseudo-inv  (drops the null space instead of blowing it up)
  S3  sparse L1 recovery          (exploit that the true answer has exactly ONE nonzero)

S3 is the interesting one and it is the only candidate that can beat the linear bound:
the true coefficient vector for query j is a one-hot e_j, which is maximally sparse. If
the measurement matrix is incoherent enough, compressed sensing recovers a sparse vector
from fewer measurements than it has unknowns. Whether that applies here is measurable:
it needs G's off-diagonal mass to be small. n5 measured orth_err = 1.0 for K > ds, so
the keys are maximally correlated -- which is exactly the regime where L1 fails.

This probe measures instead of arguing: it runs all three and reports exact at K>ds.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n7_addressing.json")

DS = 64
KS = [64, 96, 128, 192]


def say(*a):
    print(*a, flush=True)


def code(i, ds, device="cuda"):
    v = torch.zeros(ds, device=device)
    if i < ds:
        v[i] = 1.0
    else:
        v[i % ds] = 1.0
        v[(i // ds) % ds] += 0.5 / (1 + i // (ds * ds))
        v = v / v.norm()
    return v


def build(K, ds=DS, device="cuda"):
    Kt = torch.stack([code(i, ds, device) for i in range(K)])
    Vt = torch.stack([code((i * 7919) % (ds * ds), ds, device) for i in range(K)])
    M = Vt.T @ Kt
    return Kt, Vt, M


def exact_from_pred(pred, Vt):
    """pred is [K, ds] -- one recovered value vector per stored item."""
    assert pred.shape[0] == Vt.shape[0], (pred.shape, Vt.shape)
    hit = 0
    for i in range(Vt.shape[0]):
        sims = torch.nn.functional.cosine_similarity(pred[i].unsqueeze(0), Vt, dim=1)
        hit += (int(sims.argmax()) == i)
    return hit / Vt.shape[0]


def s1_gram(M, Kt, Vt):
    """A = M K^T ([ds,K]) equals V^T G. So V^T = A G^{-1}, shape [ds,K].

    Row j of V^T is the recovered value for query j, so we return V^T transposed to
    [K, ds] so exact_from_pred can compare row i against Vt[i].
    """
    G = Kt @ Kt.T                      # [K,K]
    A = M @ Kt.T                       # [ds,K]
    try:
        VT = torch.linalg.solve(G.T, A.T).T   # solve G^T X = A^T -> X = A G^-1
    except Exception:
        VT = A                         # singular: nothing better than the raw product
    return VT.T                        # [K, ds]


def s2_pinv(M, Kt, Vt):
    """Same algebra, but G^-1 replaced by the truncated pseudo-inverse, so the null
    space is dropped cleanly instead of being amplified by a near-singular solve."""
    G = Kt @ Kt.T
    A = M @ Kt.T
    Gp = torch.linalg.pinv(G, rtol=1e-6, atol=1e-8)   # [K,K]
    VT = A @ Gp                        # [ds,K]
    return VT.T                        # [K, ds]


def s3_l1(M, Kt, Vt, iters=400, lr=0.05, lam=0.02):
    """Recover a SPARSE coefficient vector instead of a dense solve.

    The system to solve, per query j, is:   G c = A[:, j]
      G = K K^T        [K, K]
      A = M K^T        [ds, K], so A[:, j] is [ds]
    But G c lives in the row space of K, which is at most ds-dimensional, while c is
    K-dimensional. So the system is underdetermined in c and we must pick the sparsest
    solution -- which is the right prior, because the true c is a one-hot e_j.

    Written that way the residual is A[:, j] - (K K^T c) projected back through K:
        r = K @ (K.T @ c) - A[:, j]        both sides [ds]
    """
    G = Kt @ Kt.T                       # [K,K]
    A = (M @ Kt.T)                      # [ds,K]
    Kc = Kt.T                           # [ds,K]
    out = []
    for j in range(Kt.shape[0]):
        c = torch.zeros(Kt.shape[0], device=Kt.device)
        target = A[:, j]                # [ds]
        for _ in range(iters):
            resid = Kc @ c - target     # [ds]
            grad = Kt @ resid           # [K]
            c = c - lr * grad
            c = torch.sign(c) * torch.clamp(c.abs() - lr * lam, min=0.0)
        out.append(Kc @ c)              # recover the value image
    return torch.stack(out)


def main():
    torch.manual_seed(0)
    say("== n7: can addressing be improved under rank(M) <= ds? ==")
    say("ds=%d   (G = K K^T is [K,K]; rank(G) <= min(K,ds), so K>ds makes it singular)" % DS)

    rows = []
    for K in KS:
        Kt, Vt, M = build(K)
        G = Kt @ Kt.T
        rank_G = int(torch.linalg.matrix_rank(G))
        # coherence: the quantity compressed sensing needs to be small
        off = G - torch.eye(K, device=G.device)
        coh = float(off.abs().max())

        r1 = s1_gram(M, Kt, Vt)
        e1 = exact_from_pred(r1, Vt)

        r2 = s2_pinv(M, Kt, Vt)
        e2 = exact_from_pred(r2, Vt)

        e3 = None
        if K <= 128:
            r3 = s3_l1(M, Kt, Vt)
            e3 = exact_from_pred(r3, Vt)

        row = {"K": K, "K_over_ds": round(K / DS, 2), "rank_G": rank_G,
               "max_offdiag_G": round(coh, 4),
               "S1_gram_inverse": round(e1, 3),
               "S2_pseudoinverse": round(e2, 3),
               "S3_L1_sparse": (round(e3, 3) if e3 is not None else None)}
        rows.append(row)
        say("   K=%-4d rank(G)=%-3d coherence %.3f | S1 %.3f  S2 %.3f  S3 %s"
            % (K, rank_G, coh, e1, e2,
               ("%.3f" % e3) if e3 is not None else "skipped"))

    json.dump({"ds": DS, "rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    say("   If S3 does not beat S1/S2, addressing cannot recover K>ds: the limit is")
    say("   rank(G) <= ds, not the choice of readout, and no re-addressing fixes it.")
    for r in rows:
        if r["K"] > DS:
            best = max(x for x in (r["S1_gram_inverse"], r["S2_pseudoinverse"],
                                   r["S3_L1_sparse"]) if x is not None)
            say("   K=%-4d rank(G)=%-3d  best of S1/S2/S3 = %.3f  (chance = %.3f)"
                % (r["K"], r["rank_G"], best, 1.0 / r["K"]))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
