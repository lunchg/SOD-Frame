"""n6: when OC fails at K > ds, is the information GONE or merely UNREADABLE?

This is the A/B split that decides the next design move:

  A  information is not in M          -> no readout can recover it; capacity is a hard
                                         wall and the only lever is more dimensions
  B  information is in M, readout fails -> a better readout (or more conditioning)
                                         recovers it; the wall is soft

Four tests, all zero-training, ordered from cheapest to most decisive:

  T1  oracle readout    pick the coefficient vector that MAXIMISES agreement with the
                        true values (we are allowed to peek). If an oracle readout can
                        recover the stored values, they are present; if even peeking
                        cannot, they are not there.
  T2  noise floor       how far is the best achievable readout from chance? If the best
                        is at chance, M holds no usable trace of the individual values.
  T3  orthogonal probe  project M onto the span of the true V and measure energy kept.
                        This separates "M has the value directions" from "the readout
                        cannot separate which is which".
  T4  rank of the used subspace    rank(M) vs K. If rank saturates at ds while K > ds,
                        several stored items necessarily share a direction -- a counting
                        fact, not an algorithm problem.

T1 is the decisive one: an oracle that is allowed to look at the answer is the upper
bound of any readout. exact_oracle < 1 means the wall is A.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n6_gone_or_unreadable.json")

DS = 64
KS = [32, 64, 96, 128, 192]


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
    idx = list(range(K))
    Kt = torch.stack([code(i, ds, device) for i in idx])
    Vt = torch.stack([code((i * 7919) % (ds * ds), ds, device) for i in idx])
    M = Vt.T @ Kt
    return Kt, Vt, M


def t1_oracle(Kt, Vt, M):
    """Upper bound of ANY readout, allowed to see the answers.

    For each stored item i, we know its true value Vt[i]. The question is whether M
    contains enough to point at item i when queried with Kt[i]. The best any linear
    readout can do is:
        v_hat_i = M @ (W Kt[i])
    so we ask: does there exist ONE linear W (ds x ds) that makes all of them match?

    Instead of solving for W exactly (which would be the same as memorising), we use a
    simpler oracle: least-squares fit of v_hat = M q to V over the K pairs, then count
    how many are nearest-neighbours of their own value. If that upper bound is at
    chance, the information is absent.
    """
    Q = Kt.T                                  # [ds, K]
    A = M @ Q                                 # [ds, K] what M produces per key
    # best linear map from A to V (least squares), which is the strongest oracle
    W = torch.linalg.lstsq(A.T, Vt).solution  # [K, ds] -> fit A.T @ W = Vt
    pred = A.T @ W                            # [K, ds]
    hit = 0
    for i in range(Kt.shape[0]):
        sims = torch.nn.functional.cosine_similarity(pred[i].unsqueeze(0), Vt, dim=1)
        hit += (int(sims.argmax()) == i)
    return hit / Kt.shape[0]


def t2_noise_floor(Kt, Vt, M):
    """Best achievable per-item cosine, and whether it beats a random baseline."""
    Q = Kt.T
    A = M @ Q
    W = torch.linalg.lstsq(A.T, Vt).solution
    pred = A.T @ W
    cos = torch.nn.functional.cosine_similarity(pred, Vt, dim=1)
    rand = torch.nn.functional.cosine_similarity(
        pred[torch.randperm(pred.shape[0])], Vt, dim=1)
    return {"best_mean_cos": round(float(cos.mean()), 4),
            "shuffled_mean_cos": round(float(rand.mean()), 4),
            "margin": round(float(cos.mean() - rand.mean()), 4)}


def t3_energy(Vt, M):
    """How much of M's OUTPUT energy lies in the span of the stored values?

    Vt is [K, ds], so its row space lives in ds dims. We want the projector onto
    span(Vt) inside ds, then apply it to M's columns (M maps keys into value space).
        U_r  from the economy SVD of Vt  -> [ds, r]
        P    = U_r U_r^T                 -> [ds, ds]
        keep = ||P M|| / ||M||
    """
    # Basis of span(Vt) inside ds dims. Vt is [K, ds] and its rows live in ds, so the
    # orthonormal basis comes from the QR of Vt^T ([ds, K] -> [ds, r]). Using SVD here
    # was wrong: for K < ds the SVD returns Vh with only K rows, so the projector came
    # out [K, K] instead of [ds, ds] -- that is what the shape error was.
    Q, _ = torch.linalg.qr(Vt.T)                # [ds, min(K, ds)]
    r = Q.shape[1]
    P = Q @ Q.T                                 # [ds, ds]
    MP = P @ M
    keep = float(MP.norm() / (M.norm() + 1e-12))
    return {"value_span_energy_kept": round(keep, 4), "value_span_rank": r}


def t4_rank(M):
    S = torch.linalg.svdvals(M)
    keep = S / (S[0] + 1e-12)
    return {"rank_numeric": int((keep > 1e-6).sum()),
            "rank95": int((torch.cumsum(S ** 2, 0) / (S ** 2).sum() < 0.95).sum()) + 1}


def main():
    torch.manual_seed(0)
    say("== n6: at K > ds, is the information gone or unreadable? ==")
    say("ds=%d   (K <= ds is exact, so the interesting region is K > ds)" % DS)

    rows = []
    for K in KS:
        Kt, Vt, M = build(K)
        o = t1_oracle(Kt, Vt, M)
        nf = t2_noise_floor(Kt, Vt, M)
        e = t3_energy(Vt, M)
        rk = t4_rank(M)
        row = {"K": K, "K_over_ds": round(K / DS, 2),
               "T1_oracle_exact": round(o, 3), "T2": nf, "T3": e, "T4": rk}
        rows.append(row)
        say("   K=%-4d (%.1f x ds)  oracle %.3f  cos %.3f vs shuffled %.3f  "
            "span kept %.3f  rank %d"
            % (K, K / DS, o, nf["best_mean_cos"], nf["shuffled_mean_cos"],
               e["value_span_energy_kept"], rk["rank_numeric"]))

    json.dump({"ds": DS, "rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== verdict ==")
    for r in rows:
        K = r["K"]
        if K <= DS:
            tag = "within capacity (rank bound not hit)"
        elif r["T1_oracle_exact"] >= 0.99:
            tag = "B: readable with a better readout (information is present)"
        elif r["T2"]["margin"] < 0.05:
            tag = "A: information is GONE (oracle is at chance)"
        else:
            tag = "partial: some trace survives but not enough to identify"
        say("   K=%-4d oracle %.3f  margin %.3f  -> %s"
            % (K, r["T1_oracle_exact"], r["T2"]["margin"], tag))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
