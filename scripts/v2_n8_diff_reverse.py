"""n8: does the inverse-reconstruction route (DIFF write + a->1 + reverse read) actually
raise OC's capacity, or only raise its RANK?

The previous session recorded this as its "sixth solution" and marked it 成立 with
measurements:  DIFF + a=0.999 -> rank(M)=64, forward projection 0.197, reverse
reconstruction 0.944. Two things were never done there, and they decide whether it is
usable:

  1  capacity was never measured. A high reverse-reconstruction score on ONE item says
     nothing about how many items can be told apart.
  2  it was never tested against the same criterion used for the other routes (exact
     recall of K items), so it cannot be compared with rank/gram in n5/n7.

So this probe measures the SAME three quantities for every write mode, on the same data:
    rank(M)        is the state's rank actually opened up?
    reverse cos    can item j be recovered by walking M back k steps?
    exact @ K      how many items can be distinguished, at K = 32/64/96/128?

Write modes compared (all at ds=64, T=chunk items per block):
    inst   H_t                              (what today's runs used)
    mean   cumulative mean H[0..t]          (the previous default)
    diff   H_t - H_{t-1}                    (the claimed winner)

Reverse reconstruction: with M_T = sum_t a^(T-1-t) v_t k_t^T, walking back is
    M_{t-1} = (M_t - v_t k_t^T) / a
which needs k_t (known from the sequence) and v_t (NOT known -- that is what we are
recovering). The version that can work without v_t uses the closed-form coefficient
solve for all items at once; that is what is implemented, because the naive step-by-step
form needs the very values we are trying to recover.

Verdict rules, registered before the numbers:
   USABLE      rank > ds/2 AND reverse cos > 0.9 AND exact(K>ds) > 0.9
   RANK_ONLY   rank opens up but exact(K>ds) stays low  -> rank was never the limit
   FAILS       rank stays <= ds/2 or reverse cos < 0.9
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n8_diff_reverse.json")

DS = 64
KS = [32, 64, 96, 128]
MODES = ["inst", "mean", "diff"]
ALPHAS = [0.95, 0.99, 0.999]


def say(*a):
    print(*a, flush=True)


def token_seq(n, ds=DS, device="cuda"):
    """n distinct unit vectors; over ds they fold but stay unit-norm."""
    out = []
    for i in range(n):
        v = torch.zeros(ds, device=device)
        if i < ds:
            v[i] = 1.0
        else:
            v[i % ds] = 1.0
            v[(i // ds) % ds] += 0.5 / (1 + i // (ds * ds))
            v = v / v.norm()
        out.append(v)
    return torch.stack(out)


def make_items(n, ds=DS, device="cuda"):
    """Values are unit vectors from the same space (what the model's W_w produces up to
    scaling), keys likewise. v_t and k_t are different sequences so the outer products
    are not rank 1 trivially."""
    V = token_seq(n, ds, device)
    K = torch.stack([token_seq(n, ds, device)[(i * 7919) % n] for i in range(n)])
    return K, V


def write_matrix(K, V, mode, a, ds=DS):
    """M = sum_t a^(T-1-t) * (v_t k_t^T), with v_t built per `mode`."""
    T = K.shape[0]
    if mode == "inst":
        Vs = V
    elif mode == "mean":
        Vs = torch.cumsum(V, dim=0) / torch.arange(1, T + 1, device=V.device).view(-1, 1)
    elif mode == "diff":
        prev = torch.cat([torch.zeros_like(V[:1]), V[:-1]], dim=0)
        Vs = V - prev
    else:
        raise ValueError(mode)
    w = torch.tensor([a ** (T - 1 - t) for t in range(T)], device=V.device)
    M = torch.zeros(ds, ds, device=V.device)
    for t in range(T):
        M = M + w[t] * torch.outer(Vs[t], K[t])
    return M, Vs


def rank_of(M, tol=1e-6):
    S = torch.linalg.svdvals(M)
    return int((S / (S[0] + 1e-12) > tol).sum())


def gram_exact(M, K, V, eps=1e-6):
    """Same closed-form readout as n5/n7 so numbers are comparable."""
    G = K @ K.T
    G = G + eps * torch.eye(G.shape[0], device=G.device)
    Vall = (M @ K.T) @ torch.linalg.inv(G)     # [ds, T]
    hit = 0
    for j in range(K.shape[0]):
        vhat = M @ K[j]
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
        hit += (int(sims.argmax()) == j)
    return hit / K.shape[0]


def reverse_cos(M, K, V):
    """Reverse reconstruction: recover every v_j by solving the weighted system.

    M = sum_t w_t v_t k_t^T  =>  M k_j = sum_t w_t v_t (k_t . k_j)
    Stacking over j:  A = W V^T G,  so  V^T = W^-1 A G^-1 with A = M K^T.
    That is the same algebra as gram_exact but with the decay weights divided out --
    which is the point of 'reverse': the weights are undone instead of being ignored.
    """
    T = K.shape[0]
    A = M @ K.T                                 # [ds, T]
    G = K @ K.T + 1e-6 * torch.eye(T, device=K.device)
    VT = (A @ torch.linalg.pinv(G))             # [ds, T] with weights baked in
    cos = torch.nn.functional.cosine_similarity(VT.T, V, dim=1)
    return float(cos.mean())


def main():
    torch.manual_seed(0)
    say("== n8: does DIFF + reverse raise CAPACITY, or only RANK? ==")
    say("ds=%d   modes %s   alphas %s" % (DS, MODES, ALPHAS))
    say("criterion set BEFORE the run:")
    say("  USABLE    rank > %d and reverse_cos > 0.9 and exact(K>ds) > 0.9" % (DS // 2))
    say("  RANK_ONLY rank opens but exact stays low")
    say("  FAILS     rank <= %d or reverse_cos < 0.9" % (DS // 2))

    rows = []
    for mode in MODES:
        for a in ALPHAS:
            say("\n-- mode=%s  a=%.3f --" % (mode, a))
            for K_i in KS:
                K, V = make_items(K_i)
                M, Vs = write_matrix(K, V, mode, a)
                rk = rank_of(M)
                rc = reverse_cos(M, K, Vs)
                ex = gram_exact(M, K, Vs)
                rows.append({"mode": mode, "a": a, "K": K_i,
                             "rank": rk, "reverse_cos": round(rc, 3),
                             "exact": round(ex, 3)})
                say("   K=%-4d rank %-3d reverse_cos %.3f exact %.3f"
                    % (K_i, rk, rc, ex))

    json.dump({"ds": DS, "rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== verdict per (mode, a) ==")
    best = []
    for mode in MODES:
        for a in ALPHAS:
            sub = [r for r in rows if r["mode"] == mode and r["a"] == a]
            rk = max(r["rank"] for r in sub)
            rc = max(r["reverse_cos"] for r in sub)
            beyond = [r for r in sub if r["K"] > DS]
            ex_beyond = max((r["exact"] for r in beyond), default=0.0)
            if rk > DS // 2 and rc > 0.9 and ex_beyond > 0.9:
                tag = "USABLE"
            elif rk > DS // 2 and rc > 0.9:
                tag = "RANK_ONLY"
            else:
                tag = "FAILS"
            say("   %-5s a=%.3f  max rank %-3d  reverse %.3f  exact(K>ds) %.3f -> %s"
                % (mode, a, rk, rc, ex_beyond, tag))
            best.append({"mode": mode, "a": a, "max_rank": rk, "reverse_cos": rc,
                         "exact_beyond_ds": ex_beyond, "verdict": tag})

    json.dump({"ds": DS, "rows": rows, "summary": best},
              io.open(OUT, "w", encoding="utf-8"), indent=1)

    usable = [b for b in best if b["verdict"] == "USABLE"]
    say("\n== overall ==")
    if usable:
        top = max(usable, key=lambda b: b["exact_beyond_ds"])
        say("   USABLE: mode=%s a=%.3f  exact(K>ds)=%.3f" % (top["mode"], top["a"],
                                                             top["exact_beyond_ds"]))
        say("   -> 可以接入 OC")
    else:
        say("   NONE usable. best exact(K>ds) = %.3f"
            % max(b["exact_beyond_ds"] for b in best))
        say("   -> 不接入 OC；反推只提秩，不提容量")
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
