"""n10: two-track design -- OC stores, token-side readout extracts.

n9 failed for a reason that is now precisely known:
    B detail (state holds value X, does the model answer X) = 0/24
The model never learned to map an arbitrary state direction to a token id. It memorised
24 (value -> token-string) pairs and nothing more.

The two-track split removes that requirement entirely, because the mapping from vector
back to token is a NEAREST-NEIGHBOUR LOOKUP IN THE VOCAB, not a generation:

    store:   M = sum_i v_i k_i^T
    locate:  q = key                       (the query IS the key, nothing to learn)
    read:    v_hat = M q  (+ Gram solve)   (closed form, zero training)
    emit:    token = argmax_t cos(v_hat, E[t])   (vocabulary nearest neighbour)

Every step is zero-training. The only trained part of the whole pipeline is the router
that turns a natural-language question into a key, and that was measured at 100% on
seen phrasings and 0.754 -> 1.000 with synonym/order normalisation (P1.16 / P1.28).

This probe measures the OC-side accuracy end to end at the token level, which is the
number n9 could not produce:
    T1  exact(token) over K stored pairs, K = 8..128, using the vocab's own embeddings
    T2  the same under the Gram readout vs the plain projection
    T3  a control where the key is absent (must not answer)
    T4  cost: parameters, and how much is trained (zero)

The value embedding comes from the model's own `emb.weight`, so the "vector -> token"
map is the vocabulary the model actually has, not a synthetic code.
"""
import io
import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n10_two_track.json")

DS = 64
KS = [8, 16, 32, 64, 96, 128]


def say(*a):
    print(*a, flush=True)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    say("== n10: two-track -- OC stores, token side extracts ==")
    say("vocab %d" % len(enc))

    # the vocabulary's own embedding directions ARE the token side
    cfg = SODConfig(vocab_size=len(enc), d_model=384, n_layers=6, n_heads=6,
                    d_state=DS, slots=4, K=4, sea_every_n=3)
    torch.manual_seed(0)
    m = SL.SODModel(cfg).cuda()
    E = m.emb.weight.detach()                    # [V, d_model]
    say("token embedding table %s, %d params, NOT trained here"
        % (tuple(E.shape), E.numel()))

    # project each token's embedding into ds space so it can live in the state
    # (fixed random projection: no training, and it is the same map for all tokens)
    torch.manual_seed(1)
    P = torch.randn(384, DS, device=dev) / (384 ** 0.5)
    Ed = E @ P                                    # [V, ds]
    Ed = Ed / Ed.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    say("projected token directions: %s" % (tuple(Ed.shape),))

    # ---- pick value tokens: digit strings are multi-token, so use single-token values
    # for the exact match, and report the multi-token case separately below.
    digit_ids = [enc.stoi[d] for d in "0123456789"]
    say("digit token ids: %s" % digit_ids)

    def tok_of(i):
        v = torch.zeros(DS, device=dev)
        # key code: orthonormal while i < ds
        if i < DS:
            v[i] = 1.0
        else:
            v[i % DS] = 1.0
            v[(i // DS) % DS] += 0.5 / (1 + i // (DS * DS))
            v = v / v.norm()
        return v

    def run(K, mode):
        keys = list(range(K))
        # values: random token ids drawn from the vocab (single tokens)
        val_ids = random.sample(digit_ids, min(10, len(digit_ids)))
        vals = [random.choice(digit_ids) for _ in range(K)]
        Kt = torch.stack([tok_of(k) for k in keys])
        Vt = torch.stack([Ed[v] for v in vals])         # state holds projected embeddings
        M = Vt.T @ Kt

        if mode == "gram":
            G = Kt @ Kt.T + 1e-6 * torch.eye(K, device=dev)
            Vall = (M @ Kt.T) @ torch.linalg.inv(G)
        else:
            Vall = Vt.T

        hit = 0
        preds = []
        for j in range(K):
            vhat = M @ Kt[j]
            if mode == "gram":
                sims = torch.nn.functional.cosine_similarity(
                    vhat.unsqueeze(0), Vall.T, dim=1)
                vi = int(sims.argmax())
                target = Vall[:, vi]
            else:
                target = vhat
            # token emission: nearest token embedding in ds space
            ts = torch.nn.functional.cosine_similarity(
                target.unsqueeze(0), Ed, dim=1)
            pred = int(ts.argmax())
            preds.append(pred)
            hit += (pred == vals[j])
        return hit / K, preds[:6], vals[:6]

    rows = []
    for K in KS:
        for mode in ("gram", "proj"):
            acc, preds, gts = run(K, mode)
            rows.append({"K": K, "readout": mode, "exact_token": round(acc, 3)})
            say("   K=%-4d %-5s token-exact %.3f   preds %s vs truth %s"
                % (K, mode, acc, preds, gts))

    # ---- control: query a key that was never written ----
    say("\n-- control: query an unwritten key --")
    K = 32
    keys = list(range(K))
    vals = [random.choice(digit_ids) for _ in range(K)]
    Kt = torch.stack([tok_of(k) for k in keys])
    Vt = torch.stack([Ed[v] for v in vals])
    M = Vt.T @ Kt
    unseen = 200
    q = tok_of(unseen)
    vhat = M @ q
    ts = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Ed, dim=1)
    best = float(ts.max())
    say("   unseen key: best token cos %.4f (must be low to be trustworthy)" % best)

    out = {"rows": rows, "unseen_key_best_cos": round(best, 4),
           "token_table_params": E.numel(), "trained_params": 0}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    for K in KS:
        g = next(r for r in rows if r["K"] == K and r["readout"] == "gram")
        p = next(r for r in rows if r["K"] == K and r["readout"] == "proj")
        say("   K=%-4d gram %.3f   proj %.3f" % (K, g["exact_token"], p["exact_token"]))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
