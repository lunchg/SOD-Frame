"""n4: can a SMALL amount of training bring OC's readout back up?

The question is sharpened first, because "train OC" is ambiguous: OC is a state
(M = sum v k^T), not a parameter. What can be trained is only the machinery around it:

  A  readout projections   wq_r / wv_r / wo_r   (what the model reads M with)
  B  write projections     W_w / W_k            (what turns H into keys/values)
  C  the state itself      M trained by gradient (this is no longer OC at all)

Each choice changes the claim being tested:
  * A/B still write with one pass, but the read/write projections are no longer free,
    so "zero training" stops being true and N becomes finite.
  * C is just a parameter memory and is not OC.

Measured baseline to beat (zero training, K=64/128):
  loop.1b  R1 projection  0.344 @ K=64,  0.148 @ K=128
           R2 gram        0.656 @ K=64,  0.273 @ K=128
  n2       linear codes   0.797 @ K=64

So this probe trains ONLY the readout projections (option A), with a small step budget,
and reports exact at K=64 and K=128 before and after. If it recovers to ~1.0 the answer
is "yes, but it is no longer free". If it does not, the interference is in the keys and
no readout reweighting can undo it.

Two readouts are compared because they fail for different reasons:
  projection  v_hat = M @ q              (exact iff keys are orthonormal)
  gram        V_all = (M K^T) G^-1       (tolerates correlated keys while T <= ds)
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
OUT = os.path.join(RUNS, "v2_n4_oc_small_train.json")

DS = 64
KS = [16, 32, 64, 128]
KEY_SPACE = 500
VAL_SPACE = 500


def say(*a):
    print(*a, flush=True)


def code(t, ds=DS, device="cuda"):
    v = torch.zeros(ds, device=device)
    v[t % ds] = 1.0
    if t >= ds:
        v[(t // ds) % ds] += 0.5
    return v


def build(keys, vals, device="cuda"):
    K = torch.stack([code(k, DS, device) for k in keys])
    V = torch.stack([code(v, DS, device) for v in vals])
    return V.T @ K, K, V


def exact_proj(M, K, V, Wq=None):
    """v_hat = M @ (Wq k) ; nearest written value by cosine. Wq=None -> identity."""
    hit = 0
    for i in range(K.shape[0]):
        q = K[i] if Wq is None else Wq(K[i])
        vhat = M @ q
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), V, dim=1)
        hit += (int(sims.argmax()) == i)
    return hit / K.shape[0]


def exact_gram(M, K, V, eps=1e-6, Wq=None):
    G = K @ K.T + eps * torch.eye(K.shape[0], device=K.device)
    Vall = (M @ K.T) @ torch.linalg.inv(G)
    hit = 0
    for i in range(K.shape[0]):
        q = K[i] if Wq is None else Wq(K[i])
        vhat = M @ q
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
        hit += (int(sims.argmax()) == i)
    return hit / K.shape[0]


def train_readout(M, K, V, steps=200, lr=1e-2, readout="proj", device="cuda"):
    """Train a per-dimension query reweighting (a diagonal Wq) -- the smallest possible
    trainable readout, so the step budget is not wasted on capacity.

    A diagonal is deliberate: it can only rescale which directions the readout trusts,
    which is exactly the 'small training' the question asks about. If this cannot fix
    the interference, a full matrix would be doing something else (learning the data),
    not repairing the readout.
    """
    w = torch.nn.Parameter(torch.ones(DS, device=device))
    opt = torch.optim.Adam([w], lr=lr)
    lossf = torch.nn.MSELoss()
    for step in range(steps):
        loss = 0.0
        for i in range(K.shape[0]):
            q = K[i] * w
            if readout == "proj":
                vhat = M @ q
                loss = loss + lossf(vhat, V[i])
            else:
                G = K @ K.T + 1e-6 * torch.eye(K.shape[0], device=K.device)
                Vall = (M @ K.T) @ torch.linalg.inv(G)
                vhat = M @ q
                loss = loss + lossf(vhat, Vall[:, i])
        opt.zero_grad(); loss.backward(); opt.step()
    return w.detach()


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    say("== n4: does small training on the readout rescue OC at K>32? ==")
    say("ds=%d, readout parameter = a diagonal reweight (%d params)" % (DS, DS))

    rows = []
    for Ksz in KS:
        keys = random.sample(range(1, KEY_SPACE), Ksz)
        vals = random.sample(range(1, VAL_SPACE), Ksz)
        M, Kt, Vt = build(keys, vals)

        p0 = exact_proj(M, Kt, Vt)
        g0 = exact_gram(M, Kt, Vt)

        wq_p = train_readout(M, Kt, Vt, steps=300, readout="proj")
        p1 = exact_proj(M, Kt, Vt, Wq=lambda x: x * wq_p)

        wq_g = train_readout(M, Kt, Vt, steps=300, readout="gram")
        g1 = exact_gram(M, Kt, Vt, Wq=lambda x: x * wq_g)

        row = {"K": Ksz,
               "proj_before": round(p0, 3), "proj_after": round(p1, 3),
               "gram_before": round(g0, 3), "gram_after": round(g1, 3),
               "proj_gain": round(p1 - p0, 3), "gram_gain": round(g1 - g0, 3),
               "trained_params": DS}
        rows.append(row)
        say("   K=%-4d  proj %.3f -> %.3f (%+.3f)   gram %.3f -> %.3f (%+.3f)"
            % (Ksz, p0, p1, p1 - p0, g0, g1, g1 - g0))

    json.dump({"ds": DS, "rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    bad = [r for r in rows if r["proj_before"] < 0.9 or r["gram_before"] < 0.9]
    if not bad:
        say("   nothing to rescue: OC already exact at every K tested")
    else:
        for r in bad:
            say("   K=%-4d  best zero-training %.3f -> after %d params trained %.3f"
                % (r["K"], max(r["proj_before"], r["gram_before"]),
                   r["trained_params"], max(r["proj_after"], r["gram_after"])))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
