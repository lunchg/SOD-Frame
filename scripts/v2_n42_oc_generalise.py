"""n42: can OC generalise to an UNSEEN key that is CLOSE to a stored one?

Today's OC reads by exact key: q = key, v_hat = M q. An unseen key has no address, so it
returns nothing (or the nearest stored item by accident). n19 measured what a
no-training content match does: it degrades fast past C=8 and NEVER refuses
(refusal 0.000). So "generalise" needs a defined mechanism, not a hope.

Three candidate mechanisms, in increasing cost:

  G1  soft key       read with a WEIGHTED combination of all stored keys whose weights
                     are similarities to the query. This is a kernel read. Zero training.
                     Question: does it help, or does it smear (n19's failure)?
  G2  interpolated   find the two nearest stored keys and blend their values by weight.
                     Zero training. Question: is a blend EVER the right answer, given the
                     value space is discrete?
  G3  trained head   learn a small projection that maps "query text" -> key direction.
                     This is the router again (n23: 6 frames/action -> 0.988).

The measurement that decides: build a task where the RIGHT answer for an unseen key is
defined. Without that, "generalisation" cannot be scored. The cleanest such task is
interpolation over an ordinal axis: store values at even positions, query odd ones, and
the correct answer is defined as the average of the two neighbours. If a mechanism can
hit that, it generalises in a measurable sense. If it cannot, the honest conclusion is
that OC needs a trained mapping (G3), and that is a different design.

This probe does NOT claim MoE-style generalisation. It measures whether ANY zero-training
read can produce a value for a key that was never written.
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
OUT = os.path.join(RUNS, "v2_n42_oc_generalise.json")

DS = 64


def say(*a):
    print(*a, flush=True)


def unit(i, d=DS, device="cuda"):
    v = torch.zeros(d, device=device)
    if i < d:
        v[i] = 1.0
    else:
        v[i % d] = 1.0
        v[(i // d) % d] += 0.5 / (1 + i // (d * d))
        v = v / v.norm()
    return v


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    random.seed(0)
    say("== n42: can a zero-training OC read give a value for an UNSEEN key? ==")

    # ---- task with a DEFINED answer for unseen keys ----
    # store values at positions 0,2,4,... and query 1,3,5,...
    # the defined correct answer is the mean of the two neighbours
    N_STORED = 32
    stored_pos = list(range(0, 2 * N_STORED, 2))
    query_pos = [p + 1 for p in stored_pos[:-1]]

    # scalar value per position, so "average of neighbours" is well defined
    base = torch.linspace(0.0, 1.0, 2 * N_STORED)
    values = {p: float(base[p]) for p in range(2 * N_STORED)}

    # encode a scalar as a direction: value*e0 + sqrt(1-v^2)*e1  (unit circle)
    def val_vec(v):
        t = torch.zeros(DS, device="cuda")
        t[0] = v
        t[1] = (max(0.0, 1 - v * v)) ** 0.5
        return t / t.norm().clamp_min(1e-9)

    K = torch.stack([unit(p) for p in stored_pos])
    V = torch.stack([val_vec(values[p]) for p in stored_pos])
    M = V.T @ K
    G = K @ K.T + 1e-6 * torch.eye(len(stored_pos), device="cuda")
    Vall = (M @ K.T) @ torch.linalg.inv(G)

    def decode_scalar(vec):
        """recover v from the unit-circle encoding: v = component along e0."""
        return float(vec[0] / vec.norm().clamp_min(1e-9))

    def truth_for(qpos):
        return (values[qpos - 1] + values[qpos + 1]) / 2.0

    # ---- G0: today's OC -- exact address only ----
    say("\n-- G0: exact key only (today's OC) --")
    q = unit(query_pos[0])
    vhat = M @ q
    hit_exact = int(torch.nn.functional.cosine_similarity(
        vhat.unsqueeze(0), Vall.T, dim=1).argmax())
    say("   query position %d (never stored): the exact read returns stored item #%d"
        % (query_pos[0], hit_exact))
    say("   -> an unseen key has no address; the read silently returns a neighbour")

    # ---- G1: soft / kernel read over ALL stored keys ----
    say("\n-- G1: kernel read -- weight all stored keys by similarity --")
    def kernel_read(qpos, tau):
        q = unit(qpos)
        sims = torch.nn.functional.cosine_similarity(K, q.unsqueeze(0), dim=1)
        w = torch.softmax(sims / tau, dim=0)
        mix = (w.unsqueeze(1) * V).sum(0)
        return decode_scalar(mix)

    best_g1 = None
    for tau in (0.01, 0.05, 0.1, 0.3, 1.0):
        errs = [abs(kernel_read(p, tau) - truth_for(p)) for p in query_pos]
        mae = sum(errs) / len(errs)
        say("   tau=%-5.2f  mean |error| = %.4f" % (tau, mae))
        if best_g1 is None or mae < best_g1[1]:
            best_g1 = (tau, mae)
    say("   best G1: tau=%.2f, MAE=%.4f" % best_g1)

    # ---- G2: interpolate between the two nearest keys ----
    say("\n-- G2: blend the two nearest stored keys --")
    errs = []
    for p in query_pos:
        q = unit(p)
        sims = torch.nn.functional.cosine_similarity(K, q.unsqueeze(0), dim=1)
        top = torch.topk(sims, 2)
        w = torch.softmax(top.values, dim=0)
        mix = (w[0] * V[top.indices[0]] + w[1] * V[top.indices[1]])
        errs.append(abs(decode_scalar(mix) - truth_for(p)))
    g2_mae = sum(errs) / len(errs)
    say("   MAE = %.4f" % g2_mae)

    # ---- G3: what would a trained mapping cost? ----
    say("\n-- G3: a trained query->key mapping --")
    say("   that is the router: n23 measured 6 frames/action -> held-out 0.988")
    say("   it needs gradients, and it maps TEXT to an action, not to a value")

    # ---- the honest baseline: what does "no answer" score? ----
    say("\n-- baseline: returning the nearest stored value unchanged --")
    errs = []
    for p in query_pos:
        q = unit(p)
        sims = torch.nn.functional.cosine_similarity(K, q.unsqueeze(0), dim=1)
        j = int(sims.argmax())
        errs.append(abs(decode_scalar(V[j]) - truth_for(p)))
    base_mae = sum(errs) / len(errs)
    say("   MAE = %.4f   (this is what today's OC effectively does)" % base_mae)

    say("\n== comparison ==")
    say("   nearest-neighbour (today)  MAE %.4f" % base_mae)
    say("   G1 kernel                  MAE %.4f" % best_g1[1])
    say("   G2 two-neighbour blend     MAE %.4f" % g2_mae)
    rows = {"nearest": base_mae, "kernel": best_g1[1], "blend": g2_mae}
    best = min(rows, key=rows.get)
    say("   best: %s (MAE %.4f)" % (best, rows[best]))
    say("   the interpolation task's own scale: values span 0..1, so MAE 0.02 == one")
    say("   step of the underlying grid (%.4f)" % (1.0 / (2 * N_STORED)))

    out = {"task": "store even positions, query odd; correct = mean of neighbours",
           "n_stored": N_STORED, "n_query": len(query_pos),
           "mae": {k: round(v, 4) for k, v in rows.items()},
           "best": best,
           "grid_step": round(1.0 / (2 * N_STORED), 4),
           "note": "zero-training mechanisms only; G3 (trained map) not tested here"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
