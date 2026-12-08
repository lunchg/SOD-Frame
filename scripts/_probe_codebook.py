# -*- coding: utf-8 -*-
"""probe: how many codebook entries are needed before the digits survive?"
Also decides the bits-per-token accounting."""
import os
import sys

import numpy as np

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import measure_util as U

log = U.Log(os.path.join(U.RUNS, "_probe_codebook.log"))
U.pin(log)
import oc_enc
enc = oc_enc.OCEncoder()
model, _ = U.build_model(enc, os.path.join(U.RUNS, "ckpt_n152_refuse.pt"), log)
cases = U.make_cases()
emb = model.emb.weight.detach()
used = sorted({t for c in cases for t in enc.encode(c["field_text"])})
log("used token types: %d" % len(used))
digit_ids = {t for t in used if len(enc.tokens[t]) == 1 and enc.tokens[t].isdigit()}
log("digit ids among used: %d %s" % (len(digit_ids), sorted(
    enc.tokens[t] for t in digit_ids)))
X = emb[used]


def kmeans(x, k, iters=50, seed=0):
    g = np.random.default_rng(seed)
    cent = x[g.choice(len(x), size=min(k, len(x)), replace=False)].clone()
    for _ in range(iters):
        d = ((x[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(len(cent)):
            m = lab == j
            if m.any():
                cent[j] = x[m].mean(0)
    d = ((x[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
    return cent, d.argmin(1)


for K in (8, 16, 32, 64, 128, 256):
    cent, lab = kmeans(X, K)
    cent_n = cent / cent.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    emb_n = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    rep = (emb_n @ cent_n.t()).argmax(0).tolist()
    tok2rep = {t: rep[int(lab[i])] for i, t in enumerate(used)}
    # how many DISTINCT digit ids survive distinctly?
    dmap = {}
    for t in digit_ids:
        dmap.setdefault(enc.tokens[t], set()).add(enc.tokens[tok2rep[t]])
    collisions = sum(1 for t in digit_ids if tok2rep[t] != t)
    intact = 0
    for c in cases:
        txt = enc.decode([tok2rep.get(t, t) for t in enc.encode(c["field_text"])])
        if c["num"] in txt:
            intact += 1
    bits = float(np.log2(K))
    log("K=%3d bits/token %.1f -> digits changed %2d/%2d, passages keeping number %2d/%d"
        % (K, bits, collisions, len(digit_ids), intact, len(cases)))
log.close()
