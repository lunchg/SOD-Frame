"""n14: (a) fix route B by storing values as individual TOKENS, so the value space is
the whole vocabulary instead of 10 digits; (b) measure whether OC beats a plain token
table at the same job.

(a) The diagnosis from n13 was exact:
        rank(M) <= rank(value side)
    With 3-digit values drawn from 10 digits, the value side has rank 10, so a 32-item
    state could only separate 10 of them (L2: ranks 9/10/10; L7 control with unique
    value directions: rank 26, exact 1.000).
    Fix: do not compress a value into "3 digits = 30 bits". Store each value TOKEN as its
    own item, so its direction comes from the 8,537-entry vocabulary.

(b) The honest comparison against a token table. Two stores hold the same N (key -> token)
    pairs; both are read with the same nearest-neighbour emission:
        TOKEN TABLE   one embedding row per stored item          N x ds params
        OC            one ds x ds matrix, capacity ds            ds x ds params
    At N <= ds the OC uses FEWER parameters than a table of N rows only while N < ds;
    at N = ds they are equal; beyond that the OC cannot hold them at all while the table
    keeps growing linearly. That crossover is the whole question, so it is measured at
    N = 8/16/32/64/128 rather than argued.

Both stores are read the same way, so any accuracy difference is due to the store, not
to the readout.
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
OUT = os.path.join(RUNS, "v2_n14_tokens_vs_oc.json")

DS = 64
NS = [8, 16, 32, 64, 128]
NDIG = 3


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
    say("== n14: token-granular OC, vs a plain token table ==")
    say("vocab %d, ds %d" % (len(enc), DS))

    cfg = SODConfig(vocab_size=len(enc), d_model=384, n_layers=6, n_heads=6,
                    d_state=DS, slots=4, K=4, sea_every_n=3)
    torch.manual_seed(0)
    m = SL.SODModel(cfg).cuda()
    E = m.emb.weight.detach().clone()
    torch.manual_seed(1)
    P = torch.randn(384, DS, device=dev) / (384 ** 0.5)
    Ed = E @ P
    Ed = Ed / Ed.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    # candidate value tokens: every vocabulary id is a legal value, so the value side is
    # as wide as the vocabulary (this is the fix from n13)
    all_ids = list(range(len(enc)))

    def key_code(i):
        v = torch.zeros(DS, device=dev)
        v[i % DS] = 1.0
        if i >= DS:
            v[(i // DS) % DS] += 0.5 / (1 + i // (DS * DS))
            v = v / v.norm()
        return v

    def emit(tv, restrict=None):
        """vector -> token id by nearest neighbour (same for both stores)."""
        ts = torch.nn.functional.cosine_similarity(tv.unsqueeze(0), Ed, dim=1)
        if restrict is not None:
            sub = ts[restrict]
            return restrict[int(sub.argmax())]
        return int(ts.argmax())

    rows = []
    for N in NS:
        keys = random.sample(range(1, 400), N)
        val_ids = random.sample(all_ids, N)          # one token per item, all distinct
        Kt = torch.stack([key_code(k) for k in keys])
        Vt = torch.stack([Ed[v] for v in val_ids])
        G = Kt @ Kt.T + 1e-6 * torch.eye(N, device=dev)

        # ---------- OC store: M = sum v k^T, capacity ds ----------
        M = Vt.T @ Kt
        Vall = (M @ Kt.T) @ torch.linalg.inv(G)
        oc_ok = 0
        for i in range(N):
            vhat = M @ Kt[i]
            sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
            j = int(sims.argmax())
            oc_ok += (emit(Vall[:, j]) == val_ids[i])
        S = torch.linalg.svdvals(M)
        oc_rank = int((S / (S[0] + 1e-12) > 1e-6).sum())

        # ---------- token table: one row per stored item ----------
        # rows are the value vectors themselves; a lookup by key index is exact
        tab_ok = sum(1 for i in range(N) if emit(Vt[i]) == val_ids[i])

        rows.append({
            "N": N,
            "oc_exact": round(oc_ok / N, 3), "oc_rank": oc_rank,
            "oc_params": DS * DS,
            "table_exact": round(tab_ok / N, 3),
            "table_params": N * DS,
            "oc_fewer_params": DS * DS < N * DS,
        })
        say("   N=%-4d OC %.3f (rank %-3d, %d params)  TABLE %.3f (%d params)  "
            "OC cheaper: %s"
            % (N, oc_ok / N, oc_rank, DS * DS, tab_ok / N, N * DS,
               "yes" if DS * DS < N * DS else "no"))

    # ---------- the multi-digit task again, now token-granular ----------
    say("\n-- the n12 task again, values stored as separate tokens --")
    K = 32
    keys = random.sample(range(1, 400), K)
    vals = ["".join(random.choice("0123456789") for _ in range(NDIG)) for _ in range(K)]
    Kt = torch.stack([key_code(k) for k in keys])
    G = Kt @ Kt.T + 1e-6 * torch.eye(K, device=dev)
    ok = 0
    preds = []
    for pos in range(NDIG):
        ids = [enc.stoi[s[pos]] for s in vals]
        Vpos = torch.stack([Ed[i] for i in ids])
        Mp = Vpos.T @ Kt
        Vp = (Mp @ Kt.T) @ torch.linalg.inv(G)
        out_pos = []
        for i in range(K):
            vhat = Mp @ Kt[i]
            sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vp.T, dim=1)
            j = int(sims.argmax())
            # restrict emission to the 10 digit tokens (the task only uses digits)
            tok = emit(Vp[:, j], restrict=[enc.stoi[d] for d in "0123456789"])
            out_pos.append(enc.tokens[tok])
        if pos == 0:
            preds = out_pos
        else:
            preds = [p + q for p, q in zip(preds, out_pos)]
    ok = sum(1 for p, v in zip(preds, vals) if p == v)
    say("   per-position matrices, digit-restricted emit: %.3f"
        % (ok / K))
    say("   preds %s" % preds[:5])
    say("   truth %s" % vals[:5])

    out = {"rows": rows, "multidigit_per_position": round(ok / K, 3)}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    say("   %-6s %10s %10s %12s %12s" % ("N", "OC exact", "OC params", "TABLE exact", "TABLE params"))
    for r in rows:
        say("   %-6d %10.3f %10d %12.3f %12d"
            % (r["N"], r["oc_exact"], r["oc_params"], r["table_exact"], r["table_params"]))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
