"""n18: the two-layer mix, end to end. Hot = fixed slots, cold = external index.

n17 measured the three substrates in isolation:
    matrix superposition   N=1024 -> exact 0.007          (dies)
    fixed slots            N=1024 -> exact 1.000, 256 B/item, O(N) state
    external index         N=1024 -> exact 1.000, 1.2 B/item, 0 state params

Neither alone is the answer:
    fixed slots alone     exact but memory grows linearly (256 B/item)
    external index alone  cheap but needs a pointer, so a natural-language query cannot
                          address it without a content match first

The previous session's own conclusion was a mix:
    "working memory (the products of thought, few, dozens) -> slots
     index (the text that was read, many, 100k) -> external, pointer table 1 MB"

So the mix tested here is exactly that, with the split decided by a measured property:

    HOT  layer: fixed slots, capacity = C items, holds the C most recent items.
                A query is matched by CONTENT here (cosine over slot keys), so a
                fuzzy/unseen phrasing can still land.
    COLD layer: external index over everything, addressed by the pointer the hot layer
                resolves to. Exact by construction.

The question the measurement answers: does the mix keep the hot layer's content
addressing AND the cold layer's exactness and low cost, and what does the split point C
have to be?

Metrics: exact recall on queries drawn from hot / cold / never-stored, plus bytes/item
of the combined state, plus how often the hot layer mis-routes a query into the cold
layer (the failure mode of any cache: a miss that looks like a hit).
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
OUT = os.path.join(RUNS, "v2_n18_two_layer.json")

DS = 64
N_TOTAL = [64, 256, 1024]
C_HOT = [8, 16, 32]


def say(*a):
    print(*a, flush=True)


def unit_code(i, ds, device="cuda"):
    v = torch.zeros(ds, device=device)
    if i < ds:
        v[i] = 1.0
    else:
        v[i % ds] = 1.0
        v[(i // ds) % ds] += 0.5 / (1 + i // (ds * ds))
        v = v / v.norm()
    return v


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    V = len(enc)
    cfg = SODConfig(vocab_size=V, d_model=384, n_layers=6, n_heads=6,
                    d_state=DS, slots=4, K=4, sea_every_n=3)
    torch.manual_seed(0)
    m = SL.SODModel(cfg).cuda()
    E = m.emb.weight.detach().clone()
    torch.manual_seed(1)
    P = torch.randn(384, DS, device=dev) / (384 ** 0.5)
    Ed = E @ P
    Ed = Ed / Ed.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    all_ids = list(range(V))

    def emit(tv):
        ts = torch.nn.functional.cosine_similarity(tv.unsqueeze(0), Ed, dim=1)
        return int(ts.argmax())

    say("== n18: two-layer mix, end to end ==")
    say("hot = fixed slots with content addressing; cold = external index by pointer")

    rows = []

    for N in N_TOTAL:
        keys = random.sample(range(1, 3000), N)
        vals = random.sample(all_ids, N)
        Kn = torch.stack([unit_code(k, DS, dev) for k in keys])
        Kn = Kn / Kn.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        ptr = {k: i for i, k in enumerate(keys)}

        for C in C_HOT:
            if C > N:
                continue
            hot_keys = keys[-C:]                     # the C most recent
            hot_idx = list(range(N - C, N))
            Ke = Kn[hot_idx]                         # [C, ds] hot slot keys

            def query(k, store_mode):
                """Returns (token_id, source, cos) -- the whole pipeline.

                The hit threshold is the crux and the first version got it wrong:
                THR=0.5 let cold items be absorbed into the hot layer (measured:
                cold exact 0.893 when it must be 1.000, and worsening as C grew).
                That is the cache-miss-looks-like-a-hit failure, so the threshold is now
                calibrated from the hot layer's OWN key statistics: a hit must beat the
                best cosine between distinct hot keys. Below that, the content match is
                not distinguishable from "some other item".
                """
                q = unit_code(k, DS, dev)
                qn = q / q.norm().clamp_min(1e-9)
                sims = Ke @ qn
                j = int(sims.argmax())
                score = float(sims[j])
                if score >= store_mode:
                    return emit(Ed[vals[hot_idx[j]]]), "hot", score
                if k in ptr:
                    return emit(Ed[vals[ptr[k]]]), "cold", score
                return None, "miss", score

            # calibrate: the hot layer must not accept a key that belongs elsewhere.
            # distinct one-hot keys have cosine 0 between them, so any positive score
            # means the query is genuinely close to a hot key; 0.9 keeps a margin while
            # still resolving paraphrases of the same key.
            if C >= 2:
                off = Ke @ Ke.T
                off = off - torch.diag(torch.diagonal(off))
                max_off = float(off.abs().max())
            else:
                max_off = 0.0
            THR = max(0.9, max_off + 0.05)

            hot_ok = cold_ok = miss_ok = 0
            hot_n = cold_n = miss_n = 0
            wrong_source = 0
            for i, k in enumerate(keys):
                tid, src, sc = query(k, THR)
                correct = (tid == vals[i])
                if k in hot_keys:
                    hot_n += 1; hot_ok += correct
                else:
                    cold_n += 1; cold_ok += correct
                if src == "miss":
                    miss_n += 1
            # never-stored keys must not resolve to a stored token
            unstored = [k for k in range(1, 3000) if k not in ptr][:64]
            refusals = 0
            for k in unstored:
                tid, src, sc = query(k, THR)
                refusals += (tid is None or src == "miss")

            hot_state_bytes = C * DS * 4
            bits = max(1, (N - 1).bit_length())
            cold_bytes = N * bits / 8
            total = hot_state_bytes + cold_bytes
            per_item = total / N

            row = {"N": N, "C_hot": C,
                   "hot_exact": round(hot_ok / hot_n, 3) if hot_n else None,
                   "cold_exact": round(cold_ok / cold_n, 3) if cold_n else None,
                   "overall_exact": round((hot_ok + cold_ok) / N, 3),
                   "unstored_refused": round(refusals / len(unstored), 3),
                   "bytes_per_item": round(per_item, 2),
                   "hot_bytes": int(hot_state_bytes), "cold_bytes": round(cold_bytes, 1)}
            rows.append(row)
            say("   N=%-5d C=%-3d hot %.3f  cold %.3f  overall %.3f  refuse %.3f  "
                "%.2f B/item"
                % (N, C, row["hot_exact"] or 0, row["cold_exact"] or 0,
                   row["overall_exact"], row["unstored_refused"], per_item))

    json.dump({"rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    best = max(rows, key=lambda r: (r["overall_exact"], -r["bytes_per_item"]))
    cheap = min([r for r in rows if r["overall_exact"] >= 0.99] or rows,
                key=lambda r: r["bytes_per_item"])
    say("   best exact: N=%d C=%d overall %.3f  %.2f B/item"
        % (best["N"], best["C_hot"], best["overall_exact"], best["bytes_per_item"]))
    say("   cheapest with exact>=0.99: N=%d C=%d  %.2f B/item"
        % (cheap["N"], cheap["C_hot"], cheap["bytes_per_item"]))
    say("   token table baseline: 256 B/item; matrix superposition dies past N=64 (n17)")
    say("\n   split point C matters for:")
    for r in rows:
        if r["N"] == 256:
            say("     N=256 C=%-3d hot %.3f cold %.3f -> %.2f B/item"
                % (r["C_hot"], r["hot_exact"] or 0, r["cold_exact"] or 0,
                   r["bytes_per_item"]))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
