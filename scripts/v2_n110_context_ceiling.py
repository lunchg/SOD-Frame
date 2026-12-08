"""n110: what the context ACTUALLY is, and what it takes to reach 1M.

The question is not "how many tokens fit in VRAM". This architecture has no KV cache:
across chunks the only carry is the sea state

    M_t = sum_{s<=t} a^(t-s) * (v_s outer k_s)          [slots, ds, ds] per sea block

Two independent ceilings fall out of that one line, and they are both measurable:

  CEILING 1  DECAY.  the weight of an item written t-s steps ago is a^(t-s).
             With the project default a = 0.999, an item 1000 tokens old has weight
             e^-1, and an item 100k tokens old has weight e^-100. The context is not
             1M or even 4k -- it is set by a, not by ds.

  CEILING 2  RANK.   rank(M) <= ds. A matrix of ds rows can hold at most ds
             independent (key,value) associations before they interfere. n5 measured
             this as a hard step at K=ds+1.

Neither is a tuning detail. Both are arithmetic, and both can be checked.
This script measures them instead of asserting them.
"""
import io
import json
import math
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n110_context_ceiling.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def say(*a):
    print(*a, flush=True)


def half_life(a):
    """tokens until an item's weight halves"""
    if a >= 1.0:
        return float("inf")
    return math.log(0.5) / math.log(a)


def part_decay():
    say("== CEILING 1: decay sets the context, not ds ==")
    say("   %-12s %12s %14s %16s" % ("a", "half-life", "weight@1k", "weight@1M"))
    rows = {}
    for a in (0.999, 0.9999, 0.99999, 0.999999, 0.9999999, 1 - 1e-8):
        hl = half_life(a)
        w1k = a ** 1000
        w1m = a ** 1_000_000
        say("   %-12.8f %12s %14.3e %16.3e"
            % (a, ("%.0f tok" % hl) if math.isfinite(hl) else "inf", w1k, w1m))
        rows["%g" % a] = {"half_life_tokens": round(hl, 1) if math.isfinite(hl) else None,
                          "weight_at_1k": w1k, "weight_at_1M": w1m}
    say("\n   project default (oc_mem.DEFAULT_ALPHA) = 0.999")
    say("   -> half-life %.0f tokens; weight at 1M tokens = %.2e"
        % (half_life(0.999), 0.999 ** 1_000_000))
    say("   to survive 1M tokens at 1%% weight you need a >= %.10f"
        % (0.01 ** (1.0 / 1e6)))
    return rows


def build_state(ds, D, a, needle_seed=0, block=200_000, device="cuda"):
    """M = sum_{s<D} a^(D-1-s) v_s k_s^T, computed in blocks so 1M rows never
    all sit in memory at once. Item 0 is the needle; the rest are random fillers."""
    g = torch.Generator(device=device).manual_seed(needle_seed)
    dsx = ds
    # needle
    k0 = torch.zeros(dsx, device=device)
    k0[0] = 1.0
    v0 = torch.zeros(dsx, device=device)
    v0[1] = 1.0
    M = (a ** (D - 1)) * torch.outer(v0, k0)
    s = 1
    while s < D:
        n = min(block, D - s)
        K = torch.randn(n, dsx, device=device, generator=g)
        K = K / K.norm(dim=-1, keepdim=True)
        V = torch.randn(n, dsx, device=device, generator=g)
        V = V / V.norm(dim=-1, keepdim=True)
        # weight for row index s+i is a^(D-1-(s+i))
        expo = (D - 1 - torch.arange(s, s + n, device=device)).float()
        w = torch.pow(torch.tensor(a, device=device), expo)
        M = M + (V * w[:, None]).T @ K
        s += n
    return M, k0, v0, dsx


def part_recall():
    say("\n== does the item survive the stream?  (measured, 20 random negatives) ==")
    say("   write a needle at position 0, stream D filler items, then query the needle key")
    say("   hit = the needle's own value beats 20 random values under cosine\n")
    ds = 64
    device = "cuda"
    dists = [1_000, 10_000, 100_000, 1_000_000]
    out = {}
    for a in (0.999, 0.9999, 0.999999):
        say("   a = %g  (half-life %.0f tok)" % (a, half_life(a)))
        for D in dists:
            hits = 0
            trials = 3
            for t in range(trials):
                M, k0, v0, _ = build_state(ds, D, a, needle_seed=t, device=device)
                vhat = M @ k0
                g = torch.Generator(device=device).manual_seed(1000 + t)
                negs = torch.randn(20, ds, device=device, generator=g)
                negs = negs / negs.norm(dim=-1, keepdim=True)
                cos_pos = torch.nn.functional.cosine_similarity(vhat[None], v0[None])
                cos_neg = torch.nn.functional.cosine_similarity(vhat[None], negs)
                hits += int((cos_pos > cos_neg).all())
            say("      D=%-9d  retrieved %d/%d   " % (D, hits, trials))
            out["%g_D%d" % (a, D)] = {"hits": hits, "trials": trials}
        say("")
    return out


def part_rank(ds_list=(64, 128, 256)):
    say("== CEILING 2: how many associations before interference (rank) ==")
    say("   write K orthonormal keys with random values, read each back by exact match")
    say("   %6s %6s %10s %10s" % ("ds", "K", "rank(M)", "exact"))
    rows = {}
    device = "cuda"
    for ds in ds_list:
        for K in (ds, ds + 1, 2 * ds):
            g = torch.Generator(device=device).manual_seed(7)
            keys = torch.eye(ds, device=device)[:min(K, ds)]
            if K > ds:
                extra = torch.randn(K - ds, ds, device=device, generator=g)
                extra = extra / extra.norm(dim=-1, keepdim=True)
                keys = torch.cat([keys, extra], 0)
            vals = torch.randn(K, ds, device=device, generator=g)
            vals = vals / vals.norm(dim=-1, keepdim=True)
            M = vals.T @ keys
            sv = torch.linalg.svdvals(M)
            rank = int((sv / (sv[0] + 1e-12) > 1e-6).sum())
            # read via Gram closed form and count exact index matches
            G = keys @ keys.T + 1e-6 * torch.eye(K, device=device)
            Vall = (M @ keys.T) @ torch.linalg.inv(G)
            hit = 0
            for i in range(K):
                vhat = M @ keys[i]
                sims = torch.nn.functional.cosine_similarity(vhat[None], Vall.T, dim=1)
                hit += int(int(sims.argmax()) == i)
            say("   %6d %6d %10d %10.3f" % (ds, K, rank, hit / K))
            rows["ds%d_K%d" % (ds, K)] = {"rank": rank, "exact": round(hit / K, 3)}
    return rows


def part_bytes():
    say("\n== the information bound: state bytes vs tokens kept ==")
    say("   one sea block matrix is slots*ds*ds floats; the model has 6 sea blocks")
    say("   %6s %6s %10s %12s %14s" % ("slots", "ds", "state KB", "bits/token@1M", "max exact items"))
    rows = {}
    for slots, ds in ((4, 64), (8, 64), (16, 64), (4, 128), (8, 128), (16, 128),
                      (8, 256), (16, 256)):
        floats = slots * ds * ds * 6
        kb = floats * 4 / 1024
        bits_per_tok = floats * 32 / 1e6          # at 1M tokens
        items = ds * slots * 6                     # ds per block x slots x blocks
        say("   %6d %6d %10.1f %12.2f %14d" % (slots, ds, kb, bits_per_tok, items))
        rows["s%d_d%d" % (slots, ds)] = {"state_KB": round(kb, 1),
                                         "bits_per_token_at_1M": round(bits_per_tok, 2),
                                         "max_exact_items": items}
    say("\n   current config is slots=4 ds=64 -> 384 KB, 3.15 bits/token over 1M tokens")
    say("   1M tokens at 3 bits/token is a hard ceiling on what ANY readout can recover,")
    say("   independent of how clever the read is: 3 bits is roughly 'which of 8 buckets',")
    say("   i.e. topic-level gist, not retrievable text.")
    return rows


def main():
    r = {}
    r["decay"] = part_decay()
    r["recall"] = part_recall()
    r["rank"] = part_rank()
    r["bytes"] = part_bytes()
    json.dump(r, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
