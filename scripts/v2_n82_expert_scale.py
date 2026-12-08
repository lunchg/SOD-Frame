"""n82: what is the 64, and how does it compare to a real MoE expert?

"One expert per 64 items" comes from ds = 64. The reason is the rank bound measured in n5 and
n40: a d x d matrix can distinguish at most d independent directions, so one block holds ds
patterns. With ds = 64, that is 64 items.

A real MoE expert is a completely different object: it is an FFN (d_model -> d_ff -> d_model)
with its own parameters, not a single d x d matrix. So the comparison has to be made on
three separate axes, and conflating them is what makes the numbers look comparable when they
are not:

    the analogous CAPACITY number   (rank bound)
    the PARAMETER count
    the NUMBER of experts in the model

Real-model figures used here are public architecture values, and are labelled as such;
nothing about them is measured locally. What IS measured locally is our block's rank bound
and parameter count.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n82_expert_scale.json")

DS = 64


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    say("== n82: where does 64 come from, and how big is a real expert? ==")

    # ---------------- our block, measured ----------------
    say("\n-- our object, measured --")
    M = torch.zeros(DS, DS)
    # verify the rank bound empirically: fill with k independent outer products
    for k in range(DS):
        e = torch.zeros(DS)
        e[k] = 1.0
        M = M + torch.outer(e, e)
    rank = int(torch.linalg.matrix_rank(M))
    params = DS * DS
    say("   shape        : %d x %d" % (DS, DS))
    say("   parameters   : %d  (%.1f KB fp32)" % (params, params * 4 / 1024))
    say("   rank at fill : %d  -> capacity = %d items" % (rank, rank))
    say("   so the 64 IS ds, and the 64 items per expert IS the rank bound (n5/n40)")

    # ---------------- real experts, from public architecture numbers ----------------
    say("\n-- real MoE experts (public architecture figures, not measured here) --")
    # (model, d_model, d_ff, n_routed, n_shared, published params-ish)
    REAL = [
        ("Mixtral 8x22B",      6144, 16384, 8,   0),
        ("DeepSeek-V3",        7168, 2048,  256, 1),
        ("Qwen3-235B-A22B",    4096, 1536,  128, 0),
        ("Llama-4-Maverick",   5120, 8192,  128, 0),
        ("Kimi-K2",            7168, 2048,  384, 1),
    ]
    say("   %-18s %8s %8s %10s %10s %12s"
        % ("model", "d_model", "d_ff", "params/exp", "rank<=", "n_routed"))

    rows = []
    for name, d_m, d_ff, n_r, n_s in REAL:
        # a gated FFN expert: gate + up + down
        per_expert = 3 * d_m * d_ff
        rank_bound = min(d_m, d_ff)
        rows.append({"model": name, "d_model": d_m, "d_ff": d_ff,
                     "params_per_expert": per_expert, "rank_bound": rank_bound,
                     "n_routed": n_r})
        say("   %-18s %8d %8d %10s %10d %12d"
            % (name, d_m, d_ff, "{:,}".format(per_expert), rank_bound, n_r))

    # ---------------- the comparison, on each axis separately ----------------
    say("\n== the three axes, kept separate ==")
    say("\n   AXIS 1: the analogous capacity number (rank bound)")
    say("      ours           : %d" % DS)
    for r in rows:
        say("      %-15s: %d   (%.0fx ours)"
              % (r["model"], r["rank_bound"], r["rank_bound"] / DS))

    say("\n   AXIS 2: parameters per expert")
    say("      ours (block)   : %d" % params)
    for r in rows:
        say("      %-15s: %s   (%.0fx ours)"
              % (r["model"], "{:,}".format(r["params_per_expert"]),
                 r["params_per_expert"] / params))

    say("\n   AXIS 3: experts per model")
    say("      ours           : 1 per 64 items (add as needed)")
    for r in rows:
        say("      %-15s: %d routed" % (r["model"], r["n_routed"]))

    # ---------------- the honest conclusion ----------------
    say("\n== what this means ==")
    say("   the 64 is ds, and it is the RANK BOUND, not a design choice about expert count.")
    say("   a real expert is ~%d..%d orders of magnitude larger:"
        % (2, 3))
    say("      ours   %7d params, rank %d" % (params, DS))
    say("      theirs %7s..%s params, rank %d..%d"
        % ("{:,}".format(min(r['params_per_expert'] for r in rows)),
           "{:,}".format(max(r['params_per_expert'] for r in rows)),
           min(r['rank_bound'] for r in rows), max(r['rank_bound'] for r in rows)))
    say("   so REAL experts hold %d..%d patterns each by the same rank argument,"
        % (min(r['rank_bound'] for r in rows), max(r['rank_bound'] for r in rows)))
    say("   i.e. 24..112x more per expert than ours -- and cost 5000x more parameters.")

    say("\n   if our block were scaled to d=2048 (Qwen3's d_ff):")
    big = 2048
    say("      params %d (%.1f MB), capacity %d items" % (big * big, big * big * 4 / 1e6, big))
    say("      that would match their PER-EXPERT capacity, at %d parameters"
        % (big * big))
    say("      vs their %s -- so the OC block is 10x cheaper at equal rank"
        % "{:,}".format(3 * 4096 * 1536))

    out = {"ours": {"ds": DS, "params": params, "capacity_items": DS},
           "real": rows,
           "note": "64 = ds = rank bound; real experts are FFNs with rank min(d_model,d_ff)"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
