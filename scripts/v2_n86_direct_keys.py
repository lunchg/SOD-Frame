"""n86: direct index keys -- the only encoding that measured 1.000, scaled up.

n85 found the real failure mode: the lexical key collided, because 8,618 tokens were folded
into 256 dims (mean cosine 0.555, exact recall 4/198). The encoding that worked in n18 was a
one-hot / direct index key, which cannot collide as long as the item count fits in ds.

So the question is whether that survives at larger ds and larger item counts, and what it
costs. Measured for ds in {256, 512, 1024, 2048, 4096}:

    exact recall at full capacity      K = ds items
    exact recall beyond capacity       K = 2*ds items (n5 says this should collapse)
    state size in MB
    read latency
    the collision rate when the item index wraps (what happens past ds)

The wrap case matters: with direct index keys, item i uses e_{i mod ds}, so item ds+1 shares
a key with item 1. That is not a numerical problem, it is a structural one -- and it is the
real limit on how many items one block holds.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n86_direct_keys.json")


def say(*a):
    print(*a, flush=True)


def exact_recall(M, K, dtype=torch.float32):
    K = K.to(dtype)
    M = M.to(dtype)
    G = K @ K.T + 1e-6 * torch.eye(K.shape[0], dtype=dtype)
    Vall = (M @ K.T) @ torch.linalg.inv(G)
    ok = 0
    for i in range(K.shape[0]):
        sims = torch.nn.functional.cosine_similarity(
            (M @ K[i]).unsqueeze(0), Vall.T, dim=1)
        ok += (int(sims.argmax()) == i)
    return ok


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n86: direct index keys at scale ==")

    rows = []
    say("\n-- at full capacity (K = ds) --")
    say("   %-6s %-12s %-10s %12s %10s"
        % ("ds", "exact (f32)", "f64", "state MB", "read ms"))
    for ds in (256, 512, 1024, 2048, 4096):
        K = torch.eye(ds)
        V = torch.eye(ds)
        M = V.T @ K
        t0 = time.time()
        ok32 = exact_recall(M, K, torch.float32)
        dt = (time.time() - t0) / ds * 1e3
        ok64 = exact_recall(M, K, torch.float64)
        mb = ds * ds * 4 / 1e6
        rows.append({"ds": ds, "mode": "full", "f32": f"{ok32}/{ds}",
                     "f64": f"{ok64}/{ds}", "state_MB": round(mb, 2),
                     "read_ms": round(dt, 4)})
        say("   %-6d %-12s %-10s %12.2f %10.4f"
            % (ds, "%d/%d" % (ok32, ds), "%d/%d" % (ok64, ds), mb, dt))

    say("\n-- beyond capacity (K = 2*ds), which is what a wrap looks like --")
    say("   %-6s %-12s %-12s" % ("ds", "K=1.5*ds", "K=2*ds"))
    for ds in (256, 1024):
        line = []
        for mult in (1.5, 2.0):
            K_items = int(mult * ds)
            idx = torch.arange(K_items) % ds          # the wrap happens here
            K = torch.eye(ds)[idx]
            V = torch.eye(ds)[torch.arange(K_items) % ds]
            M = V.T @ K
            ok = exact_recall(M, K, torch.float32)
            line.append("%d/%d" % (ok, K_items))
        say("   %-6d %-12s %-12s" % (ds, line[0], line[1]))
        rows.append({"ds": ds, "mode": "over", "k1.5": line[0], "k2": line[1]})

    # ---- the structural point ----
    say("\n== the structural limit, stated plainly ==")
    say("   with direct index keys, item i uses e_{i mod ds}.")
    say("   so item ds+1 and item 1 share a key BY CONSTRUCTION -- not a numeric error.")
    say("   that is why n5 measured 'capacity = ds' as a STEP, not a slope.")
    say("   and it is why growth means MORE BLOCKS, never more items per block.")

    # ---- the read cost at scale ----
    say("\n== cost of a larger block ==")
    for ds in (256, 1024, 4096):
        say("   ds=%-5d state %6.2f MB   matvec %8d flops   gram inverse O(ds^3) = %s"
            % (ds, ds * ds * 4 / 1e6, ds * ds, "{:,}".format(ds ** 3)))
    say("   the Gram inverse is the expensive part: ds^3.")
    say("   ds=4096 -> %.1f GFLOP per read if the inverse is recomputed each time."
        % (4096 ** 3 / 1e9))
    say("   -> cache the inverse, or use direct keys where G = I and no inverse is needed.")

    out = {"rows": rows,
           "note": "direct keys cannot collide below ds; past ds they collide by "
                   "construction, so capacity is ds and growth means more blocks"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
