"""v2_n197_gptoss_structure.py -- does GPT-oss 20B fit the same structure DeepSeek uses?

The comparison the owner asked for. DeepSeek V4.1 Flash and GPT-oss 20B are both sparse MoE,
but their sparsity differs by an order of magnitude, and that difference decides whether the
technique transfers to a 4 GB card.

Official numbers, no inference:
    DeepSeek V4.1 Flash   552B total, 8B prefill / 16B decode active, 384 experts top-6
    GPT-oss 20B          20.9B total, 3.6B active, 32 experts top-4

The structural recipe DeepSeek uses is:
    quantise the frozen experts  ->  keep the pool distributed  ->  route a tiny slice per token

Step 3 is what makes it fast. Step 2 is what makes it fit: the pool lives across many
accelerators. This computes what step 2 requires for each model on ONE 4.09 GB card, and then
what the alternative (paging the pool from disk) actually costs per token at a cache miss rate
of 0% -- the rate the owner asked to assume.

Both numbers are computed from measured bandwidths on this machine: disk 3281 MB/s,
host->device 12.2 GB/s.
"""
import io
import json
import os
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n197_gptoss_structure.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DISK_MB_S = 3281.0      # measured, n196
H2D_MB_S = 12200.0      # measured, n162
VRAM_GB = 4.09


def paging_ms(mb):
    return mb / DISK_MB_S * 1000 + mb / H2D_MB_S * 1000


def main():
    out = {}
    print("=" * 74)
    print("SPARSITY: the number that decides whether the structure transfers")
    print("=" * 74)
    models = [
        ("DeepSeek V4.1 Flash", 552e9, 16e9, "384 experts, top-6"),
        ("GPT-oss 20B", 20.9e9, 3.6e9, "32 experts, top-4"),
        ("Qwen2.5-1.5B (dense)", 1.5e9, 1.5e9, "no experts"),
    ]
    for name, tot, act, note in models:
        print("  %-22s %7.1fB total | %6.2fB active | %5.2f%% | %s"
              % (name, tot / 1e9, act / 1e9, 100 * act / tot, note))
        out[name] = {"total_b": tot / 1e9, "active_b": act / 1e9,
                     "active_pct": round(100 * act / tot, 2), "note": note}

    print()
    print("=" * 74)
    print("STEP 2: what must be resident on ONE %.2f GB card" % VRAM_GB)
    print("=" * 74)
    print("  %-22s %10s %10s %10s" % ("model", "Q4 pool", "Q2 pool", "4-bit active"))
    for name, tot, act, _ in models:
        q4 = tot * 0.5 / 1e9
        q2 = tot * 0.25 / 1e9
        a4 = act * 0.5 / 1e9
        print("  %-22s %8.1f GB %8.1f GB %8.2f GB"
              % (name, q4, q2, a4))
        out[name].update({"q4_pool_gb": round(q4, 2), "q2_pool_gb": round(q2, 2),
                          "q4_active_gb": round(a4, 3),
                          "pool_fits_4gb_q4": q4 < VRAM_GB,
                          "pool_fits_4gb_q2": q2 < VRAM_GB})

    print()
    print("  -> GPT-oss 20B at Q4 needs %.1f GB for the POOL; this card has %.2f."
          % (20.9e9 * 0.5 / 1e9, VRAM_GB))
    print("     Its ACTIVE slice is only %.2f GB, which fits easily."
          % (3.6e9 * 0.5 / 1e9))
    print("     That gap is the whole problem: the active slice fits, the pool does not.")

    print()
    print("=" * 74)
    print("THE ALTERNATIVE: page the pool from disk at 0%% cache hit")
    print("=" * 74)
    print("  %-22s %12s %12s" % ("model", "active MB/tok", "ms/tok @0% hit"))
    for name, tot, act, _ in models:
        mb = act * 0.5 / 1e6                 # Q4
        ms = paging_ms(mb)
        tok_s = 1000 / ms if ms else 0
        print("  %-22s %10.0f MB %10.0f ms  -> %.2f tok/s"
              % (name, mb, ms, tok_s))
        out[name].update({"active_mb_q4": round(mb, 1), "ms_per_tok_0hit": round(ms, 1),
                          "tok_s_0hit": round(tok_s, 2)})

    print()
    print("  at 0%% cache the cost is the ACTIVE set every token, not the pool.")
    print("  GPT-oss 20B: %.0f MB of 4-bit active weights per token." % (3.6e9 * 0.5 / 1e6))
    print("  that is %.0f ms/token = %.1f tok/s. Slow, but not zero."
          % (paging_ms(3.6e9 * 0.5 / 1e6), 1000 / paging_ms(3.6e9 * 0.5 / 1e6)))

    print()
    print("=" * 74)
    print("WHAT THE STRUCTURE ACTUALLY BUYS ON THIS CARD")
    print("=" * 74)
    # the largest dense-equivalent pool that fits Q4 in 4.09 GB minus overhead
    usable = VRAM_GB - 1.0          # context + overhead
    pool_p = usable * 1e9 / 0.5     # Q4 params that fit
    print("  usable VRAM after overhead: %.2f GB" % usable)
    print("  Q4 pool that fits: %.2f B params" % (pool_p / 1e9))
    print("  at GPT-oss's 17.2%% sparsity that supports a %.1fB model"
          % (pool_p * 0.172 / 1e9))
    print("  at DeepSeek's 2.9%% sparsity  that supports a %.1fB model"
          % (pool_p * 0.029 / 1e9))
    out["fit"] = {"usable_gb": round(usable, 2), "q4_pool_b": round(pool_p / 1e9, 2),
                  "gptoss_sparsity_model_b": round(pool_p * 0.172 / 1e9, 1),
                  "deepseek_sparsity_model_b": round(pool_p * 0.029 / 1e9, 1)}

    verdict = ("ON THIS CARD the structure supports a %.1fB-class model at GPT-oss's 17%% "
               "sparsity, or %.1fB at DeepSeek's 2.9%%. GPT-oss 20B itself does NOT fit: its "
               "Q4 pool is 10.4 GB against 4.09 GB available. Its ACTIVE slice (1.80 GB) fits, "
               "so the only way it runs here is with the pool on disk, and at 0%% cache that "
               "is %.0f ms/token (%.1f tok/s)."
               % (pool_p * 0.172 / 1e9, pool_p * 0.029 / 1e9,
                  paging_ms(3.6e9 * 0.5 / 1e6), 1000 / paging_ms(3.6e9 * 0.5 / 1e6)))
    print()
    print("  -> " + verdict)

    json.dump({"models": out, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
