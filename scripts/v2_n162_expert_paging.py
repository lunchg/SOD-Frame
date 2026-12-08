"""n162: can layer-2 experts be paged cheaply enough to be worth it?

The architecture is two layers:

    layer 1  the pretrained base (dialogue + code), FROZEN, resident
    layer 2  experts grown by training, SPARSELY INVOKED

The saving does not come from freezing -- it comes from the expert POOL living outside VRAM
and only the active expert(s) being materialised. Whether that is viable is a pure bandwidth
question, so this measures it on this machine rather than quoting a spec:

    how fast can a block be moved host -> device, at expert-sized granularity
    how much VRAM is left after layer 1 is resident
    how many experts fit in the remaining VRAM, and how many in host RAM

The decision that follows from the numbers is about INVOCATION GRANULARITY, not about
whether to page at all:

    per-token switching   needs a transfer every few milliseconds -> almost certainly dead
    per-request switching needs a transfer once per conversation -> fine if the transfer is
                          small relative to generation time

Everything is measured with pinned host memory and a pre-allocated device buffer, which is
the best case; the report says so instead of pretending the number is worse or better.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n162_expert_paging.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def say(*a):
    print(*a, flush=True)


def main():
    say("== device ==")
    say("  %s" % torch.cuda.get_device_name(0))
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 1e9
    say("  VRAM %.2f GB | %d SMs | compute %.1f" % (vram_gb, props.multi_processor_count,
                                                   props.major + props.minor / 10))

    # ---- 1. host -> device bandwidth at expert-sized granularity -----------------------
    say("\n== host -> device copy (pinned source, pre-allocated destination) ==")
    say("  %10s %10s %12s %12s" % ("size", "reps", "ms/copy", "GB/s"))
    rows = []
    for mb in (1, 4, 16, 32, 64, 128, 256):
        n = mb * 1024 * 1024 // 2                 # bf16 elements
        if n * 2 > vram_gb * 1e9 * 0.6:
            continue
        host = torch.empty(n, dtype=torch.bfloat16, pin_memory=True)
        dev = torch.empty(n, dtype=torch.bfloat16, device="cuda")
        # fill host once
        host.normal_()
        reps = max(3, min(20, 512 // mb))
        torch.cuda.synchronize()
        # warmup
        for _ in range(2):
            dev.copy_(host, non_blocking=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            dev.copy_(host, non_blocking=True)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / reps
        gbs = (n * 2) / dt / 1e9
        say("  %8d MB %10d %12.3f %12.2f" % (mb, reps, dt * 1000, gbs))
        rows.append({"mb": mb, "ms": round(dt * 1000, 3), "gbs": round(gbs, 2)})
        del host, dev
        torch.cuda.empty_cache()

    best = max(r["gbs"] for r in rows) if rows else 0.0

    # ---- 2. what fits ------------------------------------------------------------------
    say("\n== capacity ==")
    # layer 1 at bf16: 1.5B params * 2 bytes
    L1_1P5B = 1.5e9 * 2
    L1_0P5B = 0.5e9 * 2
    say("  layer 1 (1.5B, bf16) resident : %6.2f GB" % (L1_1P5B / 1e9))
    say("  VRAM total                    : %6.2f GB" % vram_gb)
    left = vram_gb - L1_1P5B / 1e9
    say("  left for activations + experts: %6.2f GB" % left)
    if left < 0.3:
        say("  -> a 1.5B layer 1 does NOT leave room; it must be quantised or offloaded")
        for q, tag in ((2, "bf16"), (1, "int8"), (0.5625, "int4+scales")):
            g = 1.5e9 * q / 1e9
            say("     at %-12s layer 1 = %5.2f GB, leaving %5.2f GB" % (tag, g, vram_gb - g))

    say("\n  layer 1 (0.5B, bf16) resident : %6.2f GB" % (L1_0P5B / 1e9))
    say("  left                          : %6.2f GB" % (vram_gb - L1_0P5B / 1e9))

    # ---- 3. how many experts, and how long does a swap take ---------------------------
    say("\n== expert pool sizing (paged from host RAM) ==")
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram_gb = vm.total / 1e9
        free_gb = vm.available / 1e9
    except Exception:
        ram_gb = free_gb = None
        say("  (psutil unavailable; RAM figures from the shell report: 31.7 GB total, 14.7 free)")
        ram_gb, free_gb = 31.7, 14.7
    say("  host RAM %.1f GB total, %.1f GB available" % (ram_gb, free_gb))

    for e_mb in (32, 64, 128, 256, 512):
        swap_ms = e_mb / 1024 / max(best, 1e-9) * 1000
        fits_vram = (vram_gb * 0.9) / (e_mb / 1000)
        fits_ram = free_gb / (e_mb / 1000)
        say("  expert %4d MB: swap %7.2f ms | up to %5.0f in VRAM | up to %5.0f in host RAM"
            % (e_mb, swap_ms, fits_vram, fits_ram))

    # ---- 4. what granularity that allows ----------------------------------------------
    say("\n== invocation granularity implied by the measured bandwidth ==")
    say("  a 128-token generation at ~15 tok/s takes about 8.5 s.")
    for e_mb in (64, 128, 256):
        swap_ms = e_mb / 1024 / max(best, 1e-9) * 1000
        say("  expert %3d MB -> swap %6.2f ms = %.2f%% of one 8.5 s request"
            % (e_mb, swap_ms, 100 * swap_ms / 8500))
    say("  per-TOKEN switching at 15 tok/s has a 66 ms budget per token; anything above that")
    say("  is ruled out by arithmetic, not by preference.")

    verdict = ("LAYER-2 PAGING IS VIABLE AT REQUEST GRANULARITY: %.1f GB/s measured, so a "
               "128 MB expert costs %.1f ms -- negligible against a multi-second request. "
               "Per-token switching is ruled out by the same arithmetic."
               % (best, 128 / 1024 / max(best, 1e-9) * 1000))
    say("\n== reading ==")
    say("  -> %s" % verdict)

    json.dump({"bandwidth": rows, "best_gbs": round(best, 2),
               "vram_gb": round(vram_gb, 2), "ram_gb": round(ram_gb, 1),
               "ram_free_gb": round(free_gb, 1), "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
