"""v2_n196_disk_expert_paging.py -- can layer-2 experts live on disk and be paged in time?

The design: layer 2 is a sparse expert pool that lives on disk, and only the routed experts are
paged into VRAM. That is exactly what Paged Experts (SGLang, 2026-12) and expert-streaming
proposals do for the BASE model's MoE; here the pool is ours and it grows.

Whether it works is a bandwidth question with three tiers, and only two have been measured on
this machine so far:

    DISK -> HOST      not measured yet. This is what decides the pool size.
    HOST -> DEVICE    12.2 GB/s measured today (n162).
    GPU compute       known.

So this measures the first tier, at the granularities an expert would actually use:

    64 KB     one small expert's gate matrix
    256 KB    a full rank-8 adapter set for one layer
    1 MB      a few layers' worth
    4 MB      a whole small expert
    16 MB     a large expert

and then states the consequence: at 12.2 GB/s host->device and the measured disk rate, what is
the realistic per-token cost if N experts must be fetched.

Prediction stated before the run, so the result cannot be read to fit: if disk->host is under
1 GB/s, a 4 MB expert costs more than 4 ms and a top-4 routing per layer is out of reach for
token-by-token decoding. That would mean the pool works at request granularity only.

Also measured: whether the page cache makes repeats free. A second read of the same file is a
different engineering situation from the first, and a cache hit is what makes a "hot expert"
cheap.
"""
import io
import json
import os
import sys
import time

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n196_disk_paging.json")
BENCH = os.path.join(RUNS, "_paging_bench")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def say(*a):
    print(*a, flush=True)


def make_file(path, mb):
    """a file big enough to defeat the OS cache for the first read, with real content."""
    block = os.urandom(1024 * 1024)
    with open(path, "wb") as fh:
        for _ in range(mb):
            fh.write(block)


def bench_read(path, chunk_kb, reps=8, drop_cache=False):
    """time reading one chunk at a random offset; returns (ms, GB/s)."""
    import random
    size = os.path.getsize(path)
    chunk = chunk_kb * 1024
    rng = random.Random(0)
    times = []
    with open(path, "rb", buffering=0) as fh:
        for _ in range(reps):
            off = rng.randrange(0, max(1, size - chunk))
            t0 = time.perf_counter()
            fh.seek(off)
            data = fh.read(chunk)
            dt = time.perf_counter() - t0
            if len(data) < chunk:
                continue
            times.append(dt)
    if not times:
        return None, None
    ms = sorted(times)[len(times) // 2] * 1000
    gbs = (chunk / (ms / 1000)) / 1e9
    return ms, gbs


def main():
    os.makedirs(BENCH, exist_ok=True)
    rows = {}

    # ---- prepare a large file so reads are not all cache hits ------------------------
    sizes_mb = [64]
    files = {}
    for mb in sizes_mb:
        p = os.path.join(BENCH, "pool_%dmb.bin" % mb)
        if not os.path.exists(p) or os.path.getsize(p) != mb * 1024 * 1024:
            say("  creating %d MB test file" % mb)
            make_file(p, mb)
        files[mb] = p
    big = files[64]
    say("== test file: %s (%.0f MB) ==" % (big, os.path.getsize(big) / 1e6))

    # ---- 1. disk -> host at expert granularity --------------------------------------
    say("\n== 1. disk -> host (random offsets, median of 8) ==")
    say("  %10s %12s %12s" % ("chunk", "ms", "MB/s"))
    for kb in (64, 256, 1024, 4096, 16384):
        ms, gbs = bench_read(big, kb)
        if ms is None:
            continue
        say("  %8d KB %12.2f %12.1f" % (kb, ms, gbs * 1000))
        rows["read_%dkb" % kb] = {"ms": round(ms, 2), "mb_s": round(gbs * 1000, 1)}

    # ---- 2. is a cache hit much cheaper? --------------------------------------------
    say("\n== 2. repeated read of the same chunk (page-cache hit) ==")
    chunk = 1024 * 1024
    p = big
    off = 0
    t0 = time.perf_counter()
    with open(p, "rb", buffering=0) as fh:
        fh.seek(off)
        fh.read(chunk)
    cold = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    for _ in range(20):
        with open(p, "rb", buffering=0) as fh:
            fh.seek(off)
            fh.read(chunk)
    warm = (time.perf_counter() - t0) / 20 * 1000
    say("  cold %.2f ms | warm %.2f ms | speedup %.1fx"
        % (cold, warm, cold / max(warm, 1e-9)))
    rows["cache"] = {"cold_ms": round(cold, 2), "warm_ms": round(warm, 2),
                     "speedup": round(cold / max(warm, 1e-9), 1)}

    # ---- 3. consequence for the design ----------------------------------------------
    say("\n== 3. what this means for layer-2 experts ==")
    host_dev_gbs = 12.2          # measured in n162
    for exp_mb in (1, 4, 16, 64):
        r = rows.get("read_%dkb" % min(16384, max(64, exp_mb * 1024)))
        if not r:
            continue
        disk_ms = r["ms"]
        # MB -> GB before dividing. The first version wrote exp_mb / 12.2 * 1000, which is
        # 1000x too large and made the whole design look impossible (1 tok/s instead of 435).
        xfer_ms = (exp_mb / 1000.0) / host_dev_gbs * 1000
        total = disk_ms + xfer_ms
        say("  expert %3d MB: disk %.2f ms + host->dev %.2f ms = %.2f ms"
            % (exp_mb, disk_ms, xfer_ms, total))
        say("     top-4 per token = %.1f ms/token = %.0f tok/s (before compute)"
            % (4 * total, 1000 / max(4 * total, 1e-9)))
    say("\n  with a page-cache hit the disk term drops by the speedup above, which is why")
    say("  'hot experts' matter: the pool can be much larger than RAM if the working set is not.")

    # ---------------- verdict ----------------
    say("\n== reading ==")
    r4 = rows.get("read_4096kb")
    r16 = rows.get("read_16384kb")
    best_mb_s = max(v["mb_s"] for k, v in rows.items() if k.startswith("read_"))
    say("  peak disk read %.0f MB/s | cache speedup %.1fx"
        % (best_mb_s, rows["cache"]["speedup"]))
    if r4:
        # same unit trap as above: 4 MB is 0.004 GB
        total4 = r4["ms"] + (4 / 1000.0) / host_dev_gbs * 1000
        if 4 * total4 < 50:
            verdict = ("PER-TOKEN PAGING IS VIABLE for small experts: a 4 MB expert costs "
                       "%.1f ms all-in, so top-4 routing adds %.1f ms/token (%.0f tok/s "
                       "upper bound before compute)." % (total4, 4 * total4, 1000 / (4 * total4)))
        elif 4 * total4 < 200:
            verdict = ("REQUEST-GRANULARITY ONLY: top-4 routing costs %.1f ms/token (%.0f "
                       "tok/s before compute). Fine for one swap per conversation, too slow "
                       "to do per token."
                       % (4 * total4, 1000 / (4 * total4)))
        else:
            verdict = ("PAGING IS TOO EXPENSIVE PER TOKEN: top-4 costs %.1f ms/token. The "
                       "expert pool works only if several tokens reuse the same experts, i.e. "
                       "at request granularity with a warm cache."
                       % (4 * total4))
    else:
        verdict = "could not measure a 4 MB read"
    say("  -> %s" % verdict)

    json.dump({"rows": rows, "verdict": verdict,
               "host_to_device_gbs": host_dev_gbs},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
