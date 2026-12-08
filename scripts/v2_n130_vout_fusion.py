"""n130: Vout fusion, done correctly this time.

n127's attempt was wrong and the error is worth recording so it is not repeated. The
source (sod_layer.py:717) is

    Mt = torch.einsum("stn,btne->bsne", Wd, Vout)

with Vout built at :700 as

    Vout[b,t,n,(d*ds + e)] = vi[b,t,n,d] * k[b,t,e]

so the flat index `e` of the einsum is the pair (d,e) of that outer product, and the
definition of Mt is

    Mt[b,s,n,d,e] = sum_t Wd[s,t,n] * vi[b,t,n,d] * k[b,t,e]

n127 wrote `einsum("btnd,bte->btne", ...)` after an `einsum("stn,btnd->bsnd")`, which
collapses s and t the wrong way round: the second einsum paired the output index with
t instead of keeping t summed. Result: max|diff| ~ 900, i.e. a different computation.

Done correctly there are two einsums that never build the [B,T,n,ds*ds] tensor:

    t1[b,t,n,d] = sum_s Wd[s,t,n] * vi[b,s,n,d]        (over the READ axis s)
    Mt[b,s,n,d,e] = sum_t Wd[s,t,n] * t1[b,t,n,d] * k[b,t,e]

which still needs both factors, so a single fused contraction is the honest form:

    Mt = einsum("stn,bsnd,bte->bsnde", Wd, vi, k)

This script checks that against materialised Vout and times both.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n130_vout_fusion.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
DEV = "cuda"


def say(*a):
    print(*a, flush=True)


def reference(vi, k, Wd, B, T, n, ds):
    Vout = (vi.unsqueeze(-1) * k.unsqueeze(2).unsqueeze(-2)).reshape(B, T, n, -1)
    Mt = torch.einsum("stn,btne->bsne", Wd, Vout)
    return Mt.reshape(B, T, n, ds, ds)


def fused_direct(vi, k, Wd, B, T, n, ds):
    """one contraction, no [B,T,n,ds*ds] tensor"""
    return torch.einsum("stn,bsnd,bte->bsnde", Wd, vi, k)


def fused_two_stage(vi, k, Wd, B, T, n, ds):
    """two contractions: first over the WRITE axis t against k, then over read axis s"""
    t1 = torch.einsum("bte,btnd->btnde", k, vi)            # [B,T,n,ds,ds]
    return torch.einsum("stn,btnde->bsnde", Wd, t1)


def timed(fn, iters=8, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000, torch.cuda.max_memory_allocated() / 1e6


def main():
    say("== Vout fusion: equivalence first, speed second ==")
    say("   %5s %4s %10s %12s %12s %12s %12s"
        % ("T", "B", "Vout MB", "ref ms", "direct ms", "2stage ms", "max|diff|"))
    rows = {}
    for T in (128, 256, 512):
        for B in (2, 4):
            n, ds = 4, 64
            vi = torch.randn(B, T, n, ds, device=DEV)
            k = torch.randn(B, T, ds, device=DEV)
            Wd = torch.rand(T, T, n, device=DEV) * 0.999

            r = reference(vi, k, Wd, B, T, n, ds)
            d1 = fused_direct(vi, k, Wd, B, T, n, ds)
            d2 = fused_two_stage(vi, k, Wd, B, T, n, ds)

            e1 = float((r - d1).abs().max())
            e2 = float((r - d2).abs().max())

            ms_r, mem_r = timed(lambda: reference(vi, k, Wd, B, T, n, ds))
            ms_d, mem_d = timed(lambda: fused_direct(vi, k, Wd, B, T, n, ds), iters=4)
            ms_2, mem_2 = timed(lambda: fused_two_stage(vi, k, Wd, B, T, n, ds), iters=4)

            vout_mb = B * T * n * ds * ds * 4 / 1e6
            say("   %5d %4d %10.1f %12.3f %12.3f %12.3f %12.2e"
                % (T, B, vout_mb, ms_r, ms_d, ms_2, min(e1, e2)))
            rows["T%d_B%d" % (T, B)] = {
                "vout_MB": round(vout_mb, 1),
                "ref_ms": round(ms_r, 3), "direct_ms": round(ms_d, 3),
                "two_stage_ms": round(ms_2, 3),
                "diff_direct": e1, "diff_two_stage": e2,
                "peak_ref_MB": round(mem_r, 1), "peak_direct_MB": round(mem_d, 1),
                "peak_two_stage_MB": round(mem_2, 1)}
            del vi, k, Wd, r, d1, d2
            torch.cuda.empty_cache()

    say("\n== reading ==")
    ok_direct = all(v["diff_direct"] < 1e-3 for v in rows.values())
    ok_two = all(v["diff_two_stage"] < 1e-3 for v in rows.values())
    say("   direct 3-factor einsum equivalence: %s" % ("PASS" if ok_direct else "FAIL"))
    say("   two-stage equivalence:              %s" % ("PASS" if ok_two else "FAIL"))

    best = min(rows.items(), key=lambda kv: kv[1]["ref_ms"] / max(1e-9, kv[1]["direct_ms"]))
    sp_direct = sum(v["ref_ms"] / v["direct_ms"] for v in rows.values()) / len(rows)
    sp_two = sum(v["ref_ms"] / v["two_stage_ms"] for v in rows.values()) / len(rows)
    say("   mean speedup: direct %.2fx, two-stage %.2fx" % (sp_direct, sp_two))
    say("   peak memory: ref vs direct at the largest cell: %.0f MB -> %.0f MB"
        % (rows["T512_B4"]["peak_ref_MB"], rows["T512_B4"]["peak_direct_MB"]))

    if ok_direct and sp_direct > 1.1:
        verdict = ("ADOPT direct -- equivalent (diff < 1e-3) and %.2fx faster, and the "
                   "[B,T,n,ds*ds] tensor is never built." % sp_direct)
    elif ok_direct:
        verdict = ("EQUIVALENT BUT NOT FASTER -- %.2fx. The tensor elimination helps memory "
                   "(%.0f -> %.0f MB) but not time." %
                   (sp_direct, rows["T512_B4"]["peak_ref_MB"],
                    rows["T512_B4"]["peak_direct_MB"]))
    else:
        verdict = "STILL WRONG -- equivalence fails, do not adopt."
    say("   -> %s" % verdict)

    json.dump({"rows": rows, "direct_ok": ok_direct, "two_stage_ok": ok_two,
               "speedup_direct": round(sp_direct, 2),
               "speedup_two_stage": round(sp_two, 2), "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
