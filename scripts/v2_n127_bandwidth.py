"""n127: where the remaining compute can actually be found, after culling failed.

n126 established that "compute less" is the wrong instinct on this GPU: a blocked causal
matmul that does half the multiply-adds ran 2-5x SLOWER than the full T x T bmm, because
the GPU prefers one large regular dispatch over eight small ones. So the engine culling
analogy does not transfer to the matrix path, and the owner is right that the model needs
its own answer.

What the profile says the step is made of:

    matmul family (bmm + sgemm + mm)     51%   already using tuned sgemm kernels
    elementwise (mul + 2 unnamed)        15%   bandwidth bound
    copies                               5%   bandwidth bound
    reductions                           5%   bandwidth bound
    optimiser                           5%
    everything else                     19%

Half the step is already in library kernels, so the lever is not the matmul. The three
candidates below all attack the bandwidth-bound 20%, and all of them preserve semantics:

  A  Wd CACHING      Wd[s,t,n] = a^(s-t) depends only on (T, n, a). SeaCell rebuilds it
                     every forward, including a [T,T,n] elementwise POWER.
  B  Vout ELIMINATION  the [B,T,n,ds*ds] broadcast exists only to feed one einsum; an
                     einsum with the factors separate is the same math without the tensor.
  C  DTYPE           everything runs fp32. bf16/fp16 halves the bytes moved on all the
                     bandwidth-bound ops. Equivalence must be checked with a tolerance,
                     because this one is NOT bit-exact by construction.

Each is measured for (time, peak memory, output difference). A candidate is only adopted
if it is faster AND its output difference is at the level its dtype implies.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n127_bandwidth.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DEV = "cuda"


def say(*a):
    print(*a, flush=True)


def timed(fn, iters=15, warm=4):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000, torch.cuda.max_memory_allocated() / 1e6


def build(enc, dtype=torch.float32):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=enc, grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda()
    if dtype != torch.float32:
        m = m.to(dtype)
    return m.train(), cfg


# ---------------------------------------------------------------- A: Wd caching
def test_Wd_cache():
    say("== A. Wd is rebuilt every forward and contains a [T,T,n] POWER ==")
    say("   Wd[s,t,n] = a^(s-t) for t<=s. Depends only on (T, n, a). Nothing about the input.")
    say("   %6s %8s %12s %12s %10s %12s"
        % ("T", "n", "rebuild ms", "cached ms", "speedup", "max|diff|"))
    rows = {}
    for T in (128, 256):
        n = 4
        av = torch.ones(n, device=DEV) * 0.999
        idx = torch.arange(T, device=DEV, dtype=torch.float32)

        def rebuild():
            dts = (idx[:, None] - idx[None, :]).clamp(min=0)
            caus = (idx[:, None] >= idx[None, :]).to(torch.float32)
            return (av.view(1, 1, n) ** dts.unsqueeze(-1)) * caus.unsqueeze(-1)

        cached = rebuild()

        def use_cached():
            return cached

        ms_r, mem_r = timed(rebuild)
        ms_c, mem_c = timed(use_cached)
        d = float((rebuild() - use_cached()).abs().max())
        sp = (ms_r / ms_c) if ms_c > 1e-6 else float("inf")
        say("   %6d %8d %12.3f %12.3f %9s %12.2e"
            % (T, n, ms_r, ms_c, ("%.1fx" % sp) if sp != float("inf") else "inf", d))
        rows["T%d" % T] = {"rebuild_ms": round(ms_r, 3), "cached_ms": round(ms_c, 3),
                           "speedup": round(sp, 1) if sp != float("inf") else None,
                           "max_diff": d}
    say("   -> this is a constant tensor recomputed on every step. Caching it is free of")
    say("      semantic risk; the only question is how much of the step it is.")
    return rows


# ---------------------------------------------------------------- B: Vout
def test_Vout():
    say("\n== B. Vout [B,T,n,ds*ds] exists only to feed one einsum ==")
    say("   %6s %10s %12s %12s %10s %12s"
        % ("T", "Vout MB", "materialise", "fused", "speedup", "max|diff|"))
    rows = {}
    for T in (128, 256):
        B, n, ds = 4, 4, 64
        vi = torch.randn(B, T, n, ds, device=DEV)          # slot-weighted content
        k = torch.randn(B, T, ds, device=DEV)
        Wd = torch.rand(T, T, n, device=DEV)

        def materialise():
            Vout = (vi.unsqueeze(-1) * k.unsqueeze(2).unsqueeze(-2)).reshape(B, T, n, -1)
            return torch.einsum("stn,btne->bsne", Wd, Vout)

        def fused():
            # same math, factors kept separate:
            #   out[b,s,n,d,e] = sum_t Wd[s,t,n] * vi[b,t,n,d] * k[b,t,e]
            # flattened back to [B,T,n,ds*ds] exactly like Vout
            t1 = torch.einsum("stn,btnd->bsnd", Wd, vi)      # [B,T,n,ds]
            return torch.einsum("bsnd,bte->bsnde", t1, k).reshape(B, T, n, -1)

        r = materialise()
        o = fused()
        d = float((r - o).abs().max())
        ms_m, mem_m = timed(materialise, iters=8)
        ms_f, mem_f = timed(fused, iters=8)
        vout_mb = B * T * n * ds * ds * 4 / 1e6
        say("   %6d %10.1f %12.3f %12.3f %9.2fx %12.2e"
            % (T, vout_mb, ms_m, ms_f, ms_m / ms_f, d))
        rows["T%d" % T] = {"vout_MB": round(vout_mb, 1), "materialise_ms": round(ms_m, 3),
                           "fused_ms": round(ms_f, 3), "speedup": round(ms_m / ms_f, 2),
                           "max_diff": d, "peak_materialise_MB": round(mem_m, 1),
                           "peak_fused_MB": round(mem_f, 1)}
    say("   NOTE: this is the exact tensor the source comments already flagged as 64 MB at")
    say("   the large config (P2.12). At T=128 it is %.0f MB." % (4 * 128 * 4 * 4096 * 4 / 1e6))
    return rows


# ---------------------------------------------------------------- C: dtype
def test_dtype(enc):
    say("\n== C. dtype: everything is fp32, all bandwidth-bound ops pay double ==")
    say("   %8s %10s %12s %10s %14s"
        % ("dtype", "ms/step", "peak MB", "tok/s", "loss delta"))
    T, B2 = 128, 8
    x = torch.randint(0, enc, (B2, T), device=DEV)
    y = torch.randint(0, enc, (B2, T), device=DEV)
    ce = torch.nn.CrossEntropyLoss()
    rows = {}
    ref_loss = None
    for dt in (torch.float32, torch.bfloat16):
        m, cfg = build(enc, dt)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, foreach=False)

        def step():
            lg, _ = m(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            return loss

        try:
            for _ in range(3):
                l = step()
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(6):
                l = step()
            torch.cuda.synchronize()
            ms = (time.time() - t0) / 6 * 1000
            peak = torch.cuda.max_memory_allocated() / 1e6
            lv = float(l.detach())
            if ref_loss is None:
                ref_loss = lv
            say("   %8s %10.1f %12.1f %10.0f %14.4f"
                % (str(dt).replace("torch.", ""), ms, peak,
                   T * B2 / (ms / 1000), abs(lv - ref_loss)))
            rows[str(dt).replace("torch.", "")] = {
                "ms": round(ms, 1), "peak_MB": round(peak, 1),
                "tok_s": round(T * B2 / (ms / 1000), 0), "loss": round(lv, 4)}
            del m, opt
            torch.cuda.empty_cache()
        except Exception as e:
            say("   %8s %10s %12s %10s %14s"
                % (str(dt).replace("torch.", ""), "-", "-", "-", str(e).split("\n")[0][:30]))
            rows[str(dt).replace("torch.", "")] = {"error": str(e).split("\n")[0][:60]}
            torch.cuda.empty_cache()
    say("   NOTE: bf16 is NOT bit-exact by construction. The comparison that matters is")
    say("   whether it trains at the same loss trajectory, which needs more steps than")
    say("   this, so treat the loss delta here as a smoke test only.")
    return rows


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    r = {"Wd_cache": test_Wd_cache(),
         "Vout_fusion": test_Vout(),
         "dtype": test_dtype(len(enc))}
    json.dump(r, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
