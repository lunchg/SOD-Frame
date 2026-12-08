"""n109: clean throughput + VRAM measurement, warmup excluded.

n108's table mixed warmup into the timing (T=64 B=1 reported 264 ms, slower than B=4)
and some rows reported peak allocations ABOVE the 4096 MiB card. That is not a bug in
torch: on Windows WDDM the allocator can back GPU allocations with shared system RAM,
so exceeding dedicated VRAM does NOT raise OOM -- it silently falls back and runs
10-100x slower. So "fits in VRAM" must be read from the peak number against 4096, and
the slow rows are the spill rows.

This probes the configs that matter for pretraining and reports TOKENS/SECOND, which is
the number a pretraining budget is actually made of.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n109_throughput_clean.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

VRAM_LIMIT = 4096.0


def say(*a):
    print(*a, flush=True)


def build(vocab):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=vocab, grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    return SL.SODModel(cfg).cuda()


def measure(T, B, warmup=3, iters=6):
    import oc_enc
    enc = oc_enc.OCEncoder()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build(len(enc)).train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
    ce = torch.nn.CrossEntropyLoss()
    x = torch.randint(0, len(enc), (B, T), device="cuda")
    y = torch.randint(0, len(enc), (B, T), device="cuda")

    def one():
        lg, _ = model(x, None, state_in=None, return_state=True)
        loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    try:
        for _ in range(warmup):
            one()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(iters):
            one()
        torch.cuda.synchronize()
        ms = (time.time() - t0) / iters * 1000
        peak = torch.cuda.max_memory_allocated() / 1e6
        tok_s = (T * B) / (ms / 1000.0)
        res = {"T": T, "B": B, "peak_MB": round(peak, 1), "ms_step": round(ms, 1),
               "tok_per_s": round(tok_s, 0), "espilled": peak > VRAM_LIMIT}
        del model, opt, x, y, one
        torch.cuda.empty_cache()
        return res
    except RuntimeError as e:
        torch.cuda.empty_cache()
        return {"T": T, "B": B, "error": str(e).split("\n")[0][:80]}


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    free, total = torch.cuda.mem_get_info()
    say("dedicated card %.0f MiB, free now %.0f MiB"
        % (total / 2**20, free / 2**20))
    say("\nwarmup 3 steps + 6 timed steps per cell\n")
    say("   %5s %3s %10s %9s %10s %s"
        % ("T", "B", "peak MB", "ms/step", "tok/s", "verdict"))

    rows = []
    cells = [(64, 8), (64, 16), (128, 4), (128, 8), (256, 2), (256, 4),
             (256, 8), (512, 1), (512, 2), (1024, 1)]
    for T, B in cells:
        r = measure(T, B)
        rows.append(r)
        if "error" in r:
            say("   %5d %3d %10s %9s %10s %s" % (T, B, "-", "-", "-", "OOM " + r["error"]))
        else:
            v = "SPILL (worse than VRAM)" if r["espilled"] else "fits"
            say("   %5d %3d %10.1f %9.1f %10.0f %s"
                % (T, B, r["peak_MB"], r["ms_step"], r["tok_per_s"], v))

    ok = [r for r in rows if "error" not in r and not r["espilled"]]
    if ok:
        best = max(ok, key=lambda r: r["tok_per_s"])
        say("\n   best config that FITS: T=%d B=%d -> %.0f tok/s at %.0f MB"
            % (best["T"], best["B"], best["tok_per_s"], best["peak_MB"]))
        say("   330M-token corpus (char-level, 3.34 GB) at that rate:")
        sec = 330e6 / best["tok_per_s"]
        say("      one epoch = %.1f hours" % (sec / 3600))
        say("      17 days         = %.1f epochs" % (17 * 24 * 3600 / sec))
    json.dump({"card_MiB": round(total / 2**20, 0), "rows": rows,
               "best_fitting": best if ok else None},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
