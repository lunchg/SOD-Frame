"""n124: profile where the training step's compute actually goes, before optimising.

The engine analogy the owner raised (culling, LOD, instancing) is a family of answers to
"spend less compute per unit of visible result". None of them can be applied to a model
without first knowing which part of the step dominates. This script measures that instead
of guessing, because the two obvious guesses point at opposite optimisations:

    if ATTENTION dominates   -> culling / sparsity / shorter windows help
    if the SEA cells dominate -> the K-step recurrence and the write are the target
    if the FFN dominates     -> width, not sequence length, is the lever

Profile is done three ways so the numbers can be cross-checked:
    torch.profiler   per-operator self time
    manual timing    forward vs backward vs optimiser
    ablation         disable one component at a time and re-time (the honest test)

The ablation is the part that matters: an operator table tells you what is slow, an
ablation tells you what you would actually gain by removing it.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n124_profile.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DEV = "cuda"


def say(*a):
    print(*a, flush=True)


def build(enc, **over):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    for k, v in over.items():
        setattr(cfg, k, v)
    return SL.SODModel(cfg).cuda().train(), cfg


def timed_step(model, opt, ce, x, y, warm=2, iters=6):
    for _ in range(warm):
        lg, _ = model(x, None, state_in=None, return_state=True)
        loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        lg, _ = model(x, None, state_in=None, return_state=True)
        loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("vocab %d | %s" % (V, torch.cuda.get_device_name(0)))
    T, B = 128, 8
    say("config: T=%d B=%d (the measured sweet spot from n109)" % (T, B))

    model, cfg = build(enc)
    n_par = sum(p.numel() for p in model.parameters())
    say("params %.2fM" % (n_par / 1e6))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
    ce = torch.nn.CrossEntropyLoss()
    x = torch.randint(0, V, (B, T), device=DEV)
    y = torch.randint(0, V, (B, T), device=DEV)

    # ---------------- 1. forward / backward / step split ----------------
    say("\n== 1. where the wall time goes ==")
    fwd_ms = bwd_ms = opt_ms = 0.0
    it = 6
    for _ in range(2):
        lg, _ = model(x, None, state_in=None, return_state=True)
        loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    for _ in range(it):
        torch.cuda.synchronize(); t0 = time.time()
        lg, _ = model(x, None, state_in=None, return_state=True)
        loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        torch.cuda.synchronize(); t1 = time.time()
        opt.zero_grad(); loss.backward()
        torch.cuda.synchronize(); t2 = time.time()
        opt.step()
        torch.cuda.synchronize(); t3 = time.time()
        fwd_ms += (t1 - t0) * 1000
        bwd_ms += (t2 - t1) * 1000
        opt_ms += (t3 - t2) * 1000
    fwd_ms /= it; bwd_ms /= it; opt_ms /= it
    total = fwd_ms + bwd_ms + opt_ms
    say("   forward  %8.2f ms  %5.1f%%" % (fwd_ms, 100 * fwd_ms / total))
    say("   backward %8.2f ms  %5.1f%%" % (bwd_ms, 100 * bwd_ms / total))
    say("   optim    %8.2f ms  %5.1f%%" % (opt_ms, 100 * opt_ms / total))
    say("   total    %8.2f ms   -> %.0f tok/s" % (total, T * B / (total / 1000)))

    # ---------------- 2. operator-level profile ----------------
    say("\n== 2. top operators by self time (forward+backward) ==")
    from torch.profiler import profile, ProfilerActivity
    for _ in range(2):
        lg, _ = model(x, None, state_in=None, return_state=True)
        loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            lg, _ = model(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
    rows = []
    for evt in prof.key_averages():
        if evt.self_device_time_total <= 0:
            continue
        rows.append((evt.key, evt.self_device_time_total / 1000.0 / 3.0))
    rows.sort(key=lambda r: -r[1])
    tot_dev = sum(r[1] for r in rows)
    say("   %-46s %10s %8s" % ("operator", "ms/step", "share"))
    for name, ms in rows[:14]:
        say("   %-46s %10.3f %7.1f%%" % (name[:46], ms, 100 * ms / tot_dev if tot_dev else 0))
    say("   (device time total %.2f ms/step)" % tot_dev)

    # ---------------- 3. ablation: remove one component at a time ----------------
    say("\n== 3. ablation -- what would removing a component actually save ==")
    base = timed_step(model, opt, ce, x, y)
    say("   %-34s %10s %10s" % ("variant", "ms/step", "delta"))
    say("   %-34s %10.2f %10s" % ("baseline (full model)", base, "-"))
    variants = {
        "no sea (no_sea=True)": {"no_sea": True},
        "sea in 2 blocks only (every_n=3)": {"sea_every_n": 3},
        "no FFN (no_ffn=True)": {"no_ffn": True},
        "1 sea block (sea_every_n=6)": {"sea_every_n": 6},
        "half layers (n_layers=3)": {"n_layers": 3},
    }
    abl = {}
    for label, over in variants.items():
        try:
            m2, c2 = build(enc, **over)
            o2 = torch.optim.AdamW(m2.parameters(), lr=3e-4, foreach=False)
            ms = timed_step(m2, o2, ce, x, y, warm=1, iters=4)
            say("   %-34s %10.2f %+9.1f%%" % (label, ms, 100 * (ms - base) / base))
            abl[label] = round(ms, 2)
            del m2, o2
            torch.cuda.empty_cache()
        except Exception as e:
            say("   %-34s %10s  %s" % (label, "-", str(e).split("\n")[0][:40]))

    # ---------------- 4. what sequence length costs ----------------
    say("\n== 4. cost vs T at fixed tokens/batch (does attention dominate?) ==")
    say("   %6s %4s %12s %14s" % ("T", "B", "ms/step", "ms per 1k tok"))
    tt = {}
    for T2, B2 in ((64, 16), (128, 8), (256, 4), (512, 2)):
        x2 = torch.randint(0, V, (B2, T2), device=DEV)
        y2 = torch.randint(0, V, (B2, T2), device=DEV)
        ms = timed_step(model, opt, ce, x2, y2, warm=1, iters=4)
        say("   %6d %4d %12.2f %14.3f" % (T2, B2, ms, ms / (T2 * B2 / 1000)))
        tt[T2] = round(ms, 2)
    say("   if ms/step is flat across T, attention is not the bottleneck;")
    say("   if it grows with T, quadratic attention is (and culling would help).")

    json.dump({"params_M": round(n_par / 1e6, 2),
               "split_ms": {"forward": round(fwd_ms, 2), "backward": round(bwd_ms, 2),
                            "optim": round(opt_ms, 2), "total": round(total, 2)},
               "top_ops": [[n, round(m, 3)] for n, m in rows[:14]],
               "ablation_ms": abl, "baseline_ms": round(base, 2),
               "cost_vs_T": tt},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
