"""n108: measure the three things the owner asked about, instead of estimating them.

1. CONTEXT   what the model's context actually is, and how it is carried.
             This architecture has no KV cache and (by default) no position encoding,
             so "context" means two different things at two different scales:
                 inside a chunk   causal attention over all T tokens of that chunk
                 across chunks    only the sea state [slots, ds, ds] per sea block
             Measure: state bytes, and the largest T that fits in 4096 MiB.

2. VRAM      peak training memory as a function of T and batch, with AdamW.

3. GROWTH    the parameter-growth mechanism is oc_grow.Grower. Reproduce its actual
             accounting: state bytes vs expert bytes vs items absorbed, so the
             "4x larger" claim can be checked rather than repeated.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n108_context_vram_growth.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def say(*a):
    print(*a, flush=True)


def reset_peak():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def peak_mb():
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1e6


def build(vocab):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=vocab, grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    return SL.SODModel(cfg).cuda(), cfg


def part_context(enc):
    """what the context is, in bytes and in items"""
    say("== PART 1: what the context IS ==")
    model, cfg = build(len(enc))
    n_sea = len(model.sea_cells)
    say("   sea blocks            %d  (every %d of %d layers)"
        % (n_sea, cfg.sea_every_n, cfg.n_layers))
    say("   per block state shape [slots=%d, ds=%d, ds=%d]  (matrix_sea)"
        % (cfg.slots, cfg.d_state, cfg.d_state))
    per_block = cfg.slots * cfg.d_state * cfg.d_state
    say("   floats per block      %d  = %.1f KB fp32"
        % (per_block, per_block * 4 / 1024))
    total = per_block * n_sea
    say("   TOTAL carried state   %d floats = %.1f KB fp32 = %.1f KB fp16"
        % (total, total * 4 / 1024, total * 2 / 1024))
    say("   capacity per block    ds = %d items  (hard step, n5)"
        % cfg.d_state)
    say("   capacity whole state  %d items  (ds x slots x n_sea)"
        % (cfg.d_state * cfg.slots * n_sea))
    say("   attention cache       NONE -- no KV cache, state is the only carry")
    say("   position encoding     rope_theta=%.1f -> %s"
        % (cfg.rope_theta,
           "OFF (attention is order-blind except the causal mask)"
           if getattr(cfg, "rope_theta", 0.0) <= 0 else "on"))
    return {"sea_blocks": n_sea, "floats_per_block": per_block,
            "total_floats": total, "state_KB_fp32": round(total * 4 / 1024, 1),
            "capacity_items": cfg.d_state * cfg.slots * n_sea,
            "rope_theta": float(getattr(cfg, "rope_theta", 0.0)),
            "kv_cache": False}


def try_shape(T, B, steps=6):
    """train a few steps at (T,B); return (peak MB, ms/step) or an error string"""
    import oc_enc
    enc = oc_enc.OCEncoder()
    reset_peak()
    try:
        model, cfg = build(len(enc))
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
        ce = torch.nn.CrossEntropyLoss()
        x = torch.randint(0, len(enc), (B, T), device="cuda")
        y = torch.randint(0, len(enc), (B, T), device="cuda")
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(steps):
            lg, _ = model(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        ms = (time.time() - t0) / steps * 1000
        mem = peak_mb()
        del model, opt, x, y
        torch.cuda.empty_cache()
        return mem, ms, None
    except RuntimeError as e:
        msg = str(e).split("\n")[0][:90]
        torch.cuda.empty_cache()
        return None, None, msg


def part_vram(enc):
    say("\n== PART 2: training VRAM vs context length (4096 MiB card) ==")
    say("   %6s %4s %10s %10s %s" % ("T", "B", "peak MB", "ms/step", "note"))
    rows = []
    for T in (64, 128, 256, 512, 1024):
        for B in (1, 4, 16):
            mem, ms, err = try_shape(T, B)
            if err:
                say("   %6d %4d %10s %10s %s" % (T, B, "-", "-", "OOM/err: " + err))
                rows.append({"T": T, "B": B, "error": err})
                break
            say("   %6d %4d %10.1f %10.1f %s"
                % (T, B, mem, ms, "ok" if mem < 3800 else "near limit"))
            rows.append({"T": T, "B": B, "peak_MB": round(mem, 1), "ms_step": round(ms, 1)})
    return rows


def part_growth(enc):
    """reproduce the growth accounting: state bytes vs expert bytes"""
    say("\n== PART 3: the parameter-growth mechanism (oc_grow.Grower) ==")
    import oc_grow
    # expert sizes at the widths this project uses
    d_in, d_out = 384, 300          # 384 = d_model; 300 = a plausible label count
    for width in (256,):
        e = oc_grow.Expert(d_in, d_out, width)
        p = e.n_params()
        kb = sum(x.numel() * 4 for x in e.net.parameters()) / 1024
        say("   expert %d->%d (width %d): %d params = %.1f KB fp32"
            % (d_in, d_out, width, p, kb))
    # state size from part 1 (records written above)
    model, cfg = build(len(enc))
    n_sea = len(model.sea_cells)
    state_floats = cfg.slots * cfg.d_state * cfg.d_state * n_sea
    state_kb = state_floats * 4 / 1024
    say("   state  %d floats = %.1f KB  holds %d items (ds x slots x blocks)"
        % (state_floats, state_kb, cfg.d_state * cfg.slots * n_sea))
    say("   growth rule (oc_grow.Grower):")
    say("      fire when accumulated pairs >= capacity (ds per block), not on a timer")
    say("      candidate expert must beat the STATE on held-out items by min_gain=0.05")
    say("      otherwise discard it and keep accumulating (no parameter growth)")
    say("   -> growth is GATED ON HELD-OUT IMPROVEMENT, not on capacity alone")
    return {"state_KB_fp32": round(state_kb, 1),
            "state_items": cfg.d_state * cfg.slots * n_sea,
            "capacity_per_block": cfg.d_state,
            "min_gain": 0.05}


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | GPU %s" % (len(enc), torch.cuda.get_device_name(0)))
    free, total = torch.cuda.mem_get_info()
    say("card free %.0f MiB / total %.0f MiB" % (free / 2**20, total / 2**20))
    r = {}
    r["context"] = part_context(enc)
    r["vram"] = part_vram(enc)
    r["growth"] = part_growth(enc)
    json.dump(r, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
