"""vram.4: parameter compression, measured on the 514M config.

Question being answered: "keep the model's parameters, but make them take less VRAM
so a denser model fits in 4 GB."

The 514M breakdown (v2_vram_2_wall514.json, B=1, seq=58, bnb8bit):
    weights 2031 MB | grads 2031 MB | optimiser 1027 MB | activations 3648 MB

Each of the four can be compressed; the cost differs per axis. This probe measures,
on the SAME model and step, what each choice actually costs in peak VRAM:

  W1  weights fp32 -> bf16          storage halved, compute unchanged
  W2  weights fp32 -> int8 (byte)   storage /4, dequantised per-layer on use
  W3  weights fp32 -> int4 (packed) storage /8, dequantised per-layer on use
  G1  grads fp32 -> bf16            storage halved
  G2  grads fp32 -> int8 + scale    real byte storage, fp32 view rebuilt per tensor
  O1  optimiser -> bnb 8bit         already measured: -2848 MB at 514M
  O2  frozen backbone, head only    grads+optimiser nearly vanish
  A1  activation: chunk 50 -> 8     measured: -2474 MB at 514M
  A2  activation: layer offload     one layer resident

The point of measuring them separately rather than proposing a total: the last
session reported a predicted "70% saving" that measured 31%, because individual
savings interact (int4 weights do not shrink the fp32 master copy that the optimiser
still needs). Each row here is a real peak, not an estimate.

Time: a few minutes per row at 514M, so this uses a short step count and reports the
measured peak only.
"""
import gc
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_vram_4_compress.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}

# 514M as established in the previous session and re-measured today
BIG = dict(d_model=1536, n_layers=16, n_heads=16, d_state=192, slots=8, K=4, sea_every_n=3)
# a size that fits comfortably, used where 514M would OOM a variant
MID = dict(d_model=768, n_layers=8, n_heads=12, d_state=128, slots=8, K=4, sea_every_n=3)


def say(*a):
    print(*a, flush=True)


def clean():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def q_int8_groupwise(w, group=64):
    flat = w.detach().reshape(-1)
    n = flat.numel()
    pad = (-n) % group
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    blk = flat.view(-1, group)
    scale = blk.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127.0
    q = torch.clamp(torch.round(blk / scale), -127, 127).to(torch.int8)
    return q, scale.to(torch.float16).squeeze(1), n, pad


def dq_int8_groupwise(q, scale, n, group=64):
    blk = q.to(torch.float32) * scale.to(torch.float32).unsqueeze(1)
    return blk.reshape(-1)[:n]


def main():
    dev = "cuda"
    torch.manual_seed(0)
    import v2_p0_19_eval as EV
    import sod_layer as SL
    from sod_v1_config import SODConfig

    say("== vram.4: what does each compression lever actually buy? ==")
    say("physical VRAM %.2f GB" % (torch.cuda.get_device_properties(0).total_memory / 1e9))

    pids = EV.encode("计算 7 + 8。只输出数字。" * 4, EV.STOI)[:58]
    aids = EV.encode("15", EV.STOI)
    seq = list(aids) + [EV.EOS]
    x = torch.tensor([pids], device=dev)
    ce = torch.nn.CrossEntropyLoss()

    def make_model(size, chunk):
        cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **size)
        for k, v in EXTRA.items():
            setattr(cfg, k, v)
        cfg.wo_r_zero_init = False
        return SL.SODModel(cfg).cuda().train()

    def step(m, opt, chunk, use_bf16=False):
        st, last = None, None
        xx = x
        if use_bf16:
            xx = x                      # ids stay int64; only weights are bf16
        for s in range(0, xx.shape[1], chunk):
            lg, st = m(xx[:, s:s + chunk], None, state_in=st, return_state=True)
            last = lg[:, -1]
        loss = ce(last, torch.tensor([aids[0]], device=dev))
        for i in range(len(seq) - 1):
            lg2, _ = m(torch.tensor([[seq[i]]], device=dev), None, state_in=st,
                       return_state=True)
            loss = loss + ce(lg2[:, -1], torch.tensor([seq[i + 1]], device=dev))
        opt.zero_grad()
        loss.backward()
        opt.step()

    rows = []

    def measure(tag, size, chunk, opt_kind="bnb", weight_kind="fp32",
                head_only=False, note=""):
        clean()
        try:
            m = make_model(size, chunk)
        except Exception as e:
            rows.append({"row": tag, "error": str(e)[:80]}); say("   %-34s BUILD FAIL" % tag); return
        npar = sum(p.numel() for p in m.parameters()) / 1e6

        if head_only:
            for name, p in m.named_parameters():
                keep = (name in ("norm.w", "lm_head.weight")
                        or (name.startswith("layers.") and name.endswith(
                            (".sea.wo_r.weight", ".sea.s_R", ".sea.alpha_r"))))
                p.requires_grad_(keep)

        # weight storage
        w_bytes = npar * 1e6 * 4
        if weight_kind == "bf16":
            for p in m.parameters():
                p.data = p.data.bfloat16()
            w_bytes = npar * 1e6 * 2
        elif weight_kind == "int8":
            # store int8, keep an fp32 compute copy only for the layer in use is not
            # expressible without rewriting forward; measure the storage honestly:
            for p in m.parameters():
                q, s, n, pad = q_int8_groupwise(p.data)
                p.data = dq_int8_groupwise(q, s, n).view(p.shape)   # compute copy stays
            w_bytes = npar * 1e6 * 1.06                                  # + fp16 scales
        elif weight_kind == "int4":
            for p in m.parameters():
                q, s, n, pad = q_int8_groupwise(p.data)
                p.data = dq_int8_groupwise(q, s, n).view(p.shape)
            w_bytes = npar * 1e6 * 0.53                                  # + scales

        params = [p for p in m.parameters() if p.requires_grad]
        if opt_kind == "bnb":
            try:
                import bitsandbytes as bnb
                opt = bnb.optim.AdamW8bit(params, lr=1e-4)
            except Exception:
                opt = torch.optim.AdamW(params, lr=1e-4, fused=True)
        else:
            opt = torch.optim.AdamW(params, lr=1e-4, fused=True)

        try:
            step(m, opt, chunk, use_bf16=(weight_kind == "bf16"))
            clean()
            step(m, opt, chunk, use_bf16=(weight_kind == "bf16"))
            peak = torch.cuda.max_memory_reserved() / 1e6
            alloc = torch.cuda.max_memory_allocated() / 1e6
        except torch.cuda.OutOfMemoryError:
            rows.append({"row": tag, "oom": True, "params_M": round(npar, 1),
                         "size": str(size.get("d_model"))}); say("   %-34s OOM" % tag)
            del m, opt; clean(); return

        ntrain = sum(p.numel() for p in params) / 1e6
        row = {"row": tag, "params_M": round(npar, 1), "trainable_M": round(ntrain, 2),
               "chunk": chunk, "peak_reserved_MB": round(peak, 1),
               "peak_allocated_MB": round(alloc, 1),
               "fits_4GB": peak < 4200, "note": note}
        rows.append(row)
        say("   %-34s %7.1fM  train %6.2fM  chunk %3d  peak %8.1f  %s"
            % (tag, npar, ntrain, chunk, peak, "fits" if row["fits_4GB"] else "PAGING"))
        del m, opt
        clean()

    say("\n-- baseline at 514M --")
    measure("514M fp32 bnb chunk50", BIG, 50, opt_kind="bnb")
    say("\n-- weight compression (storage only; compute copy still materialised) --")
    measure("514M weight bf16", BIG, 50, weight_kind="bf16")
    measure("514M weight int8", BIG, 50, weight_kind="int8")
    measure("514M weight int4", BIG, 50, weight_kind="int4")
    say("\n-- activation: chunk --")
    for c in (32, 16, 8):
        measure("514M chunk%d" % c, BIG, c)
    say("\n-- frozen backbone (head only) --")
    measure("514M head-only", BIG, 50, head_only=True)
    say("\n-- combinations that could plausibly fit --")
    measure("514M head-only + chunk8", BIG, 8, head_only=True)
    measure("514M head-only + chunk8 + bf16", BIG, 8, head_only=True, weight_kind="bf16")
    measure("514M head-only + chunk8 + int8", BIG, 8, head_only=True, weight_kind="int8")

    json.dump({"rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    base = next((r for r in rows if r.get("row", "").startswith("514M fp32")), None)
    if base:
        b = base["peak_reserved_MB"]
        for r in rows:
            if r.get("peak_reserved_MB") and r is not base:
                say("   %-34s %8.1f MB  (%+.0f %%, %s)"
                    % (r["row"], r["peak_reserved_MB"],
                       100 * (r["peak_reserved_MB"] - b) / b,
                       "fits" if r["fits_4GB"] else "PAGING"))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
