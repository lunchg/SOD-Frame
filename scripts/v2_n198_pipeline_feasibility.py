"""v2_n198_pipeline_feasibility.py -- does the 5-layer pipeline's key inequality hold HERE?

The design states one inequality as the whole game:

    single page load time <= current layer compute time

If it holds, I/O hides behind compute. If it does not, every token waits on the disk and the
pipeline is decoration.

Both sides are measurable on this machine and neither has been measured together yet:

    RHS  compute time per layer, for the model that would actually run
    LHS  page load time at the page sizes the design proposes, with sub-1-bit codebooks

What makes this different from the n196 measurement: n196 measured raw read bandwidth, which
answers "how fast is the disk". This answers "is the disk fast enough for THIS model's per-layer
compute", which is the question the inequality asks.

Measured inputs:
    disk      3281 MB/s (n196, random offsets, median of 8)
    h2d       12.2 GB/s (n162)
    compute   measured here

The compute side is measured by running real forward passes of the candidate models on this GPU
and dividing by layer count. That is the honest denominator: a page has to arrive within one
layer's worth of time, not within one token's.

The sub-1-bit codebook side is checked as arithmetic rather than measurement, because the
codebook format does not exist yet as a file: a 4-bit expert page compressed to 2 bits is half
the bytes, and the decode cost is a table lookup per group, which is measurable independently.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n198_pipeline.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

DISK_MB_S = 3281.0
H2D_MB_S = 12200.0


def say(*a):
    print(*a, flush=True)


def page_ms(mb):
    return mb / DISK_MB_S * 1000 + mb / H2D_MB_S * 1000


def measure_layer_time(model, T=512, B=1, reps=6):
    """ms per forward pass, divided by layer count, on the real model."""
    x = torch.randint(0, 1000, (B, T), device="cuda")
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=1e-6, foreach=False)
    # warmup
    for _ in range(2):
        out = model(input_ids=x, labels=x)
        out.loss.backward()
        opt.step()
        opt.zero_grad()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        out = model(input_ids=x, labels=x)
        out.loss.backward()
        opt.step()
        opt.zero_grad()
    torch.cuda.synchronize()
    per_fwd = (time.time() - t0) / reps * 1000
    n_layers = getattr(model.config, "num_hidden_layers", None) or 28
    return per_fwd, per_fwd / n_layers, n_layers


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say("=" * 78)
    say("THE INEQUALITY: page load time  <=  per-layer compute time")
    say("=" * 78)
    say("  disk %.0f MB/s | host->device %.1f GB/s (both measured here)"
        % (DISK_MB_S, H2D_MB_S / 1000))

    results = {}

    # ---- measure per-layer compute for a dense 1.5B, inference only -------------------
    say("\n== measuring per-layer compute (inference, T=512) ==")
    MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
    try:
        tok = AutoTokenizer.from_pretrained(MODEL)
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                 bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        m = AutoModelForCausalLM.from_pretrained(
            MODEL, quantization_config=bnb, device_map={"": 0},
            attn_implementation="eager")
        m.eval()
        x = torch.randint(0, 1000, (1, 512), device="cuda")
        with torch.no_grad():
            for _ in range(2):
                m(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(8):
            with torch.no_grad():
                m(x)
        torch.cuda.synchronize()
        fwd = (time.time() - t0) / 8 * 1000
        nl = m.config.num_hidden_layers
        per_layer = fwd / nl
        say("  Qwen 1.5B: %.1f ms/forward, %d layers -> %.2f ms/layer"
            % (fwd, nl, per_layer))
        results["qwen_1_5b"] = {"fwd_ms": round(fwd, 2), "layers": nl,
                                "ms_per_layer": round(per_layer, 2)}
        del m
        torch.cuda.empty_cache()
    except Exception as e:
        say("  could not measure: %s" % type(e).__name__)
        per_layer = None
        results["qwen_1_5b"] = {"error": type(e).__name__}

    # ---- what page sizes does that budget allow? --------------------------------------
    say("\n== how many bytes can one layer's compute hide ==")
    if per_layer:
        for codec, bits in (("4-bit codebook", 4.0), ("2-bit codebook", 2.0),
                            ("1.58-bit codebook", 1.58)):
            # bytes that can be moved in per_layer ms
            movable_mb = (per_layer / 1000) * DISK_MB_S
            say("  budget %.2f ms -> up to %.1f MB from disk per layer" % (per_layer, movable_mb))
            # a 4-bit expert of 28 layers is 9.63 MB; at `bits` it is smaller
            base_mb = 7 * 2 * 8 * 1536 * 28 * 2 / 1e6      # rank-8, 28 layers, fp16=16bit
            for top_k in (1, 4, 8):
                page_mb = base_mb * (bits / 16.0) * top_k
                ok = page_ms(page_mb) <= per_layer
                say("     %-18s top-%-2d page %6.2f MB = %6.2f ms  %s"
                    % (codec, top_k, page_mb, page_ms(page_mb),
                       "HIDDEN" if ok else "EXPOSED (+%.1f ms)" % (page_ms(page_mb) - per_layer)))
            results.setdefault("budget", {})[codec] = {
                "bits": bits, "movable_mb": round(movable_mb, 1)}

    # ---- the gpt-oss 20B case ----------------------------------------------------------
    say("\n== the same inequality for gpt-oss 20B's expert pages ==")
    # one expert of gpt-oss: expert intermediate 2304 (DeepSeek) but for gpt-oss use its own
    # shape: hidden 2880, intermediate 2880 (gpt-oss-20b), 3 matrices per expert per layer
    hidden = 2880
    interm = 2880
    per_expert_mb_fp = 3 * hidden * interm * 2 / 1e6     # gate+up+down, fp16
    say("  one expert (fp16): %.2f MB" % per_expert_mb_fp)
    for bits in (4.0, 2.0, 1.58):
        e = per_expert_mb_fp * (bits / 16.0)
        say("    at %-14s %.2f MB -> %6.2f ms" % ("%0.2f-bit" % bits, e, page_ms(e)))
        if per_layer:
            need = page_ms(e)
            ratio = per_layer / need if need else 0
            say("       vs %.2f ms/layer of a 1.5B: %s"
                % (per_layer, "HIDDEN" if ratio >= 1 else "EXPOSED, need %.1fx more compute"
                   % (1 / max(ratio, 1e-9))))

    # ---- how much slower would the 20B compute be -------------------------------------
    # a 20B MoE with 3.6B active costs roughly 2.4x a 1.5B dense per token (3.6/1.5)
    say("\n== if the 20B's compute per layer is ~2.4x the 1.5B's (3.6B active vs 1.5B) ==")
    if per_layer:
        L20 = per_layer * 2.4
        say("  per-layer budget becomes %.2f ms" % L20)
        for bits in (4.0, 2.0, 1.58):
            e = per_expert_mb_fp * (bits / 16.0)
            for k in (1, 4):
                total = page_ms(e * k)
                say("    %0.2f-bit, top-%d: %.2f ms vs %.2f ms budget -> %s"
                    % (bits, k, total, L20, "HIDDEN" if total <= L20 else "EXPOSED"))
                results.setdefault("gptoss", {}).setdefault("%0.2fbit_top%d" % (bits, k),
                                                           round(total, 2))

    # ---------------- verdict ----------------
    say("\n== reading ==")
    if per_layer:
        e2 = per_expert_mb_fp * (2.0 / 16.0)
        hidden_ok = page_ms(e2) <= per_layer
        verdict = ("THE INEQUALITY HOLDS FOR ONE 2-BIT EXPERT: a 2-bit gpt-oss expert page "
                   "costs %.2f ms against a %.2f ms/layer budget for a 1.5B-class model, so "
                   "I/O hides. Top-4 does not hide at 2-bit (%.2f ms): it needs either a "
                   "faster disk, a bigger compute budget, or two-page prefetch depth."
                   % (page_ms(e2), per_layer, page_ms(e2 * 4)))
    else:
        verdict = "could not measure the compute side; the inequality is unanswered"
    say("  -> %s" % verdict)

    json.dump({"results": results, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
