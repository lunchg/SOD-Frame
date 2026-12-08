"""n125: how much do the sea blocks actually cost, and where is the pure waste?

n124's ablation was broken and the breakage was mine: the config set sea_all=True, and
sod_layer builds layers with

    with_sea = (not no_sea) and (sea_all or i % sea_every_n == sea_every_n - 1)

so sed_all=True makes sea_every_n irrelevant. Every "reduce the number of sea blocks"
variant in n124 still had 6 blocks, which is why they all landed within 1% of baseline
while no_sea saved 70.6%. Those two rows measured nothing.

This run fixes the manipulation and answers three questions with numbers:

  Q1  what does ONE sea block cost, on a linear scale (2 / 3 / 6 blocks, sea_all off)
  Q2  which part inside a block is the waste (write / recurrence / readout)
  Q3  what does each choice do to VRAM, since the owner asked for that too

The rule for calling something waste stays what the owner stated: removing it must make
things faster AND leave the output numerically equivalent. A component that is expensive
but changes the output is not waste, it is work.

Also profiles with sea_all off so bmm's share can be attributed to the causal write
rather than to attention.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n125_sea_cost.json")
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
    m = SL.SODModel(cfg).cuda().train()
    return m, cfg


def timed(model, x, y, warm=2, iters=5):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
    ce = torch.nn.CrossEntropyLoss()
    for _ in range(warm):
        lg, _ = model(x, None, state_in=None, return_state=True)
        loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(iters):
        lg, _ = model(x, None, state_in=None, return_state=True)
        loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    torch.cuda.synchronize()
    ms = (time.time() - t0) / iters * 1000
    peak = torch.cuda.max_memory_allocated() / 1e6
    return ms, peak


def out_delta(model_a, model_b, x):
    """max |logit difference| between two models on the same input -- the 'equivalent?' test"""
    with torch.no_grad():
        la, _ = model_a(x, None, state_in=None, return_state=True)
        lb, _ = model_b(x, None, state_in=None, return_state=True)
    return float((la - lb).abs().max())


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    V = len(enc)
    T, B = 128, 8
    say("vocab %d | T=%d B=%d | %s" % (V, T, B, torch.cuda.get_device_name(0)))
    x = torch.randint(0, V, (B, T), device=DEV)
    y = torch.randint(0, V, (B, T), device=DEV)

    # ---------------- Q1: cost per sea block, sea_all OFF so sea_every_n works ----
    say("\n== Q1: cost vs number of sea blocks (sea_all=False, so the knob works) ==")
    say("   %6s %6s %10s %12s %10s %14s"
        % ("blocks", "every_n", "params M", "ms/step", "peak MB", "vs 6 blocks"))
    rows = {}
    base_ms = None
    for every_n in (99, 6, 3, 2):
        n_blocks = len(range(every_n - 1, 6, every_n))
        m, cfg = build(enc, sea_all=False, sea_every_n=every_n)
        nb = len([l for l in m.layers if l.sea is not None])
        ms, peak = timed(m, x, y)
        np_ = sum(p.numel() for p in m.parameters())
        if base_ms is None:
            base_ms = ms
        say("   %6d %6d %10.2f %12.2f %10.1f %13.1f%%"
            % (nb, every_n, np_ / 1e6, ms, peak, 100 * (ms - base_ms) / base_ms))
        rows["every_n%d" % every_n] = {"blocks": nb, "params_M": round(np_ / 1e6, 2),
                                       "ms": round(ms, 2), "peak_MB": round(peak, 1)}
        del m, cfg
        torch.cuda.empty_cache()

    # ---------------- Q2: which part of a block is the waste -------------------
    say("\n== Q2: inside a block -- write / recurrence / readout ==")
    say("   each variant switches ONE mechanism off and re-times")
    say("   %-30s %10s %10s %12s" % ("variant", "ms/step", "delta", "output delta"))
    m0, c0 = build(enc, sea_all=True)
    ms0, peak0 = timed(m0, x, y)
    say("   %-30s %10.2f %10s %12s" % ("baseline (6 blocks, full)", ms0, "-", "-"))

    variants = {
        "K=1  (one recurrence step)": {"K": 1},
        "K=2  (two steps)": {"K": 2},
        "slots=1 (one slot)": {"slots": 1},
        "causal_write OFF": {"causal_write": False},
        "matrix_sea OFF": {"matrix_sea": False, "affine_state": False,
                           "persist_state": False},
    }
    parts = {}
    for label, over in variants.items():
        try:
            m2, c2 = build(enc, sea_all=True, **over)
            ms2, peak2 = timed(m2, x, y)
            d = out_delta(m0, m2, x)
            say("   %-30s %10.2f %+9.1f%% %12.3e"
                % (label, ms2, 100 * (ms2 - ms0) / ms0, d))
            parts[label] = {"ms": round(ms2, 2),
                            "delta_pct": round(100 * (ms2 - ms0) / ms0, 1),
                            "out_delta": float("%.3e" % d)}
            del m2, c2
            torch.cuda.empty_cache()
        except Exception as e:
            say("   %-30s %10s  %s" % (label, "-", str(e).split("\n")[0][:44]))

    say("\n   waste rule: fast AND output-equivalent. Look at both columns.")
    say("   a variant that is faster but changes the output is doing work, not wasting it.")
    del m0, c0
    torch.cuda.empty_cache()

    # ---------------- Q3: VRAM headroom at bigger T/batch -------------------
    say("\n== Q3: does removing sea work buy a bigger batch at the same VRAM? ==")
    say("   %6s %4s %8s %12s %14s"
        % ("T", "B", "sea", "ms/step", "peak MB"))
    vram = {}
    for T2, B2 in ((128, 8), (128, 16), (256, 8)):
        for sea_on in (True, False):
            x2 = torch.randint(0, V, (B2, T2), device=DEV)
            y2 = torch.randint(0, V, (B2, T2), device=DEV)
            try:
                m3, _ = build(enc, sea_all=sea_on)
                ms3, peak3 = timed(m3, x2, y2, warm=1, iters=3)
                say("   %6d %4d %8s %12.2f %14.1f"
                    % (T2, B2, "on" if sea_on else "off", ms3, peak3))
                vram["T%d_B%d_sea%d" % (T2, B2, int(sea_on))] = {
                    "ms": round(ms3, 2), "peak_MB": round(peak3, 1)}
                del m3
                torch.cuda.empty_cache()
            except RuntimeError as e:
                say("   %6d %4d %8s %12s %14s"
                    % (T2, B2, "on" if sea_on else "off", "-", "OOM"))
                vram["T%d_B%d_sea%d" % (T2, B2, int(sea_on))] = {"error": "OOM"}
                torch.cuda.empty_cache()

    json.dump({"per_block": rows, "inside_block": parts, "vram": vram},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
