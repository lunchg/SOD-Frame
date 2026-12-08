"""n140: the speed numbers, finally measured on an idle GPU.

Everything timed earlier today is suspect. The machine was sharing a 4 GB card with a
game, VRAM sat at 3.7 of 4.1 GB, and the same run reported 1000 steps taking 239 s and
then 3815 s. Under WDDM that is spill-to-shared-memory, which slows things by 10-180x,
so numbers like "sea blocks cost 70.6% of compute", "bf16 is 1.4x faster" and "a 4-tap
conv costs 45%" were all measured through that fog.

Now the card reads 300 MiB used, 3663 free, 6% utilisation. This run re-measures the
three claims that matter, with the method that survives a shared machine anyway:

    INTERLEAVED A/B   both variants in one process, alternating rounds, report the ratio
    FP32 EXACTNESS    equivalence is checked without autocast (see n138: bf16 rounds
                      every operator, so an identity operator still "changes" the result)

Claims tested:
  1  how much do the sea blocks cost            plain vs no_sea
  2  what does bf16 actually buy               fp32 vs bf16
  3  what does a 4-tap causal conv cost        patched vs unpatched, identical weights
"""
import copy
import io
import json
import os
import sys
import time

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n140_speed_clean.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
VRAM = 4096.0


def say(*a):
    print(*a, flush=True)


class CausalDepthwiseConv(nn.Module):
    def __init__(self, d, kernel=4):
        super().__init__()
        conv = nn.Conv1d(d, d, kernel, padding=kernel - 1, groups=d, bias=True)
        with torch.no_grad():
            conv.weight.zero_()
            conv.weight[:, 0, -1] = 1.0
            conv.bias.zero_()
        self.conv = conv

    def forward(self, x):
        return self.conv(x.transpose(1, 2))[:, :, :x.shape[1]].transpose(1, 2)


def patch_conv_layers(model, kernel=4):
    n = 0
    for layer in model.layers:
        cell = getattr(layer, "sea", None)
        if cell is None:
            continue
        conv = CausalDepthwiseConv(cell.d, kernel).to(next(cell.parameters()).device)
        cell.conv_pre = conv
        cell._orig_fwd = cell.forward

        def make(c):
            def forward(H, *a, **kw):
                return c._orig_fwd(c.conv_pre(H), *a, **kw)
            return forward
        cell.forward = make(cell)
        n += 1
    return n


def build(enc, no_sea=False, seed=0):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    torch.manual_seed(seed)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    cfg.no_sea = no_sea
    return SL.SODModel(cfg).cuda()


def make_steppers(models, x, y, bf16_flags, lr=3e-4):
    """one closure per model that does a full train step and returns nothing"""
    ce = nn.CrossEntropyLoss()
    steps = []
    for m, use_bf16 in zip(models, bf16_flags):
        opt = torch.optim.AdamW(m.parameters(), lr=lr, foreach=False)

        def make(m=m, opt=opt, use_bf16=use_bf16):
            def step():
                ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16
                       else torch.autocast("cuda", enabled=False))
                with ctx:
                    lg, _ = m(x, None, state_in=None, return_state=True)
                    loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            return step
        steps.append(make())
    return steps


def interleaved(steps, rounds=10, labels=("A", "B")):
    """run every stepper once per round, in order, and report per-arm medians"""
    for s in steps:                      # warmup
        s(); s()
    torch.cuda.synchronize()
    times = [[] for _ in steps]
    peaks = [[] for _ in steps]
    for _ in range(rounds):
        for i, s in enumerate(steps):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            s()
            torch.cuda.synchronize()
            times[i].append((time.perf_counter() - t0) * 1000)
            peaks[i].append(torch.cuda.max_memory_allocated() / 1e6)
    med = lambda v: sorted(v)[len(v) // 2]
    out = {}
    for i, lab in enumerate(labels):
        out[lab] = {"median_ms": round(med(times[i]), 1),
                    "peak_MB": round(med(peaks[i]), 0),
                    "raw": [round(t, 1) for t in times[i]],
                    "spilled": med(peaks[i]) > VRAM}
    base = out[labels[0]]["median_ms"]
    for lab in labels[1:]:
        out[lab]["ratio_vs_%s" % labels[0]] = round(out[lab]["median_ms"] / base, 3)
    return out


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    V = len(enc)
    free, total = torch.cuda.mem_get_info()
    say("vocab %d | %s" % (V, torch.cuda.get_device_name(0)))
    say("card free %.0f MiB / %.0f MiB, utilisation should be idle now"
        % (free / 2**20, total / 2**20))

    T, B = 128, 8
    x = torch.randint(0, V, (B, T), device="cuda")
    y = torch.randint(0, V, (B, T), device="cuda")
    res = {}

    # ---------------- 1. cost of the sea blocks ----------------
    say("\n== 1. what do the sea blocks cost (interleaved, fp32) ==")
    m_sea = build(enc, no_sea=False, seed=0)
    m_nosea = build(enc, no_sea=True, seed=0)
    sA, sB = make_steppers([m_sea, m_nosea], x, y, [False, False])
    r = interleaved([sA, sB], rounds=10, labels=("with_sea", "no_sea"))
    say("   with sea %.1f ms | no sea %.1f ms | sea is %.1f%% of the step"
        % (r["with_sea"]["median_ms"], r["no_sea"]["median_ms"],
           100 * (1 - r["no_sea"]["median_ms"] / r["with_sea"]["median_ms"])))
    say("   peak %.0f MB vs %.0f MB (spilled: %s / %s)"
        % (r["with_sea"]["peak_MB"], r["no_sea"]["peak_MB"],
           r["with_sea"]["spilled"], r["no_sea"]["spilled"]))
    res["sea_cost"] = r
    del m_sea, m_nosea, sA, sB
    torch.cuda.empty_cache()

    # ---------------- 2. what bf16 buys ----------------
    say("\n== 2. what bf16 buys (same model, two autocast settings) ==")
    m = build(enc, seed=1)
    sA, sB = make_steppers([m, m], x, y, [False, True])
    r = interleaved([sA, sB], rounds=10, labels=("fp32", "bf16"))
    say("   fp32 %.1f ms | bf16 %.1f ms | speedup %.2fx | peak %.0f / %.0f MB"
        % (r["fp32"]["median_ms"], r["bf16"]["median_ms"],
           r["fp32"]["median_ms"] / r["bf16"]["median_ms"],
           r["fp32"]["peak_MB"], r["bf16"]["peak_MB"]))
    res["bf16"] = r
    del m, sA, sB
    torch.cuda.empty_cache()

    # ---------------- 3. cost of the conv ----------------
    say("\n== 3. what a 4-tap causal conv costs (identical weights) ==")
    base = build(enc, seed=2)
    twin = copy.deepcopy(base)
    patch_conv_layers(twin, 4)
    # equivalence in fp32, no autocast: the mistake that cost six attempts
    with torch.no_grad():
        l0, _ = base(x, None, state_in=None, return_state=True)
        l1, _ = twin(x, None, state_in=None, return_state=True)
    d = float((l0 - l1).abs().max())
    say("   fp32 equivalence max|dlogit| = %.3e -> %s"
        % (d, "PASS" if d < 1e-3 else "FAIL"))
    sA, sB = make_steppers([base, twin], x, y, [False, False])
    r = interleaved([sA, sB], rounds=10, labels=("plain", "conv"))
    say("   plain %.1f ms | +conv %.1f ms | ratio %.3f | peak %.0f / %.0f MB"
        % (r["plain"]["median_ms"], r["conv"]["median_ms"],
           r["conv"]["ratio_vs_plain"], r["plain"]["peak_MB"], r["conv"]["peak_MB"]))
    res["conv_cost"] = r
    res["conv_equivalence_fp32"] = d

    # ---------------- summary ----------------
    say("\n== summary ==")
    say("   sea blocks: %.1f%% of the step"
        % (100 * (1 - res["sea_cost"]["no_sea"]["median_ms"]
                  / res["sea_cost"]["with_sea"]["median_ms"])))
    say("   bf16:       %.2fx faster"
        % (res["bf16"]["fp32"]["median_ms"] / res["bf16"]["bf16"]["median_ms"]))
    say("   conv:       x%.3f time (%.1f%% more)"
        % (res["conv_cost"]["conv"]["ratio_vs_plain"],
           100 * (res["conv_cost"]["conv"]["ratio_vs_plain"] - 1)))
    any_spill = any(v["spilled"] for k in ("sea_cost", "bf16", "conv_cost")
                    for k, v in res[k].items() if isinstance(v, dict) and "spilled" in v)
    say("   any arm above 4096 MiB (would invalidate its own number): %s" % any_spill)
    res["any_spill"] = any_spill

    json.dump(res, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
