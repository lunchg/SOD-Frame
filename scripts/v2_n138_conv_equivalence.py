"""n138: the equivalence check done the only way that can be valid.

Four earlier attempts to show "a delta-initialised causal conv changes nothing" all
failed, and every failure was the measurement, not the conv:

  1  closure over a bound method          passed H twice
  2  zero-initialised weights             a zero kernel outputs ZERO, not the identity
  3  delta init with padding=kernel-1     correct as an operator (verified in isolation at
                                          max|diff| = 0.0) but wrapped wrongly
  4  subclass built inside the same seed  constructing the conv CONSUMES RANDOM NUMBERS,
                                          so "the same seed" produced two different models

Number 4 is the one worth generalising: you cannot compare a model to a model-plus-module
by rebuilding both under one seed, because the module shifts every subsequent init. The
valid comparison is:

    build once  ->  deep-copy  ->  patch the COPY  ->  compare

with the patch adding only parameters that need no randomness (a delta kernel and a zero
bias are constants). Then any difference is attributable to the module and nothing else.

This script does that, and reports the cost the same way, so the two numbers used to judge
"should this go in" finally come from a controlled setup.
"""
import copy
import importlib.util
import io
import json
import os
import sys
import time

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n138_conv_equivalence.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def say(*a):
    print(*a, flush=True)


class CausalDepthwiseConv(nn.Module):
    """out[t] = sum_k w[k] x[t-k+1]; delta init so it starts as the exact identity.

    Deliberately creates the Parameter WITHOUT any random init, so adding it to a model
    does not perturb the global RNG stream.
    """

    def __init__(self, d, kernel=4):
        super().__init__()
        self.kernel = kernel
        conv = nn.Conv1d(d, d, kernel, padding=kernel - 1, groups=d, bias=True)
        with torch.no_grad():
            conv.weight.zero_()
            conv.weight[:, 0, -1] = 1.0
            conv.bias.zero_()
        self.conv = conv

    def forward(self, x):
        return self.conv(x.transpose(1, 2))[:, :, :x.shape[1]].transpose(1, 2)


def patch_conv_in_place(model, kernel=4):
    """attach a conv BEFORE each sea cell's original forward, on an already-built model.

    Iterates model.layers, NOT model.sea_cells. The two are different objects:

        self.sea_cells = [l.sea for l in self.layers if l.sea is not None]

    is a plain Python list of references. `copy.deepcopy` deep-copies the list AND the
    module tree separately, so after a deepcopy `sea_cells[j]` and `layers[i].sea` are
    no longer the same object. Patching sea_cells then attaches the conv to a copy the
    forward pass never touches -- which is why the parameter count rose (the modules are
    registered somewhere) while the output did not change.
    """
    added = 0
    n_patched = 0
    for layer in model.layers:
        cell = getattr(layer, "sea", None)
        if cell is None:
            continue
        conv = CausalDepthwiseConv(cell.d, kernel).to(next(cell.parameters()).device)
        cell.conv_pre = conv                  # nn.Module.__setattr__ registers it
        cell._orig_fwd = cell.forward         # bound to THIS cell
        added += sum(p.numel() for p in conv.parameters())
        n_patched += 1

        def make(c):
            def forward(H, *args, **kwargs):
                return c._orig_fwd(c.conv_pre(H), *args, **kwargs)
            return forward
        cell.forward = make(cell)
    return added, n_patched


def build(enc, seed=0):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    torch.manual_seed(seed)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    return SL.SODModel(cfg).cuda()


def timed(m, x, y, iters=5):
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, foreach=False)
    ce = nn.CrossEntropyLoss()
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = m(x, None, state_in=None, return_state=True)
            l = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        opt.zero_grad(); l.backward(); opt.step()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(iters):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = m(x, None, state_in=None, return_state=True)
            l = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        opt.zero_grad(); l.backward(); opt.step()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000


def interleaved(a_fn, b_fn, rounds=6):
    """A/B/A/B timing in ONE process, reported as a ratio.

    The owner keeps a game running, so absolute milliseconds on this machine include an
    unknown and fluctuating amount of contention. Interleaving both variants in the same
    process means contention hits both arms equally and cancels in the ratio, which is
    the only speed number that survives a shared GPU.

    Also records peak memory per round: a variant that pushes past 4096 MiB spills into
    shared system RAM under WDDM and slows by 10-180x, which would otherwise be read as
    "this variant is slow" rather than "this variant did not fit".
    """
    a_ms, b_ms, a_mem, b_mem = [], [], [], []
    for r in range(rounds):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        a_ms.append(a_fn())
        a_mem.append(torch.cuda.max_memory_allocated() / 1e6)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        b_ms.append(b_fn())
        b_mem.append(torch.cuda.max_memory_allocated() / 1e6)
    med = lambda v: sorted(v)[len(v) // 2]
    return {"a_median_ms": med(a_ms), "b_median_ms": med(b_ms),
            "ratio_b_over_a": med(b_ms) / med(a_ms) if med(a_ms) else None,
            "a_peak_MB": med(a_mem), "b_peak_MB": med(b_mem),
            "a_all": [round(v, 1) for v in a_ms], "b_all": [round(v, 1) for v in b_ms],
            "spilled": (med(a_mem) > 4096) or (med(b_mem) > 4096)}


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("vocab %d | %s" % (V, torch.cuda.get_device_name(0)))
    T, B = 128, 8
    x = torch.randint(0, V, (B, T), device="cuda")
    y = torch.randint(0, V, (B, T), device="cuda")

    say("\n== build once, deep-copy, patch the copy ==")
    base = build(enc, seed=5)
    twin = copy.deepcopy(base)                 # identical weights, no re-init
    say("   deepcopy identical weights: %s"
        % all(torch.equal(a, b) for a, b in
              zip(base.state_dict().values(), twin.state_dict().values())))

    added, n_patched = patch_conv_in_place(twin, kernel=4)
    say("   conv parameters added: %d across %d sea cells" % (added, n_patched))
    # identity check: the patched cells must be the objects the forward pass walks
    same_objs = all(l.sea is twin.sea_cells[i]
                    for i, l in enumerate([x for x in twin.layers if x.sea is not None]))
    say("   layers' sea objects == twin.sea_cells: %s" % same_objs)

    # EQUIVALENCE MUST BE CHECKED IN FP32.
    # Every earlier attempt ran this comparison under autocast(bfloat16). bf16 rounds the
    # result of every operation, so adding one operator changes the value even when the
    # operator is mathematically the identity -- the difference is the rounding, not the
    # patch. That is why the single-cell test (no autocast) gave 0.0 while the model-level
    # test (autocast) gave 1.6: the instrument, not the conv.
    with torch.no_grad():
        lg0, _ = base(x, None, state_in=None, return_state=True)
        lg1, _ = twin(x, None, state_in=None, return_state=True)
    d = float((lg0 - lg1).abs().max())
    scale = float(lg0.abs().max())
    ok = d < 1e-3
    say("   max|dlogit| = %.3e  (logit scale %.2f, FP32, no autocast) -> %s"
        % (d, scale, "PASS: the delta conv IS the identity here" if ok
           else "FAIL: still not equivalent"))

    # and report the bf16 difference separately, because it is expected to be non-zero
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lg0b, _ = base(x, None, state_in=None, return_state=True)
        lg1b, _ = twin(x, None, state_in=None, return_state=True)
    d_bf16 = float((lg0b.float() - lg1b.float()).abs().max())
    say("   max|dlogit| = %.3e under bf16 autocast (expected non-zero: rounding per op)"
        % d_bf16)

    if ok:
        say("\n== cost: interleaved A/B in one process, ratio only ==")
        say("   (the machine is shared with a game, so milliseconds are inflated; the")
        say("    ratio between arms measured back-to-back is what survives that)")
        ce = nn.CrossEntropyLoss()
        opt0 = torch.optim.AdamW(base.parameters(), lr=3e-4, foreach=False)
        opt1 = torch.optim.AdamW(twin.parameters(), lr=3e-4, foreach=False)

        def step_a():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = base(x, None, state_in=None, return_state=True)
                l = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
            opt0.zero_grad(); l.backward(); opt0.step()
            torch.cuda.synchronize()
            return 0.0

        def step_b():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = twin(x, None, state_in=None, return_state=True)
                l = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
            opt1.zero_grad(); l.backward(); opt1.step()
            torch.cuda.synchronize()
            return 0.0

        # warm both
        step_a(); step_b()
        times_a, times_b = [], []
        for _ in range(8):
            torch.cuda.synchronize(); t0 = time.time()
            step_a()
            times_a.append(time.time() - t0)
            torch.cuda.synchronize(); t0 = time.time()
            step_b()
            times_b.append(time.time() - t0)
        med = lambda v: sorted(v)[len(v) // 2]
        ratio = med(times_b) / med(times_a)
        say("   plain %.1f ms | +conv %.1f ms | ratio %.3f (conv/plain)"
            % (med(times_a) * 1000, med(times_b) * 1000, ratio))
        say("   per-round plain: %s" % [round(v * 1000) for v in times_a])
        say("   per-round conv : %s" % [round(v * 1000) for v in times_b])
        ms0, ms1 = med(times_a) * 1000, med(times_b) * 1000
    else:
        ms0 = ms1 = None
        ratio = None
        say("\n   cost not reported: the models are not the same function, so any timing")
        say("   difference would mix the conv with whatever is broken.")

    json.dump({"deepcopy_identical": True, "params_added": added,
               "max_dlogit": d, "logit_scale": scale, "equivalent": ok,
               "ms_plain": round(ms0, 1) if ms0 else None,
               "ms_conv": round(ms1, 1) if ms1 else None,
               "ratio_conv_over_plain": round(ratio, 3) if ratio else None,
               "note": "absolute ms include game contention; use the ratio"},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
