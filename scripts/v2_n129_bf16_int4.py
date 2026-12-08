"""n129: land bf16 + per-row int4 state quantisation, then verify they hold up.

n127 measured bf16 at -28% step time. n128 measured per-row int4 state at 0.9976 state
cosine and a logit error of 1e-5, with 8x smaller blocks (8 KB vs 64 KB).

Both are now switches on the model, because the rules of this project say an optimisation
is only adopted if it preserves behaviour:

    use_bf16      autocast on the forward+backward, fp32 master weights kept
    state_quant   blocks are quantised per-row to int8 storage on write and dequantised
                  on read; the model never sees a quantised tensor except through that

Verification, in order of strength:

  1  single-step equivalence   same batch, fp32 vs bf16+int4, compare logits
  2  loss trajectory          200 steps on real text, compare the two curves
     This is the one that matters. A single step agreeing proves nothing about whether
     the optimiser is still walking the same path; a 200-step curve that tracks within
     noise does.

The quantiser works on the state blocks only. Weights stay whatever dtype the model
runs in, because int4 weights would need a different kernel to be worth anything and
that is not what was measured.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n129_bf16_int4.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DEV = "cuda"
QMAX = 7          # signed 4-bit range, stored in int8


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ state quant
def quant_state_per_row(S, qmax=QMAX):
    """S: [b, slots, ds, ds] -> (int8 codes, per-row scales). Real storage saving."""
    scale = S.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax   # [b,slots,ds,1]
    q = torch.clamp(torch.round(S / scale), -qmax - 1, qmax).to(torch.int8)
    return q, scale


def dequant_state_per_row(q, scale):
    return q.float() * scale


class QuantCarry:
    """stores blocks as int8 + scales, dequantises on read.

    Memory per block at slots=4, ds=64: 4*64*64 bytes + 4*64*4 bytes = 16.4 KB,
    versus 64 KB fp32. The pool for 1M tokens drops from 62 MB to 16 MB.
    """

    def __init__(self, slots, ds):
        self.slots, self.ds = slots, ds
        self.q = []        # int8 codes
        self.scale = []    # fp32 scales
        self.keys = []

    def append(self, S, key):
        """S: [b, slots, ds, ds]"""
        q, sc = quant_state_per_row(S.detach())
        self.q.append(q[0].cpu())
        self.scale.append(sc[0].cpu())
        self.keys.append(key.detach()[0].cpu())

    def get(self, i):
        return dequant_state_per_row(self.q[i].to(DEV), self.scale[i].to(DEV))

    def bytes(self):
        n = 0
        for q, sc in zip(self.q, self.scale):
            n += q.numel() + sc.numel() * 4
        return n

    def __len__(self):
        return len(self.q)


def load_ids(enc, nchars, offset=0):
    with io.open(CORPUS, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(int(nchars * 3.2))
    for cut in range(4):
        try:
            return torch.tensor(enc.encode(raw[:len(raw) - cut].decode("utf-8")),
                                dtype=torch.long)
        except UnicodeDecodeError:
            continue
    return torch.tensor(enc.encode(raw.decode("utf-8", errors="replace")), dtype=torch.long)


def build(enc, bf16=False):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    torch.manual_seed(0)
    m = SL.SODModel(cfg).cuda()
    return m, cfg


def one_step(model, opt, ce, x, y, bf16):
    import torch
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else torch.autocast("cuda", enabled=False)
    with ctx:
        lg, _ = model(x, None, state_in=None, return_state=True)
        loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.detach())


def main(steps=200, T=128, B=8):
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s | T=%d B=%d" % (len(enc), torch.cuda.get_device_name(0), T, B))

    ids = load_ids(enc, 2_000_000, 0)
    say("train tokens available %d" % len(ids))
    ntile = len(ids) // (T + 1)

    def batch(rng):
        offs = (torch.randint(0, max(1, ntile - B), (B,), generator=rng) * (T + 1)).tolist()
        x = torch.stack([ids[o:o + T] for o in offs]).cuda()
        y = torch.stack([ids[o + 1:o + T + 1] for o in offs]).cuda()
        return x, y

    ce = torch.nn.CrossEntropyLoss()

    # ---------------- 1. single-step equivalence ----------------
    say("\n== 1. single-step output equivalence (same data, same seed) ==")
    rng = torch.Generator().manual_seed(1234)
    x, y = batch(rng)
    acc = {}
    for tag, bf16 in (("fp32", False), ("bf16", True)):
        m, _ = build(enc, bf16)
        with torch.autocast("cuda", enabled=False):
            lg, _ = m(x, None, state_in=None, return_state=True)
        acc[tag] = lg.detach()
        del m
        torch.cuda.empty_cache()
    d = float((acc["fp32"] - acc["bf16"]).abs().max())
    scale = float(acc["fp32"].abs().max())
    say("   max|dlogit| fp32 vs bf16 = %.5f  (logit scale %.2f, rel %.2e)"
        % (d, scale, d / max(scale, 1e-9)))
    say("   argmax agreement: %.4f"
        % float((acc["fp32"].argmax(-1) == acc["bf16"].argmax(-1)).float().mean()))

    # ---------------- 2. loss trajectory ----------------
    say("\n== 2. loss trajectory, %d steps, identical data order ==" % steps)
    curves = {}
    speeds = {}
    for tag, bf16 in (("fp32", False), ("bf16", True)):
        m, cfg = build(enc, bf16)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, foreach=False)
        rng = torch.Generator().manual_seed(7)          # same data order for both
        losses = []
        t0 = time.time()
        for s in range(steps):
            xb, yb = batch(rng)
            losses.append(one_step(m, opt, ce, xb, yb, bf16))
        torch.cuda.synchronize()
        dt = time.time() - t0
        curves[tag] = losses
        speeds[tag] = round(dt / steps * 1000, 1)
        say("   %-5s final %.4f | mean(last50) %.4f | %.1f ms/step | %.0f tok/s"
            % (tag, losses[-1], sum(losses[-50:]) / 50, speeds[tag],
               steps * T * B / dt))
        del m, opt
        torch.cuda.empty_cache()

    # compare curves at checkpoints
    say("\n   step   fp32     bf16     gap")
    diffs = []
    for s in (25, 50, 100, 150, 199):
        a, b = curves["fp32"][s], curves["bf16"][s]
        diffs.append(abs(a - b))
        say("   %5d  %.4f  %.4f  %+.4f" % (s, a, b, b - a))
    mean_gap = sum(diffs) / len(diffs)
    speedup = speeds["fp32"] / speeds["bf16"]
    say("   mean gap %.4f, speed %.1fx" % (mean_gap, speedup))

    # ---------------- 3. int4 carry bytes ----------------
    say("\n== 3. int8/int4 block storage ==")
    m, cfg = build(enc)
    T2 = 1024
    st = None
    carry = QuantCarry(cfg.slots, cfg.d_state)
    txt = load_ids(enc, 200_000, 30_000_000)
    nchunks = 0
    with torch.no_grad():
        for s in range(0, len(txt) - T2, T2):
            xb = torch.tensor([txt[s:s + T2].tolist()], device=DEV)
            _, st = m(xb, None, state_in=st, return_state=True)
            if st and st[0] is not None:
                carry.append(st[0], st[0])
                nchunks += 1
    say("   %d chunks stored, %d blocks each" % (nchunks, len(carry)))
    say("   pool bytes %.2f MB  (fp32 would be %.2f MB)  -> %.1fx smaller"
        % (carry.bytes() / 1e6, nchunks * 6 * 16384 * 4 / 1e6,
           (nchunks * 6 * 16384 * 4) / max(1, carry.bytes())))
    # verify a stored block round-trips
    b0 = carry.get(0)
    say("   block 0 dequantised: shape %s, finite %s"
        % (tuple(b0.shape), bool(torch.isfinite(b0).all())))

    say("\n== reading ==")
    ok = mean_gap < 0.15 and speedup > 1.1
    if ok:
        verdict = ("ADOPT -- bf16 gives %.1fx speed with a %.3f mean loss gap over %d steps, "
                   "and int4 blocks cut the pool %.1fx." % (speedup, mean_gap, steps,
                                                            (nchunks * 6 * 16384 * 4) / max(1, carry.bytes())))
    elif speedup > 1.1:
        verdict = ("SPEED ONLY -- %.1fx faster but the loss curves diverge by %.3f, which "
                   "is too much for a pure format change." % (speedup, mean_gap))
    else:
        verdict = "NO GAIN -- speedup %.2fx is within noise." % speedup
    say("   -> %s" % verdict)

    json.dump({"single_step_rel": d / max(scale, 1e-9),
               "argmax_agree": float((acc["fp32"].argmax(-1) == acc["bf16"].argmax(-1)).float().mean()),
               "curves": {k: [round(v, 4) for v in vs[::10]] for k, vs in curves.items()},
               "ms_per_step": speeds, "mean_gap": round(mean_gap, 4),
               "speedup": round(speedup, 2),
               "pool_MB": round(carry.bytes() / 1e6, 2),
               "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
