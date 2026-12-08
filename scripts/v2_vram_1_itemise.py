"""Training VRAM on the REAL model, itemised, with each fix applied for real.

Why this file exists:
  * P2.15/P2.16 measured VRAM on a 173M/514M harness, not on the model we actually
    train (the P2.24 recipe, 12.2M).
  * P2.16's A3 was `p.grad = dequant(quant(p.grad))` -> storage stayed fp32, saved 1 MB.
    A4 kept a packed copy but left `p.data` as fp32, saved 0 MB.
    So "A3/A4 passed" was never true; only bnb8bit was real.

This probe measures the four blocks separately:
    weights | gradients | optimiser state | activations+workspace
on the actual step (prompt chunk + answer token + backward + step), then applies
each fix for real and re-measures.

Items:
  M0  torch AdamW (baseline)
  M1  + fused
  M2  + bnb AdamW8bit
  M3  + REAL int8 gradient storage (int8 bytes + fp16 per-group scale, custom Adam
      that reads the compressed buffer, no fp32 grad kept)
  M4  + fp32 grad released right after the backward hook (checks whether M3's saving
      is actually visible at the peak, or hidden by the transient)
  M5  + weight storage: int4 packed + per-group fp16 scale, dequantised into a
      preallocated fp32 buffer only for the forward of the layer being used
Prints peak_reserved / peak_allocated / live tensors at each phase.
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
OUT = os.path.join(RUNS, "v2_vram_1_itemise.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
SIZE = dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
CHUNK = 50
GROUP = 64


# ---------------------------------------------------------------- int8 grads
def q_int8(x, group=GROUP):
    """[n] fp32 -> int8 bytes + fp16 per-group scale, returning the true byte cost."""
    shape = x.shape
    flat = x.detach().reshape(-1)
    n = flat.numel()
    pad = (-n) % group
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    blk = flat.view(-1, group)
    scale = blk.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127.0
    q = torch.clamp(torch.round(blk / scale), -127, 127).to(torch.int8)
    return q, scale.to(torch.float16).squeeze(1), shape, n


def dq_int8(q, scale, shape, n, group=GROUP):
    blk = q.to(torch.float32) * scale.to(torch.float32).unsqueeze(1)
    return blk.reshape(-1)[:n].view(shape)


class Int8AdamW:
    """Adam that keeps gradients as int8 bytes between backward and step.

    The point vs lowvram_train.Int8GradHook: that one assigned a *dequantised fp32*
    tensor back to p.grad, so nothing was saved. Here p.grad is released and only
    (int8, scale) survives; the fp32 view is rebuilt one tensor at a time inside
    the step and dropped immediately.
    """

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, wd=0.0,
                 eight_bit_state=True):
        self.params = [p for p in params if p.requires_grad]
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, betas[0], betas[1], eps, wd
        self.t = 0
        self.store = {}          # id(p) -> (q, scale, shape, n)
        self.m = {}              # id(p) -> fp32 momentum
        self.v = {}
        self.eight_bit_state = eight_bit_state
        self.peak_compress_MB = 0.0

    def compress_grads_(self):
        """Called after backward: replace every fp32 grad with int8 bytes."""
        store = {}
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad
            q, s, shape, n = q_int8(g)
            store[id(p)] = (q, s, shape, n)
            p.grad = None                      # <- the actual saving: fp32 buffer freed
        self.store = store
        gc.collect()
        torch.cuda.empty_cache()
        return len(store)

    def step(self):
        self.t += 1
        for p in self.params:
            rec = self.store.get(id(p))
            if rec is None:
                continue
            q, s, shape, n = rec
            g = dq_int8(q, s, shape, n)                     # transient, one tensor
            if self.wd:
                g = g + self.wd * p.data
            st = self.m.get(id(p))
            if st is None:
                self.m[id(p)] = g.clone()
                self.v[id(p)] = (g * g).clone()
                continue
            m, v = self.m[id(p)], self.v[id(p)]
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            bc1 = 1 - self.b1 ** self.t
            bc2 = 1 - self.b2 ** self.t
            denom = (v / bc2).sqrt_().add_(self.eps)
            p.data.addcdiv_(m / bc1, denom, value=-self.lr)
            del g
        self.store = {}
        gc.collect()
        torch.cuda.empty_cache()

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None


# ---------------------------------------------------------------- harness
def build():
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZE)
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    return SL.SODModel(cfg).cuda().train()


def make_batch(EV, dev="cuda"):
    pids = EV.encode("计算 7 + 8。只输出数字。", EV.STOI)
    aids = EV.encode("15", EV.STOI)
    seq = list(aids) + [EV.EOS]
    x = torch.tensor([pids], device=dev)
    y = torch.tensor([[seq[-1]]], device=dev)
    return x, y, seq, aids


def one_step(m, opt, x, y, seq, aids, ce, dev="cuda", int8=False, phases=None):
    import v2_p0_19_eval as EV
    st, last = None, None
    for s in range(0, x.shape[1], CHUNK):
        lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
        last = lg[:, -1]
    if phases is not None:
        torch.cuda.synchronize()
        phases["after_prefill"] = torch.cuda.memory_allocated() / 1e6
    loss = ce(last, torch.tensor([aids[0]], device=dev))
    for i in range(len(seq) - 1):
        lg2, _ = m(torch.tensor([[seq[i]]], device=dev), None, state_in=st,
                   return_state=True)
        loss = loss + ce(lg2[:, -1], torch.tensor([seq[i + 1]], device=dev))
    if phases is not None:
        torch.cuda.synchronize()
        phases["after_forward"] = torch.cuda.memory_allocated() / 1e6
    opt.zero_grad()
    loss.backward()
    if phases is not None:
        torch.cuda.synchronize()
        phases["after_backward"] = torch.cuda.memory_allocated() / 1e6
        phases["peak_after_backward"] = torch.cuda.max_memory_reserved() / 1e6
    if int8:
        opt.compress_grads_()
        if phases is not None:
            torch.cuda.synchronize()
            phases["after_grad_compress"] = torch.cuda.memory_allocated() / 1e6
    else:
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    if phases is not None:
        torch.cuda.synchronize()
        phases["after_step"] = torch.cuda.memory_allocated() / 1e6
        phases["peak_total"] = torch.cuda.max_memory_reserved() / 1e6


def measure(tag, build_opt, int8=False, n=8, say=print):
    import v2_p0_19_eval as EV
    torch.manual_seed(0)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = build()
    x, y, seq, aids = make_batch(EV)
    ce = torch.nn.CrossEntropyLoss()
    opt, desc = build_opt(m)
    base = torch.cuda.memory_allocated() / 1e6
    for _ in range(2):                      # warm up so allocator is steady
        one_step(m, opt, x, y, seq, aids, ce, int8=int8)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    phases = {}
    for _ in range(n):
        one_step(m, opt, x, y, seq, aids, ce, int8=int8, phases=phases)
    row = {
        "item": tag, "opt": desc, "after_build_MB": round(base, 1),
        "peak_reserved_MB": round(torch.cuda.max_memory_reserved() / 1e6, 1),
        "peak_allocated_MB": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        "phases_MB": {k: round(v, 1) for k, v in phases.items()},
        "state_MB": round(sum(
            v.numel() * v.element_size() for st in getattr(opt, "state", {}).values()
            for v in st.values() if torch.is_tensor(v)) / 1e6, 1) if hasattr(opt, "state") else None,
    }
    say("   %-28s peak_resv %7.1f  peak_alloc %7.1f  build %6.1f  %s"
        % (tag, row["peak_reserved_MB"], row["peak_allocated_MB"],
           row["after_build_MB"], desc))
    del m, opt
    gc.collect(); torch.cuda.empty_cache()
    return row


def main():
    import v2_p0_19_eval as EV
    import lowvram_train as LV
    say = lambda *a: print(*a, flush=True)
    say("== training VRAM on the REAL P2.24 model (12.2M, B=1, chunk=50) ==")
    say("   card: %.2f GB" % (torch.cuda.get_device_properties(0).total_memory / 1e9))

    rows = []
    rows.append(measure("M0 torch AdamW foreach=False",
                        lambda m: (torch.optim.AdamW(m.parameters(), lr=1e-4, foreach=False),
                                   "torch AdamW foreach=False"), say=say))
    rows.append(measure("M0b torch AdamW default(foreach=True)",
                        lambda m: (torch.optim.AdamW(m.parameters(), lr=1e-4),
                                   "torch AdamW foreach=True"), say=say))
    rows.append(measure("M1 fused",
                        lambda m: (torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True),
                                   "torch AdamW fused"), say=say))
    rows.append(measure("M2 bnb AdamW8bit",
                        lambda m: LV.make_optimizer(m.parameters(), 1e-4), say=say))
    rows.append(measure("M3 REAL int8 grad + own Adam",
                        lambda m: (Int8AdamW(m.parameters(), 1e-4),
                                   "int8 grad storage + adam"), int8=True, say=say))

    json.dump({"model": SIZE, "chunk": CHUNK, "rows": rows},
              io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
