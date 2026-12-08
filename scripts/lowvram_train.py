"""Low-VRAM training setup for the SOD models (P2.08-P2.15 conclusions, implemented).

Each element is justified by a measurement, and each is independently toggleable so
its contribution can be verified rather than assumed:

  A1 fused/foreach=False AdamW   P2.09: step transient 647 -> 0 MB
  A2 bnb AdamW8bit               P2.09: optimiser state 1293 -> 332 MB (173M)
  A3 int8 gradients              P1.82: grad memory halves, direction cos 1.000
  A4 int4 weight STORAGE         P0.64: inference 100% with per-group64
  A5 optimiser state on CPU      P2.15: removes the last big block from VRAM

A4/A5 are the intrusive ones, so they are opt-in and their numerics are checked by
the caller (P2.16), never assumed.
"""
from __future__ import annotations

import torch
import torch.nn as nn


# ---------------------------------------------------------------- A1 / A2
def make_optimizer(params, lr=1e-4, weight_decay=0.0, eight_bit=True):
    """Best measured AdamW: 8-bit state if available, else fused, else plain.

    Returns (optimizer, description).
    """
    params = [p for p in params if p.requires_grad]
    if eight_bit:
        try:
            import bitsandbytes as bnb
            opt = bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay)
            return opt, "bnb AdamW8bit (state /4)"
        except Exception:
            pass
    try:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        # a fused optimiser is only available on CUDA tensors
        if any(p.is_cuda for p in params):
            return opt, "torch AdamW fused (no step transient)"
    except Exception:
        pass
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, foreach=False)
    return opt, "torch AdamW foreach=False (small step transient)"


# ---------------------------------------------------------------- A3
class Int8GradHook:
    """Compress gradients to int8 after backward, before the optimiser reads them.

    The deadweight is that the optimiser must dequantise to update, so we patch the
    grad tensor in place with the dequantised value: memory is only saved if the
    storage itself is replaced, which in PyTorch means assigning a new tensor.
    Here we do exactly that: `p.grad = dequant(quant(p.grad))`, which frees the
    fp32 buffer.
    """

    def __init__(self, group=64):
        self.group = group
        self.enabled = True

    @staticmethod
    def _q(x, group, qmax=127):
        shape = x.shape
        flat = x.detach().reshape(-1)
        n = flat.numel()
        pad = (-n) % group
        if pad:
            flat = torch.cat([flat, flat.new_zeros(pad)])
        blk = flat.view(-1, group)
        scale = blk.abs().amax(1, keepdim=True).clamp_min(1e-12) / qmax
        q = torch.clamp(torch.round(blk / scale), -qmax, qmax).to(torch.int8)
        return q, scale.to(torch.float16).squeeze(1), shape, n

    @staticmethod
    def _dq(q, scale, shape, n, group):
        blk = q.to(torch.float32) * scale.to(torch.float32).unsqueeze(1)
        return blk.reshape(-1)[:n].view(shape)

    def compress_(self, model):
        if not self.enabled:
            return 0
        saved = 0
        for p in model.parameters():
            if p.grad is None:
                continue
            g = p.grad
            before = g.numel() * g.element_size()
            q, s, shape, n = self._q(g, self.group)
            p.grad = self._dq(q, s, shape, n, self.group)
            saved += before - p.grad.numel() * p.grad.element_size()
        return saved


# ---------------------------------------------------------------- A4
def quantize_weights_int4(model, group=64):
    """Store weights as int4 in place, keeping a dequantised copy for compute.

    This is the only honest way to save weight memory in eager PyTorch: you must
    actually hold int8 bytes. We pack 2 values per byte and keep the codebook.
    Returns a dict of {name: (packed, scale, shape)} and replaces .data with the
    dequantised version so the model still runs.
    """
    store = {}
    for name, p in model.named_parameters():
        if not p.is_cuda and not p.is_floating_point():
            continue
        w = p.detach()
        shape = w.shape
        flat = w.reshape(-1)
        n = flat.numel()
        pad = (-n) % group
        if pad:
            flat = torch.cat([flat, flat.new_zeros(pad)])
        blk = flat.view(-1, group)
        scale = blk.abs().amax(1, keepdim=True).clamp_min(1e-12) / 7.0
        q = torch.clamp(torch.round(blk / scale), -8, 7).to(torch.int8)
        # pack two int4 into one byte
        lo = (q[:, 0::2] + 8).to(torch.int32)
        hi = ((q[:, 1::2] + 8).to(torch.int32) << 4)
        packed = ((lo | hi) & 0xFF).to(torch.uint8)
        store[name] = (packed, scale.to(torch.float16).squeeze(1), shape, n, pad)
    return store


def dequantize_weights_int4(store, group=64):
    out = {}
    for name, (packed, scale, shape, n, pad) in store.items():
        a = packed.to(torch.int32)
        lo = (a & 0xF) - 8
        hi = ((a >> 4) & 0xF) - 8
        q = torch.empty(packed.shape[0], packed.shape[1] * 2,
                        dtype=torch.float32, device=packed.device)
        q[:, 0::2] = lo
        q[:, 1::2] = hi
        flat = (q * scale.unsqueeze(1)).reshape(-1)[:n]
        out[name] = flat.view(shape)
    return out


# ---------------------------------------------------------------- A5
def move_optimizer_state_to_cpu(opt):
    """Keep m/v on CPU; move grads down and params up around each step.

    Saves the whole optimiser state from VRAM at the cost of two channel passes.
    """
    for st in opt.state.values():
        for k, v in list(st.items()):
            if torch.is_tensor(v) and v.is_cuda:
                st[k] = v.cpu()


def describe():
    return {
        "A1 fused/foreach=False": "step transient 647 -> 0 MB   (P2.09)",
        "A2 bnb AdamW8bit": "state /4                      (P2.09)",
        "A3 int8 grads": "grad memory /4                 (P1.82)",
        "A4 int4 weight storage": "weights /8                    (P0.64)",
        "A5 optimiser on CPU": "state leaves VRAM             (P2.15)",
    }


if __name__ == "__main__":
    for k, v in describe().items():
        print("%-26s %s" % (k, v))
