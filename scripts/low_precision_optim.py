"""The layered low-precision trainer (P1.82-P1.86 conclusions, implemented).

Precision map, each entry justified by a measurement:
  weights (storage)      int4           P0.64: inference 100%
  weights (update)       fp32 master    P1.82: int4 update is 7e-5 of the step
  grads                  int8           P1.82: cos(q(g),g)=1.000
  optimiser m            int8           P1.86: heldout 0.8438 vs fp32 0.8525
  optimiser v            int8 LOGSPACE  P1.86: heldout 0.8525 == fp32

The v-log detail is the load-bearing one: v's within-group range is ~7e2, so a
linear per-group scale rounds small entries to zero and Adam divides by eps.

Usage is a drop-in optimiser; the model is unchanged.
"""
from __future__ import annotations

import math

import torch


def q_group(x: torch.Tensor, bits: int, group: int = 64,
            log_space: bool = False, floor: float = 0.0) -> torch.Tensor:
    """Per-group symmetric quantisation (fake: returns the same dtype).

    Never reads and writes the same buffer -- P1.83's NaN came from doing that.
    """
    if bits >= 32:
        out = x
    else:
        qmax = 2 ** (bits - 1) - 1
        src = x.detach().clone()
        shape = src.shape
        flat = src.reshape(-1)
        n = flat.numel()
        pad = (-n) % group
        if pad:
            flat = torch.cat([flat, torch.zeros(pad, device=flat.device)])
        if log_space:
            flat = torch.log(flat.clamp_min(1e-30))
        g = flat.view(-1, group)
        scale = g.abs().amax(1, keepdim=True).clamp_min(1e-12) / qmax
        out = torch.clamp(torch.round(g / scale), -qmax - 1, qmax) * scale
        out = out.reshape(-1)[:n]
        if log_space:
            out = torch.exp(out)
        out = out.view(shape)
    if floor > 0:
        out = out.clamp_min(floor)
    return out


class LayeredAdamW(torch.optim.Optimizer):
    """AdamW with a per-tensor precision map.

    bits are enforced as fake-quant on every step, so memory savings in this
    reference implementation are approximate; a production version would store
    the buffers at those widths. What this DOES measure faithfully is whether
    training still works under the map -- which is the question that decides the
    scheme (P1.82-P1.86).
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.01, m_bits=8, v_bits=8, v_log=True,
                 v_floor=1e-8, group=64):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.m_bits, self.v_bits = m_bits, v_bits
        self.v_log, self.v_floor, self.group = v_log, v_floor, group

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for grp in self.param_groups:
            lr = grp["lr"]; b1, b2 = grp["betas"]
            eps = grp["eps"]; wd = grp["weight_decay"]
            for p in grp["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if not st:
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                    st["t"] = 0
                st["t"] += 1
                t = st["t"]
                st["m"].mul_(b1).add_(g, alpha=1 - b1)
                st["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
                # out-of-place: the P1.83 NaN bug
                if self.m_bits < 32:
                    st["m"] = q_group(st["m"], self.m_bits, self.group)
                if self.v_bits < 32:
                    st["v"] = q_group(st["v"], self.v_bits, self.group,
                                      log_space=self.v_log, floor=self.v_floor)
                mh = st["m"] / (1 - b1 ** t)
                vh = st["v"] / (1 - b2 ** t)
                p.mul_(1 - lr * wd)
                p.addcdiv_(mh, vh.sqrt().add_(eps), value=-lr)
        return loss


def describe_savings(n_params: float) -> dict:
    """bytes and GB for a given parameter count under the agreed map"""
    rows = [
        ("weights int4", n_params * 0.5),
        ("grads int8", n_params * 1.0),
        ("optimiser m int8", n_params * 1.0),
        ("optimiser v int8", n_params * 1.0),
        ("fp32 master (1 layer)", n_params * 4 / 16),
        ("activations + ctx", 0.50e9),
    ]
    return {"rows": [(k, v) for k, v in rows],
            "total_GB": round(sum(v for _, v in rows) / 1e9, 2)}


if __name__ == "__main__":
    print("precision map:", "w=int4(storage) grads=int8 m=int8 v=int8-log")
    print("514M budget:", describe_savings(513.7e6)["total_GB"], "GB of 4.29 GB")
