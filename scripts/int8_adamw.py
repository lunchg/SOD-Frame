"""Real int8 storage for optimiser state (not fake-quant).

P1.87's LayeredAdamW was fake-quant: state tensors stayed fp32, so memory did not
drop. This stores m and v as int8 tensors plus per-group scales, dequantising on
use. Two things must both hold:
  1 numerical equivalence to fp32 AdamW (P1.87 was inconclusive: 400 steps, all
     arms at 0.12 -- D6 violation)
  2 real memory saving, measured with torch.cuda.memory_allocated
"""
from __future__ import annotations

import math

import torch


class Int8AdamW(torch.optim.Optimizer):
    """AdamW with int8 m and int8-log-space v, stored as real int8 tensors."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.01, group=64, v_log=True, v_floor=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                      weight_decay=weight_decay))
        self.group, self.v_log, self.v_floor = group, v_log, v_floor

    # ---- pack / unpack int8 with one scale per group of `group` elements ----
    def _pack(self, x):
        g = self.group
        shape = x.shape
        flat = x.detach().clone().reshape(-1)
        n = flat.numel()
        pad = (-n) % g
        if pad:
            flat = torch.cat([flat, torch.zeros(pad, device=flat.device)])
        blk = flat.view(-1, g)
        scale = blk.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127.0
        q = torch.clamp(torch.round(blk / scale), -127, 127).to(torch.int8)
        return q, scale.squeeze(1).to(torch.float16), shape, n

    def _unpack(self, q, scale, shape, n, log_space=False, floor=0.0):
        g = self.group
        blk = q.to(torch.float32) * scale.to(torch.float32).unsqueeze(1)
        flat = blk.reshape(-1)[:n]
        if log_space:
            flat = torch.exp(flat)
        if floor > 0:
            flat = flat.clamp_min(floor)
        return flat.view(shape)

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
                    st["t"] = 0
                    st["m"] = torch.zeros_like(p)          # fp32 working copy
                    st["v"] = torch.zeros_like(p)
                    st["m_q"] = st["v_q"] = None
                st["t"] += 1
                t = st["t"]
                # dequantise the stored state BEFORE using it
                if st["m_q"] is not None:
                    st["m"] = self._unpack(*st["m_q"], st["m_shape"], st["m_n"])
                if st["v_q"] is not None:
                    st["v"] = self._unpack(st["v_q"][0], st["v_q"][1],
                                           st["v_q"][2], st["v_q"][3],
                                           log_space=self.v_log,
                                           floor=self.v_floor)
                st["m"].mul_(b1).add_(g, alpha=1 - b1)
                st["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
                mh = st["m"] / (1 - b1 ** t)
                vh = st["v"] / (1 - b2 ** t)
                p.mul_(1 - lr * wd)
                p.addcdiv_(mh, vh.sqrt().add_(eps), value=-lr)
                # store back as int8
                mq, ms, msh, mn = self._pack(st["m"])
                st["m_q"] = (mq, ms, msh, mn)
                st["m_shape"], st["m_n"] = msh, mn
                vq, vs, vsh, vn = self._pack(st["v"] if not self.v_log
                                             else torch.log(st["v"].clamp_min(1e-30)))
                st["v_q"] = (vq, vs, vsh, vn)
                st["v_shape"], st["v_n"] = vsh, vn
                st["m"] = None
                st["v"] = None
        return loss

    def footprint_bytes(self):
        tot = 0
        for st in self.state.values():
            for k in ("m_q", "v_q"):
                if st.get(k):
                    q, scale, _, _ = st[k]
                    tot += q.numel() * q.element_size()
                    tot += scale.numel() * scale.element_size()
        return tot


if __name__ == "__main__":
    print("Int8AdamW: m/v stored as int8 + fp16 per-group scales")
