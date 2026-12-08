"""2D plane rotation for the sea state (P4).

Splits the 128-d slot vector into 64 planes (2i, 2i+1). Each plane is rotated by its own
angle theta[..., i]. Real-valued implementation (cos/sin + per-plane multiply-add);
no complex dtype.

theta = lambda_rot * tanh(W_theta [S ; U])   with W_theta zero-init and lambda_rot init 0,
so at initialization theta == 0 and the rotation is the identity.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def rotate_planes(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (2i, 2i+1) of the last dim of x by theta[..., i].

    x: [..., D] with D even; theta: [..., D/2].
    Returns a tensor with the same shape as x.
    """
    if x.shape[-1] != theta.shape[-1] * 2:
        raise ValueError("x last dim %d != 2 * theta last dim %d"
                         % (x.shape[-1], theta.shape[-1]))
    shape = x.shape
    pairs = x.reshape(*shape[:-1], shape[-1] // 2, 2)
    x0 = pairs[..., 0]
    x1 = pairs[..., 1]
    c = torch.cos(theta)
    s = torch.sin(theta)
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return torch.stack([y0, y1], dim=-1).reshape(shape)


class RotationGate(nn.Module):
    """Predicts 64 plane angles from [S;U]; identity at init (lambda=0, W=0)."""

    def __init__(self, d_slot: int = 128):
        super().__init__()
        if d_slot % 2:
            raise ValueError("d_slot must be even")
        self.w_theta = nn.Linear(2 * d_slot, d_slot // 2, bias=False)
        nn.init.zeros_(self.w_theta.weight)
        self.lambda_rot = nn.Parameter(torch.zeros(1))

    def forward(self, S: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        return self.lambda_rot * torch.tanh(self.w_theta(torch.cat([S, U], dim=-1)))
