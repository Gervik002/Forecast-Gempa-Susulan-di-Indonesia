"""Minimal Kolmogorov-Arnold Network (B-spline edges + SiLU base), after Liu et al. (2024)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int, grid: int = 8, order: int = 3, lo: float = -1.0, hi: float = 1.0):
        super().__init__()
        h = (hi - lo) / grid
        knots = torch.arange(-order, grid + order + 1, dtype=torch.float32) * h + lo
        self.register_buffer("knots", knots.expand(d_in, -1).contiguous())
        self.order = order
        self.coef = nn.Parameter(torch.randn(d_in, d_out, grid + order) * 0.01)
        self.w_base = nn.Parameter(torch.randn(d_in, d_out) * (0.1 / d_in ** 0.5))

    def bsplines(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, d_in) -> (N, d_in, grid+order) B-spline basis via Cox-de Boor."""
        g = self.knots  # d_in, K
        x = x.unsqueeze(-1)
        b = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
        for k in range(1, self.order + 1):
            left = (x - g[:, : -(k + 1)]) / (g[:, k:-1] - g[:, : -(k + 1)]) * b[..., :-1]
            right = (g[:, k + 1:] - x) / (g[:, k + 1:] - g[:, 1:-k]) * b[..., 1:]
            b = left + right
        return b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.silu(x) @ self.w_base
        spl = torch.einsum("nik,iok->no", self.bsplines(x), self.coef)
        return base + spl

    def edge_function(self, i: int, o: int, xs: torch.Tensor) -> torch.Tensor:
        """phi_{i,o}(x) for interpretability plots."""
        X = torch.zeros(len(xs), self.coef.shape[0], device=xs.device)
        X[:, i] = xs
        b = self.bsplines(X)[:, i]
        return F.silu(xs) * self.w_base[i, o] + b @ self.coef[i, o]


class KAN(nn.Module):
    def __init__(self, widths: list[int], grid: int = 8):
        super().__init__()
        self.layers = nn.ModuleList(KANLayer(a, b, grid=grid) for a, b in zip(widths[:-1], widths[1:]))

    def forward(self, x):
        for i, l in enumerate(self.layers):
            x = l(x)
            if i < len(self.layers) - 1:
                x = torch.tanh(x)  # keep hidden activations inside the spline grid
        return x

    def smooth_penalty(self) -> torch.Tensor:
        """Second-difference penalty on spline coefficients (P-spline smoothness)."""
        return sum(((l.coef[..., 2:] - 2 * l.coef[..., 1:-1] + l.coef[..., :-2]) ** 2).sum() for l in self.layers)


class MLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)

    def smooth_penalty(self):
        return sum((p ** 2).sum() for p in self.parameters()) * 0.01
