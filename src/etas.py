"""ETAS family with physics-residual neural kernels.

lambda(t, x) = mu * u(x) + sum_j kappa(m_j, z_j) * g(t - t_j) * f(|x - x_j|^2 ; s(m_j, z_j), q)

  ETAS        : log kappa = log K + a (m - Mc)        ; g = Omori-Utsu ; log s = log D2 + gamma (m - Mc)
  ETAS-depth  : + beta * depth term in log kappa and log s  (parametric ablation)
  ETAS-MLP    : + MLP residuals (ablation: same idea, non-KAN)
  ETAS-KAN    : + KAN residuals on (m, depth) for kappa and s, and a bounded KAN correction of the Omori
                decay on log-time (ours). All temporal kernels are normalised numerically on (0, T_HIST].
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import MC, R_MAX, T_HIST
from kan import KAN, MLP

LOG_TMIN, LOG_TMAX, NG = math.log(1e-6), math.log(T_HIST), 3000


def feats(m: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    mt = ((m - MC) / 2.0 - 1.0).clamp(-1, 1)
    zt = (2 * torch.log1p(z) / math.log(701.0) - 1.0).clamp(-1, 1)
    return torch.stack([mt, zt], -1)


class HawkesETAS(nn.Module):
    def __init__(self, kind: str = "etas", spatial: bool = True, mu0: float = 0.5):
        super().__init__()
        self.kind, self.spatial = kind, spatial
        self.log_mu = nn.Parameter(torch.tensor(math.log(mu0)))
        self.log_K = nn.Parameter(torch.tensor(math.log(0.02)))
        self.alpha = nn.Parameter(torch.tensor(1.5))
        self.p_raw = nn.Parameter(torch.tensor(math.log(math.exp(0.1) - 1)))
        self.log_c = nn.Parameter(torch.tensor(math.log(0.01)))
        if spatial:
            self.log_D2 = nn.Parameter(torch.tensor(math.log(25.0)))
            self.gamma = nn.Parameter(torch.tensor(1.0))
            self.q_raw = nn.Parameter(torch.tensor(math.log(math.exp(0.5) - 1)))
        if kind == "etas_depth":
            self.beta_k = nn.Parameter(torch.tensor(0.0))
            self.beta_s = nn.Parameter(torch.tensor(0.0))
        elif kind == "etas_kan":
            self.res_k = KAN([2, 4, 1])
            self.res_g = KAN([1, 4, 1])
            self.res_s = KAN([2, 4, 1]) if spatial else None
        elif kind == "etas_mlp":
            self.res_k = MLP(2)
            self.res_g = MLP(1)
            self.res_s = MLP(2) if spatial else None
        self.register_buffer("log_tau", torch.linspace(LOG_TMIN, LOG_TMAX, NG))

    # ----- components -----
    def log_kappa(self, m, z):
        lk = self.log_K + self.alpha * (m - MC)
        if self.kind == "etas_depth":
            lk = lk + self.beta_k * feats(m, z)[:, 1]
        elif self.kind in ("etas_kan", "etas_mlp"):
            lk = lk + self.res_k(feats(m, z)).squeeze(-1)
        return lk

    def log_scale(self, m, z):
        ls = self.log_D2 + self.gamma * (m - MC)
        if self.kind == "etas_depth":
            ls = ls + self.beta_s * feats(m, z)[:, 1]
        elif self.kind in ("etas_kan", "etas_mlp"):
            ls = ls + self.res_s(feats(m, z)).squeeze(-1)
        return ls

    @property
    def p(self):
        return 1.0 + F.softplus(self.p_raw) + 1e-3

    @property
    def q(self):
        return 1.0 + F.softplus(self.q_raw) + 1e-3

    def g_table(self):
        """Returns (log g on grid, CDF on grid); g normalised on (0, T_HIST]."""
        tau = torch.exp(self.log_tau)
        c, p = torch.exp(self.log_c), self.p
        lg = torch.log(p - 1) + (p - 1) * torch.log(c) - p * torch.log(tau + c)
        if self.kind in ("etas_kan", "etas_mlp"):
            lt = (2 * (self.log_tau - LOG_TMIN) / (LOG_TMAX - LOG_TMIN) - 1).unsqueeze(-1)
            lg = lg + 2.0 * torch.tanh(self.res_g(lt).squeeze(-1))
        gv = torch.exp(lg)
        seg = 0.5 * (gv[1:] + gv[:-1]) * (tau[1:] - tau[:-1])
        cdf = torch.cat([gv[:1] * tau[:1], gv[:1] * tau[:1] + torch.cumsum(seg, 0)])
        Z = cdf[-1]
        return lg - torch.log(Z), cdf / Z

    @staticmethod
    def interp(table: torch.Tensor, log_x: torch.Tensor) -> torch.Tensor:
        u = (log_x.clamp(LOG_TMIN, LOG_TMAX) - LOG_TMIN) / (LOG_TMAX - LOG_TMIN) * (NG - 1)
        i0 = u.floor().long().clamp(0, NG - 2)
        w = u - i0
        return table[i0] * (1 - w) + table[i0 + 1] * w

    def G(self, cdf, x):
        """CDF of g at x >= 0 (x in days)."""
        out = self.interp(cdf, torch.log(x.clamp(min=1e-12)))
        out = torch.where(x <= math.exp(LOG_TMIN), cdf[0] * x / math.exp(LOG_TMIN), out)
        return torch.where(x >= T_HIST, torch.ones_like(out), out)

    # ----- log-likelihood -----
    def loglik(self, ev, pairs, u_bg, target, Ta, Tb):
        """ev: dict of tensors t,m,z (all events); pairs: dict i,j,dt,r2 (restricted to target i);
        u_bg: background spatial density at events; target: bool mask; [Ta, Tb) window in days."""
        lg, cdf = self.g_table()
        lk = self.log_kappa(ev["m"], ev["z"])
        mu = torch.exp(self.log_mu)
        i, j = pairs["i"], pairs["j"]
        log_c = lk[j] + self.interp(lg, torch.log(pairs["dt"]))
        if self.spatial:
            ls = self.log_scale(ev["m"], ev["z"])
            q = self.q
            log_c = log_c + torch.log(q - 1) - math.log(math.pi) - ls[j] - q * torch.log1p(pairs["r2"] / torch.exp(ls[j]))
        trig = torch.zeros(len(ev["t"]), device=lk.device).index_add_(0, i, torch.exp(log_c))
        bg = mu * (u_bg if self.spatial else torch.ones_like(u_bg))
        lam = (bg + trig)[target]
        # compensator
        t = ev["t"]
        src = (t < Tb) & (t > Ta - T_HIST)
        tj = t[src]
        mass_t = self.G(cdf, (Tb - tj).clamp(max=T_HIST)) - self.G(cdf, (Ta - tj).clamp(min=0))
        kap = torch.exp(lk[src])
        if self.spatial:
            s = torch.exp(ls[src])
            kap = kap * (1 - (1 + R_MAX ** 2 / s) ** (1 - self.q))
        comp = mu * (Tb - Ta) + (kap * mass_t).sum()
        ll = torch.log(lam).sum() - comp
        return ll, int(target.sum())

    def penalty(self):
        if self.kind in ("etas_kan", "etas_mlp"):
            nets = [self.res_k, self.res_g] + ([self.res_s] if self.spatial else [])
            return sum(n.smooth_penalty() for n in nets)
        return torch.zeros((), device=self.log_mu.device)
