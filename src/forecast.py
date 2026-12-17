"""Operational-style aftershock count forecasts by branching simulation (CSEP-like N-test + log score).

For every M>=6.5 mainshock in the test period: forecast the number of M>=Mc events within R km of the
epicentre in (t_issue, t_issue + H], issued (a) ~10 s after the mainshock and (b) 1 day after it.
Usage: python src/forecast.py --nsim 2000
"""
from __future__ import annotations

import argparse
import json
import logging
import math

import numpy as np
import pandas as pd
import torch

from data import MC, PERIODS, ROOT, T_HIST, days, load_catalog, window_mask
from etas import HawkesETAS
from fit import AREA_KM2

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)
R_FC, MMAX = 150.0, 9.0


class Sim:
    def __init__(self, model: HawkesETAS, b_value: float, bg_frac_disc: float):
        self.m = model.eval()
        with torch.no_grad():
            lg, cdf = model.g_table()
        self.cdf = cdf.cpu().numpy().astype(np.float64)
        self.log_tau = model.log_tau.cpu().numpy()
        self.mu = float(torch.exp(model.log_mu))
        self.q = float(model.q)
        self.b = b_value
        self.bg_disc = bg_frac_disc

    def G(self, x):
        x = np.asarray(x, dtype=np.float64)
        out = np.interp(np.log(np.clip(x, 1e-12, None)), self.log_tau, self.cdf)
        out = np.where(x <= 1e-6, self.cdf[0] * x / 1e-6, out)
        return np.where(x >= T_HIST, 1.0, out)

    def Ginv(self, u):
        return np.exp(np.interp(u, self.cdf, self.log_tau))

    def kappa_scale(self, m, z):
        with torch.no_grad():
            mt = torch.as_tensor(m, dtype=torch.float32, device="cuda")
            zt = torch.as_tensor(z, dtype=torch.float32, device="cuda")
            return (torch.exp(self.m.log_kappa(mt, zt)).cpu().numpy().astype(np.float64),
                    torch.exp(self.m.log_scale(mt, zt)).cpu().numpy().astype(np.float64))

    def gr(self, rng, n):
        beta = self.b * math.log(10)
        u = rng.random(n)
        return MC - np.log(1 - u * (1 - math.exp(-beta * (MMAX - MC)))) / beta

    def run(self, rng, hist, t_issue, H, cx, cy, nsim, boost=None):
        """hist: arrays (t, x, y, m, z) of events before t_issue. boost: per-history-event productivity
        multiplier (sequence-specific), inherited by all simulated descendants. Returns counts (nsim,)."""
        t, x, y, m, z = hist
        kap, sc = self.kappa_scale(m, z)
        bst = np.ones(len(t)) if boost is None else np.asarray(boost, dtype=np.float64)
        kap = kap * bst
        lo, hi = self.G(t_issue - t), self.G(t_issue + H - t)
        lam0 = kap * (hi - lo)
        counts = np.zeros(nsim, dtype=np.int64)
        for s in range(nsim):
            n = rng.poisson(self.mu * H * self.bg_disc)  # background events inside the disc
            par = (t, x, y, z, lo, hi, bst, sc)
            nk = rng.poisson(lam0)
            gen = 0
            while nk.sum() > 0 and gen < 50:
                rep = np.repeat(np.arange(len(nk)), nk)
                pt, px, py, pz, plo, phi, pb, psc = (a[rep] for a in par)
                tt = pt + self.Ginv(plo + rng.random(len(rep)) * (phi - plo))
                r = np.sqrt(psc * ((1 - rng.random(len(rep))) ** (1 / (1 - self.q)) - 1))
                th = rng.random(len(rep)) * 2 * np.pi
                xx, yy = px + r * np.cos(th), py + r * np.sin(th)
                mm = self.gr(rng, len(rep))
                n += int((((xx - cx) ** 2 + (yy - cy) ** 2) <= R_FC ** 2).sum())
                k2, s2 = self.kappa_scale(mm, pz)
                lo2, hi2 = np.zeros(len(rep)), self.G(t_issue + H - tt)
                # boost applies to observed sequence events only (sequence productivity anomaly);
                # simulated descendants use the base kernel, keeping the process subcritical
                par = (tt, xx, yy, pz, lo2, hi2, np.ones(len(rep)), s2)
                nk = rng.poisson(k2 * hi2)
                if n > 200000:
                    break
                gen += 1
            counts[s] = n
        return counts


def b_value(m):
    return math.log10(math.e) / (m.mean() - (MC - 0.05))  # Aki-Utsu with binning correction


def scores(counts, obs):
    pmf = np.bincount(counts, minlength=obs + 1) / len(counts)
    p_obs = max(pmf[obs] if obs < len(pmf) else 0.0, 1.0 / (10 * len(counts)))
    return {"mean": float(counts.mean()), "q025": float(np.quantile(counts, 0.025)), "q975": float(np.quantile(counts, 0.975)),
            "obs": int(obs), "logscore": float(math.log(p_obs)), "delta1": float((counts >= obs).mean()),
            "delta2": float((counts <= obs).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsim", type=int, default=2000)
    ap.add_argument("--kinds", nargs="+", default=["etas", "etas_depth", "etas_mlp", "etas_kan"])
    ap.add_argument("--mmin", type=float, default=6.5)
    a = ap.parse_args()
    cat = load_catalog()
    tr = window_mask(cat, "train")
    bval = b_value(cat.m[tr])
    u_ev = np.load(ROOT / "results" / "bg_density.npy")
    test = window_mask(cat, "test")
    mains = np.where(test & (cat.m >= a.mmin))[0]
    logger.info("b-value %.3f | %d mainshocks", bval, len(mains))
    rows = []
    for kind in a.kinds:
        model = HawkesETAS(kind, spatial=True).cuda()
        model.load_state_dict(torch.load(ROOT / "results" / "models" / f"{kind}_sp_s0.pt"))
        for idx in mains:
            cx, cy = cat.x[idx], cat.y[idx]
            d2 = (cat.x[tr] - cx) ** 2 + (cat.y[tr] - cy) ** 2
            bg_disc = 0.95 * (d2 <= R_FC ** 2).sum() / tr.sum() + 0.05 * math.pi * R_FC ** 2 / AREA_KM2
            sim = Sim(model, bval, bg_disc)
            for lag, H in ((1e-4, 1.0), (1e-4, 7.0), (1.0, 7.0)):
                t_issue = cat.t[idx] + lag
                h = (cat.t <= t_issue) & (cat.t > t_issue - T_HIST)
                hist = (cat.t[h], cat.x[h], cat.y[h], cat.m[h], cat.z[h])
                rng = np.random.default_rng(int(idx) * 7 + int(H))
                cnt = sim.run(rng, hist, t_issue, H, cx, cy, a.nsim)
                fut = (cat.t > t_issue) & (cat.t <= t_issue + H) & (((cat.x - cx) ** 2 + (cat.y - cy) ** 2) <= R_FC ** 2)
                r = scores(cnt, int(fut.sum()))
                r.update(kind=kind, event=cat.df.time[idx].strftime("%Y-%m-%d"), mag=float(cat.m[idx]), depth=float(cat.z[idx]),
                         place=str(cat.df.place[idx]), issue_lag_days=lag, horizon_days=H)
                rows.append(r)
            logger.info("%s %s M%.1f done", kind, rows[-1]["event"], cat.m[idx])
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "forecasts.csv", index=False)
    logger.info("\n%s", df.groupby(["kind", "issue_lag_days", "horizon_days"]).logscore.agg(["mean", "count"]).to_string())


if __name__ == "__main__":
    main()
