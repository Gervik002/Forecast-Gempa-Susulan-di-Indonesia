"""Sequence-adaptive productivity for operational aftershock forecasting.

Empirical-Bayes prior: on TRAINING mainshocks (M>=6.5, 2000-2020), regress
    y = log((N7 + 0.5) / (E7 + 0.5)) = b0 + b1 (m - 6.5) + b2 * depth_feature
where E7 is the model's 7-day expected count (issued 10 s after the mainshock) and N7 the observed count.
Prior for the sequence productivity multiplier A: Gamma with mean exp(x'b + s2/2), shape 1/(exp(s2) - 1).
Bayesian update at issue lag L: N_L ~ Poisson(A * E_L)  =>  A | N_L ~ Gamma(k + N_L, k / A0 + E_L).
Forecast for (t_main + L, t_main + L + 7 d] simulates with A drawn from the posterior (predictive mixture),
applied to the mainshock and its observed early aftershocks (descendants use the base kernel).
Usage: python src/adaptive.py --kinds etas etas_kan
"""
from __future__ import annotations

import argparse
import json
import logging
import math

import numpy as np
import pandas as pd
import torch

from data import MC, ROOT, T_HIST, load_catalog, window_mask
from etas import HawkesETAS
from fit import AREA_KM2
from forecast import R_FC, Sim, b_value, scores

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)
LAGS = [1e-4, 1 / 24, 0.25, 1.0]
H = 7.0


def zfeat(z):
    return 2 * np.log1p(z) / math.log(701.0) - 1


class Ctx:
    def __init__(self, cat, model, bval):
        self.cat, self.model, self.bval = cat, model, bval
        self.tr = window_mask(cat, "train")

    def sim_for(self, idx):
        c = self.cat
        d2 = (c.x[self.tr] - c.x[idx]) ** 2 + (c.y[self.tr] - c.y[idx]) ** 2
        bg = 0.95 * (d2 <= R_FC ** 2).sum() / self.tr.sum() + 0.05 * math.pi * R_FC ** 2 / AREA_KM2
        return Sim(self.model, self.bval, bg)

    def hist(self, idx, t_issue):
        c = self.cat
        h = (c.t <= t_issue) & (c.t > t_issue - T_HIST)
        seq = h & (c.t >= c.t[idx] - 1e-6) & (((c.x - c.x[idx]) ** 2 + (c.y - c.y[idx]) ** 2) <= R_FC ** 2)
        return (c.t[h], c.x[h], c.y[h], c.m[h], c.z[h]), seq[h]

    def observed(self, idx, a, b):
        c = self.cat
        return int(((c.t > a) & (c.t <= b) & (((c.x - c.x[idx]) ** 2 + (c.y - c.y[idx]) ** 2) <= R_FC ** 2)).sum())

    def forecast(self, rng, idx, t_issue, horizon, A_sampler=None, nsim=1000, chunks=20):
        sim = self.sim_for(idx)
        hist, seq = self.hist(idx, t_issue)
        if A_sampler is None:
            return sim.run(rng, hist, t_issue, horizon, self.cat.x[idx], self.cat.y[idx], nsim)
        out = []
        for _ in range(chunks):
            A = A_sampler(rng)
            out.append(sim.run(rng, hist, t_issue, horizon, self.cat.x[idx], self.cat.y[idx], nsim // chunks,
                               boost=np.where(seq, A, 1.0)))
        return np.concatenate(out)


def fit_prior(ctx, rng, nsim=200):
    c = ctx.cat
    mains = np.where(ctx.tr & (c.m >= 6.5))[0]
    rows = []
    for idx in mains:
        t0 = c.t[idx] + 1e-4
        E = ctx.forecast(rng, idx, t0, H, nsim=nsim).mean()
        N = ctx.observed(idx, t0, t0 + H)
        rows.append((c.m[idx], c.z[idx], E, N))
    a = np.array(rows)
    y = np.log((a[:, 3] + 0.5) / (a[:, 2] + 0.5))
    X = np.c_[np.ones(len(a)), a[:, 0] - 6.5, zfeat(a[:, 1])]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    s2 = float(np.var(y - X @ beta, ddof=3))
    return {"beta": beta.tolist(), "s2": s2, "n": len(a), "rows": a.tolist()}


def gamma_sampler(shape, rate):
    return lambda rng: min(rng.gamma(shape, 1.0 / rate), 100.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=["etas", "etas_kan"])
    ap.add_argument("--nsim", type=int, default=1000)
    a = ap.parse_args()
    cat = load_catalog()
    bval = b_value(cat.m[window_mask(cat, "train")])
    test_mains = np.where(window_mask(cat, "test") & (cat.m >= 6.5))[0]
    rows, priors = [], {}
    for kind in a.kinds:
        model = HawkesETAS(kind, spatial=True).cuda()
        model.load_state_dict(torch.load(ROOT / "results" / "models" / f"{kind}_sp_s0.pt"))
        ctx = Ctx(cat, model.eval(), bval)
        rng = np.random.default_rng(0)
        pr = fit_prior(ctx, rng)
        priors[kind] = {k: v for k, v in pr.items() if k != "rows"}
        logger.info("%s prior beta=%s s2=%.3f n=%d", kind, np.round(pr["beta"], 3), pr["s2"], pr["n"])
        k_shape = 1.0 / (math.exp(pr["s2"]) - 1.0)
        for idx in test_mains:
            x = np.array([1.0, cat.m[idx] - 6.5, zfeat(cat.z[idx])])
            A0 = math.exp(float(x @ np.array(pr["beta"])) + pr["s2"] / 2)
            for L in LAGS:
                t_issue = cat.t[idx] + L
                if L > 1e-3:
                    E_L = ctx.forecast(rng, idx, cat.t[idx] + 1e-4, L - 1e-4, nsim=300).mean()
                    N_L = ctx.observed(idx, cat.t[idx] + 1e-4, t_issue)
                else:
                    E_L, N_L = 0.0, 0
                obs = ctx.observed(idx, t_issue, t_issue + H)
                post_shape, post_rate = k_shape + N_L, k_shape / A0 + E_L
                variants = {
                    "model": None,
                    "+EB prior": gamma_sampler(k_shape, k_shape / A0),
                    "+EB+Bayes update": gamma_sampler(post_shape, post_rate),
                }
                for vname, sampler in variants.items():
                    cnt = ctx.forecast(rng, idx, t_issue, H, A_sampler=sampler, nsim=a.nsim)
                    r = scores(cnt, obs)
                    r.update(kind=kind, variant=vname, event=str(cat.df.time[idx])[:10], mag=float(cat.m[idx]),
                             depth=float(cat.z[idx]), lag_days=L, A_prior=A0, A_post=post_shape / post_rate,
                             N_early=N_L, E_early=E_L)
                    rows.append(r)
            logger.info("%s %s M%.1f: A0=%.2f A_post(1d)=%.2f", kind, rows[-1]["event"], cat.m[idx], A0, rows[-1]["A_post"])
        pd.DataFrame(rows).to_csv(ROOT / "results" / "adaptive_forecasts.csv", index=False)
        (ROOT / "results" / "adaptive_priors.json").write_text(json.dumps(priors, indent=1))
    df = pd.DataFrame(rows)
    logger.info("\n%s", df.groupby(["kind", "variant", "lag_days"]).logscore.mean().unstack().round(2).to_string())


if __name__ == "__main__":
    main()
