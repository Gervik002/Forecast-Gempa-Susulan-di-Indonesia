"""Fit ETAS variants by maximum likelihood (train), early-stop on val, report test LL.

Usage: python src/fit.py --kinds etas etas_depth etas_mlp etas_kan --seeds 0 1 2
Outputs results/fits.json and results/models/<kind>_<sp|tm>_s<seed>.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from data import PERIODS, ROOT, background_density, build_pairs, days, load_catalog, window_mask
from etas import HawkesETAS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)
AREA_KM2 = (141.5 - 93.5) * 111.195 * np.cos(np.deg2rad(2.5)) * (6.5 + 11.5) * 111.195


def prepare(device="cuda"):
    cat = load_catalog()
    masks = {k: torch.as_tensor(window_mask(cat, k), device=device) for k in PERIODS}
    cache = ROOT / "results" / "bg_density.npy"
    if cache.exists():
        u = np.load(cache)
    else:
        u = background_density(cat, window_mask(cat, "train"))
        np.save(cache, u)
    u = 0.95 * u + 0.05 / AREA_KM2
    ev = {"t": torch.as_tensor(cat.t, dtype=torch.float64, device=device).float(),
          "m": torch.as_tensor(cat.m, dtype=torch.float32, device=device),
          "z": torch.as_tensor(cat.z, dtype=torch.float32, device=device)}
    # float32 time loses precision at ~1e4 days (≈ 1 ms resolution): fine for daily-scale kernels
    pairs = {}
    for sp in (True, False):
        P = build_pairs(cat, spatial=sp, device=device)
        for k, msk in masks.items():
            sel = msk[P["i"]]
            pairs[(sp, k)] = {a: b[sel] for a, b in P.items()}
    return cat, ev, masks, pairs, torch.as_tensor(u, dtype=torch.float32, device=device)


def evaluate(model, ev, masks, pairs, u, sp, split):
    a, b = PERIODS[split]
    with torch.no_grad():
        ll, n = model.loglik(ev, pairs[(sp, split)], u, masks[split], days(a), days(b))
    return float(ll) / n


def fit_one(kind, sp, seed, ev, masks, pairs, u, steps=1500, lr=0.03, smooth=1e-3):
    torch.manual_seed(seed)
    a, b = PERIODS["train"]
    Ta, Tb = days(a), days(b)
    ntr = int(masks["train"].sum())
    model = HawkesETAS(kind, spatial=sp, mu0=0.3 * ntr / (Tb - Ta)).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, best_state, hist = -1e18, None, []
    t0 = time.time()
    for it in range(steps):
        ll, n = model.loglik(ev, pairs[(sp, "train")], u, masks["train"], Ta, Tb)
        loss = -ll / n + smooth * model.penalty()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        if it % 25 == 0 or it == steps - 1:
            v = evaluate(model, ev, masks, pairs, u, sp, "val")
            hist.append((it, float(ll) / n, v))
            if v > best:
                best, best_state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    res = {"kind": kind, "spatial": sp, "seed": seed, "sec": time.time() - t0, "hist": hist,
           **{f"ll_{s}": evaluate(model, ev, masks, pairs, u, sp, s) for s in PERIODS}}
    with torch.no_grad():
        lk = model.log_kappa(ev["m"][masks["train"]], ev["z"][masks["train"]])
        res["branching_ratio"] = float(torch.exp(lk).mean())
        res["params"] = {"mu": float(torch.exp(model.log_mu)), "K": float(torch.exp(model.log_K)),
                         "alpha": float(model.alpha), "p": float(model.p), "c": float(torch.exp(model.log_c))}
        if sp:
            res["params"].update(D2=float(torch.exp(model.log_D2)), gamma=float(model.gamma), q=float(model.q))
        if kind == "etas_depth":
            res["params"].update(beta_k=float(model.beta_k), beta_s=float(model.beta_s))
    out = ROOT / "results" / "models"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / f"{kind}_{'sp' if sp else 'tm'}_s{seed}.pt")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=["etas", "etas_depth", "etas_mlp", "etas_kan"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--spatial", nargs="+", type=int, default=[1, 0])
    args = ap.parse_args()
    cat, ev, masks, pairs, u = prepare()
    path = ROOT / "results" / "fits.json"
    allres = json.loads(path.read_text()) if path.exists() else []
    done = {(r["kind"], r["spatial"], r["seed"]) for r in allres}
    for sp in [bool(s) for s in args.spatial]:
        for kind in args.kinds:
            seeds = args.seeds if kind in ("etas_kan", "etas_mlp") else args.seeds[:1]  # parametric fits are deterministic
            for seed in seeds:
                if (kind, sp, seed) in done:
                    continue
                r = fit_one(kind, sp, seed, ev, masks, pairs, u, steps=args.steps)
                logger.info("%s sp=%s seed=%d | ll/ev train %.4f val %.4f test %.4f | n=%.3f | %s | %.0fs", kind, sp, seed,
                            r["ll_train"], r["ll_val"], r["ll_test"], r["branching_ratio"], r["params"], r["sec"])
                allres.append(r)
                path.write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
