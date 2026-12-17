"""Catalog preparation for spatio-temporal Hawkes/ETAS models (Indonesia, USGS ComCat)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
MC = 4.7
T0 = pd.Timestamp("1990-01-01", tz="UTC")
PERIODS = {  # target windows (history before each window is always available)
    "train": ("2000-01-01", "2021-01-01"),
    "val": ("2021-01-01", "2024-01-01"),
    "test": ("2024-01-01", "2026-12-16"),
}
T_HIST = 365.0  # days of triggering history
R_MAX = 600.0  # km, pair cut-off for spatial kernel
LAT0, LON0 = -2.5, 117.5
KM_PER_DEG = 111.195


def days(ts: str) -> float:
    return (pd.Timestamp(ts, tz="UTC") - T0).total_seconds() / 86400


@dataclass
class Catalog:
    t: np.ndarray  # days since 1990
    x: np.ndarray  # km east
    y: np.ndarray  # km north
    m: np.ndarray
    z: np.ndarray  # depth km
    lat: np.ndarray
    lon: np.ndarray
    df: pd.DataFrame


def load_catalog(mc: float = MC) -> Catalog:
    df = pd.read_csv(ROOT / "data" / "catalog_indonesia.csv")
    df["time"] = pd.to_datetime(df.time, format="ISO8601", utc=True)
    df = df[(df.mag >= mc - 1e-9) & (df.latitude.between(-11.5, 6.5)) & (df.longitude.between(93.5, 141.5))]
    df = df.sort_values("time").reset_index(drop=True)
    t = ((df.time - T0).dt.total_seconds() / 86400).to_numpy()
    # tiny jitter to break exact ties (catalog rounding)
    t = t + np.arange(len(t)) * 1e-7
    x = (df.longitude.to_numpy() - LON0) * KM_PER_DEG * np.cos(np.deg2rad(LAT0))
    y = (df.latitude.to_numpy() - LAT0) * KM_PER_DEG
    z = df.depth.clip(lower=0).fillna(10).to_numpy()
    return Catalog(t, x, y, df.mag.to_numpy(), z, df.latitude.to_numpy(), df.longitude.to_numpy(), df)


def build_pairs(cat: Catalog, spatial: bool = True, device: str = "cuda"):
    """All (i, j) with 0 < t_i - t_j <= T_HIST (and dist < R_MAX if spatial). Returns tensors on device."""
    ii, jj = [], []
    t = cat.t
    start = 0
    for i in range(len(t)):
        while t[i] - t[start] > T_HIST:
            start += 1
        js = np.arange(start, i)
        if spatial and len(js):
            d2 = (cat.x[js] - cat.x[i]) ** 2 + (cat.y[js] - cat.y[i]) ** 2
            js = js[d2 < R_MAX ** 2]
        ii.append(np.full(len(js), i, dtype=np.int64))
        jj.append(js)
    ii, jj = np.concatenate(ii), np.concatenate(jj)
    dt = t[ii] - t[jj]
    r2 = (cat.x[ii] - cat.x[jj]) ** 2 + (cat.y[ii] - cat.y[jj]) ** 2
    to = lambda a, dt_=torch.float32: torch.as_tensor(a, dtype=dt_, device=device)
    return {"i": to(ii, torch.int64), "j": to(jj, torch.int64), "dt": to(dt), "r2": to(r2)}


def background_density(cat: Catalog, fit_mask: np.ndarray, bw_km: float = 25.0, k: int = 10) -> np.ndarray:
    """Adaptive Gaussian KDE (bandwidth = max(bw, dist to k-th neighbour)) fitted on fit_mask events,
    evaluated at every event, normalised over R^2 (returns per-km^2 density). Leave-one-out for fit events."""
    from scipy.spatial import cKDTree
    P = np.c_[cat.x[fit_mask], cat.y[fit_mask]]
    tree = cKDTree(P)
    dk, _ = tree.query(P, k=k + 1)
    h = np.maximum(bw_km, dk[:, -1])
    Q = np.c_[cat.x, cat.y]
    dens = np.zeros(len(Q))
    idx_fit = np.where(fit_mask)[0]
    pos_in_fit = {g: a for a, g in enumerate(idx_fit)}
    for a in range(0, len(Q), 2000):
        q = Q[a:a + 2000]
        d2 = ((q[:, None, :] - P[None, :, :]) ** 2).sum(-1)
        ker = np.exp(-d2 / (2 * h[None] ** 2)) / (2 * np.pi * h[None] ** 2)
        for r, gidx in enumerate(range(a, min(a + 2000, len(Q)))):
            if gidx in pos_in_fit:  # leave-one-out
                ker[r, pos_in_fit[gidx]] = 0
        dens[a:a + 2000] = ker.sum(1) / len(P)
    return np.maximum(dens, 1e-9)


def window_mask(cat: Catalog, name: str) -> np.ndarray:
    a, b = PERIODS[name]
    return (cat.t >= days(a)) & (cat.t < days(b))
