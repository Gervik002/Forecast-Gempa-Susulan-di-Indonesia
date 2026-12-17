"""Tables, block-bootstrap significance, interpretability plots, catalogue map.
Usage: python src/analysis.py
"""
from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data import MC, PERIODS, ROOT, T0, days
from etas import HawkesETAS
from fit import prepare

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
KINDS = ["etas", "etas_depth", "etas_mlp", "etas_kan"]
LAB = {"etas": "ETAS", "etas_depth": "ETAS+depth", "etas_mlp": "ETAS-MLP", "etas_kan": "ETAS-KAN (ours)",
       "ntpp_lognormmix": "Neural TPP (GRU+LogNormMix)"}
COL = {"etas": "#7f7f7f", "etas_depth": "#ff7f0e", "etas_mlp": "#2ca02c", "etas_kan": "#1f77b4"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def load(kind, sp, seed=0):
    m = HawkesETAS(kind, spatial=sp).cuda()
    m.load_state_dict(torch.load(ROOT / "results" / "models" / f"{kind}_{'sp' if sp else 'tm'}_s{seed}.pt"))
    return m.eval()


def ll_table():
    fits = pd.DataFrame(json.loads((ROOT / "results" / "fits.json").read_text()))
    ntpp = ROOT / "results" / "ntpp.json"
    if ntpp.exists():
        fits = pd.concat([fits, pd.DataFrame(json.loads(ntpp.read_text()))])
    out = {}
    for sp in (True, False):
        f = fits[fits.spatial == sp]
        base = f[f.kind == "etas"].ll_test.mean()
        md = ["| Model | seeds | LL/event train | LL/event val | LL/event test | Δ test vs ETAS |", "|---|---|---|---|---|---|"]
        for k in KINDS + ["ntpp_lognormmix"]:
            g = f[f.kind == k]
            if not len(g):
                continue
            sd = lambda c: f" ± {g[c].std():.4f}" if len(g) > 1 else ""
            md.append(f"| {LAB[k]} | {len(g)} | {g.ll_train.mean():.4f}{sd('ll_train')} | {g.ll_val.mean():.4f}{sd('ll_val')} | "
                      f"{g.ll_test.mean():.4f}{sd('ll_test')} | {g.ll_test.mean() - base:+.4f} |")
        out["spatial" if sp else "temporal"] = "\n".join(md)
    return out, fits


def block_bootstrap(ev, masks, pairs, u, n_boot=2000):
    """Monthly-block bootstrap of the test LL difference (model - ETAS), seed 0, spatial & temporal."""
    a, b = days(PERIODS["test"][0]), days(PERIODS["test"][1])
    edges = np.arange(a, b + 30.44, 30.44)
    edges[-1] = b
    res = {}
    for sp in (True, False):
        P = pairs[(sp, "test")]
        per = {}
        for k in KINDS:
            m = load(k, sp)
            vals = []
            with torch.no_grad():
                for lo, hi in zip(edges[:-1], edges[1:]):
                    tm = masks["test"] & (ev["t"] >= lo) & (ev["t"] < hi)
                    sel = tm[P["i"]]
                    ll, _ = m.loglik(ev, {q: w[sel] for q, w in P.items()}, u, tm, float(lo), float(hi))
                    vals.append(float(ll))
            per[k] = np.array(vals)
        n_ev = float(masks["test"].sum())
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(edges) - 1, (n_boot, len(edges) - 1))
        for k in KINDS[1:]:
            d = per[k] - per["etas"]
            boots = d[idx].sum(1) / n_ev
            res[f"{'sp' if sp else 'tm'}_{k}"] = {"delta": float(d.sum() / n_ev), "ci_lo": float(np.quantile(boots, 0.025)),
                                                  "ci_hi": float(np.quantile(boots, 0.975)),
                                                  "p_le0": float((boots <= 0).mean()),
                                                  "months_better": int((d > 0).sum()), "months": int(len(d))}
    return res


def interpret_plots():
    ms = torch.linspace(MC, 8.5, 100, device="cuda")
    depths = [10, 35, 100, 300, 600]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    models = {k: load(k, True) for k in KINDS}
    with torch.no_grad():
        for d, ls in zip(depths, ["-", "--", "-.", ":", (0, (1, 3))]):
            z = torch.full_like(ms, float(d))
            for k in ("etas_kan", "etas_depth"):
                ax[0].plot(ms.cpu(), models[k].log_kappa(ms, z).cpu() / math.log(10), color=COL[k], ls=ls, lw=1.2,
                           label=f"{LAB[k]} z={d} km" if k == "etas_kan" else None)
                ax[2].plot(ms.cpu(), torch.sqrt(torch.exp(models[k].log_scale(ms, z))).cpu(), color=COL[k], ls=ls, lw=1.2)
        z0 = torch.full_like(ms, 35.0)
        ax[0].plot(ms.cpu(), models["etas"].log_kappa(ms, z0).cpu() / math.log(10), color="k", lw=2, alpha=0.5, label="ETAS (no depth)")
        ax[2].plot(ms.cpu(), torch.sqrt(torch.exp(models["etas"].log_scale(ms, z0))).cpu(), color="k", lw=2, alpha=0.5)
        ax[0].set_xlabel("magnitude"); ax[0].set_ylabel("log10 κ (expected direct aftershocks)")
        ax[0].legend(fontsize=6.5, frameon=False)
        tau = torch.exp(models["etas"].log_tau)
        for k in KINDS:
            lg, _ = models[k].g_table()
            ax[1].loglog(tau.cpu()[::10], (tau * torch.exp(lg)).cpu()[::10], color=COL[k], label=LAB[k], lw=1.3)
        ax[1].set_xlabel("τ = time since parent (days)"); ax[1].set_ylabel("τ·g(τ)"); ax[1].set_xlim(1e-5, 365)
        ax[1].legend(fontsize=6.5, frameon=False)
        ax[2].set_xlabel("magnitude"); ax[2].set_ylabel("spatial scale √s (km)"); ax[2].set_yscale("log")
    plt.tight_layout()
    plt.savefig(FIG / "fig2_interpretability.png", bbox_inches="tight")
    plt.close()
    # depth dependence at fixed magnitudes
    zz = torch.linspace(0, 650, 120, device="cuda")
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    with torch.no_grad():
        for mval, c in zip([5.0, 6.0, 7.0], ["#9ecae1", "#3182bd", "#08519c"]):
            mm = torch.full_like(zz, mval)
            ax.plot(zz.cpu(), models["etas_kan"].log_kappa(mm, zz).cpu() / math.log(10), color=c, label=f"KAN, M{mval}")
            ax.plot(zz.cpu(), models["etas_depth"].log_kappa(mm, zz).cpu() / math.log(10), color=c, ls="--", lw=0.9)
    ax.set_xlabel("hypocentral depth (km)"); ax.set_ylabel("log10 κ"); ax.legend(fontsize=7, frameon=False)
    ax.set_title("Productivity vs depth (solid: KAN, dashed: parametric)", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "fig3_depth_productivity.png", bbox_inches="tight")
    plt.close()


def catalog_map(cat):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    o = np.argsort(-cat.z)
    sc = ax.scatter(cat.lon[o], cat.lat[o], s=np.clip((cat.m[o] - 4.5) ** 2.5 * 2, 0.5, 200), c=cat.z[o], cmap="viridis_r",
                    vmin=0, vmax=600, alpha=0.6, lw=0)
    big = (cat.t >= days(PERIODS["test"][0])) & (cat.m >= 6.5)
    ax.scatter(cat.lon[big], cat.lat[big], marker="*", s=120, facecolor="none", edgecolor="red", lw=1)
    for i in np.where(big & (cat.m >= 7.3))[0]:
        ax.annotate(f"M{cat.m[i]:.1f} {cat.df.time[i][:10]}", (cat.lon[i], cat.lat[i]), fontsize=6.5, color="red",
                    xytext=(4, 4), textcoords="offset points")
    plt.colorbar(sc, ax=ax, label="depth (km)", fraction=0.03)
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.set_aspect("equal")
    ax.set_title(f"USGS ComCat M≥{MC}, 1990–2026 (n={len(cat.t)}); red stars: test-period M≥6.5 mainshocks", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "fig1_catalog_map.png", bbox_inches="tight")
    plt.close()


def forecast_outputs():
    df = pd.read_csv(ROOT / "results" / "forecasts.csv")
    d = df[(df.issue_lag_days < 0.01) & (df.horizon_days == 7.0)].copy()
    ev = d.drop_duplicates("event")[["event", "mag", "depth"]].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for j, k in enumerate(KINDS):
        g = d[d.kind == k].set_index("event").loc[ev.event]
        xs = np.arange(len(ev)) + (j - 1.5) * 0.17
        ax.errorbar(xs, g["mean"], yerr=[g["mean"] - g.q025, g.q975 - g["mean"]], fmt="o", ms=3.5, color=COL[k],
                    label=LAB[k], capsize=2, lw=1)
    obs = d[d.kind == "etas"].set_index("event").loc[ev.event].obs
    ax.scatter(np.arange(len(ev)), obs, marker="x", color="red", s=45, zorder=5, label="observed")
    ax.set_xticks(np.arange(len(ev)))
    ax.set_xticklabels([f"{e}\nM{m:.1f}, {z:.0f} km" for e, m, z in zip(ev.event, ev.mag, ev.depth)], fontsize=6.3, rotation=0)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylabel("# M≥4.7 within 150 km, 7 days")
    ax.legend(fontsize=7, ncol=5, frameon=False, loc="upper left")
    plt.tight_layout()
    plt.savefig(FIG / "fig4_forecasts.png", bbox_inches="tight")
    plt.close()
    summ = df.groupby(["kind", "issue_lag_days", "horizon_days"]).agg(
        logscore=("logscore", "mean"), in95=("obs", lambda s: 0)).reset_index()
    rows = ["| Model | issued | horizon | mean log-score (13 mainshocks) | obs inside 95% interval | under-predicted (δ1<0.025) |",
            "|---|---|---|---|---|---|"]
    for (k, lag, H), g in df.groupby(["kind", "issue_lag_days", "horizon_days"]):
        inside = ((g.obs >= g.q025) & (g.obs <= g.q975)).mean()
        rows.append(f"| {LAB[k]} | {'+10 s' if lag < 0.01 else '+1 day'} | {H:.0f} d | {g.logscore.mean():.2f} | "
                    f"{100 * inside:.0f}% | {int((g.delta1 < 0.025).sum())} |")
    big = df[(df.event >= "2026-01-01") & (df.mag >= 7.3) & (df.issue_lag_days < 0.01) & (df.horizon_days == 7.0)]
    rows2 = ["| Mainshock | Model | forecast mean [95%] | observed | log-score |", "|---|---|---|---|---|"]
    for _, r in big.sort_values(["event", "kind"]).iterrows():
        rows2.append(f"| {r.event} M{r.mag:.1f} ({r.depth:.0f} km) | {LAB[r.kind]} | {r['mean']:.1f} [{r.q025:.0f}, {r.q975:.0f}] | "
                     f"{r.obs} | {r.logscore:.2f} |")
    return "\n".join(rows), "\n".join(rows2)


def main():
    cat, ev, masks, pairs, u = prepare()
    cat.df["time"] = cat.df.time.astype(str)
    catalog_map(cat)
    tables, fits = ll_table()
    boot = block_bootstrap(ev, masks, pairs, u)
    interpret_plots()
    md = ["| Comparison (vs ETAS) | Δ LL/event | 95% CI (monthly block bootstrap) | P(Δ ≤ 0) | months better |", "|---|---|---|---|---|"]
    for k, v in boot.items():
        sp, kind = k.split("_", 1)
        md.append(f"| {LAB[kind]} ({'spatio-temporal' if sp == 'sp' else 'temporal'}) | {v['delta']:+.4f} | "
                  f"[{v['ci_lo']:+.4f}, {v['ci_hi']:+.4f}] | {v['p_le0']:.3f} | {v['months_better']}/{v['months']} |")
    tables["bootstrap"] = "\n".join(md)
    with torch.no_grad():
        par = {}
        for k in KINDS:
            m = load(k, True)
            par[k] = {"p": float(m.p), "c_days": float(torch.exp(m.log_c)), "alpha": float(m.alpha), "q": float(m.q)}
    tables["params"] = "| Model | p | c (days) | α | q |\n|---|---|---|---|---|\n" + "\n".join(
        f"| {LAB[k]} | {v['p']:.3f} | {v['c_days']:.4f} | {v['alpha']:.3f} | {v['q']:.3f} |" for k, v in par.items())
    tables["forecast"], tables["forecast_2026"] = forecast_outputs()
    (ROOT / "results" / "tables.json").write_text(json.dumps(tables, indent=1))
    (ROOT / "results" / "bootstrap.json").write_text(json.dumps(boot, indent=1))
    for k, v in tables.items():
        print(f"== {k}\n{v}\n")


if __name__ == "__main__":
    main()
