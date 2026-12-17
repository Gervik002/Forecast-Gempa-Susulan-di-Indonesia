"""Fill tables into the ETAS-KAN report and render PDF."""
from __future__ import annotations

import json
import re
import subprocess
import sys

import pandas as pd

from data import ROOT

LAB = {"etas": "ETAS", "etas_depth": "ETAS+depth", "etas_mlp": "ETAS-MLP", "etas_kan": "ETAS-KAN (ours)"}
LAGL = {1e-4: "+10 s", 1 / 24: "+1 h", 0.25: "+6 h", 1.0: "+1 d"}


def lag_label(x):
    return min(LAGL.items(), key=lambda kv: abs(kv[0] - x))[1]


def adapt_tables():
    p = ROOT / "results" / "adaptive_forecasts.csv"
    if not p.exists():
        return "_(eksperimen adaptif belum selesai)_"
    df = pd.read_csv(p)
    df["lag"] = df.lag_days.map(lag_label)
    df["inside"] = (df.obs >= df.q025) & (df.obs <= df.q975)
    out = ["Tabel 7. Log-score rata-rata forecast 7 hari pada 13 mainshock test, per waktu terbit. "
           "Kolom 'cakupan' = % observasi di dalam interval 95%.", "",
           "| Model | Varian | +10 s | +1 h | +6 h | +1 d | cakupan 95% (semua lag) |", "|---|---|---|---|---|---|---|"]
    for k in LAB:
        for v in ["model", "+EB prior", "+EB+Bayes update"]:
            g = df[(df.kind == k) & (df.variant == v)]
            if not len(g):
                continue
            ls = g.groupby("lag").logscore.mean()
            out.append(f"| {LAB[k]} | {v} | " + " | ".join(f"{ls.get(l, float('nan')):.2f}" for l in ["+10 s", "+1 h", "+6 h", "+1 d"])
                       + f" | {100 * g.inside.mean():.0f}% |")
    big = df[(df.event >= "2026-01-01") & (df.mag >= 7.3) & (df.kind == "etas_kan")]
    out += ["", "Tabel 8. ETAS-KAN pada tiga mainshock besar 2026: forecast 7 hari (rata-rata [interval 95%]) vs teramati, "
            "per waktu terbit dan varian. A = multiplier produktivitas posterior.", "",
            "| Mainshock | terbit | model | +EB prior | +EB+Bayes (A) | teramati |", "|---|---|---|---|---|---|"]
    for (ev, lag), g in big.groupby(["event", "lag"], sort=False):
        cell = lambda v: (lambda r: f"{r['mean']:.0f} [{r.q025:.0f}, {r.q975:.0f}]")(g[g.variant == v].iloc[0])
        r = g[g.variant == "+EB+Bayes update"].iloc[0]
        out.append(f"| {ev} M{r.mag:.1f} | {lag} | {cell('model')} | {cell('+EB prior')} | {cell('+EB+Bayes update')} (A={r.A_post:.1f}) | {r.obs} |")
    pri = json.loads((ROOT / "results" / "adaptive_priors.json").read_text())
    out += ["", "Tabel 9. Prior empirical-Bayes: log(N₇/E₇) = b₀ + b₁(m − 6,5) + b₂·z̃ pada 137 mainshock training.", "",
            "| Model | b₀ | b₁ (magnitudo) | b₂ (kedalaman) | σ² |", "|---|---|---|---|---|"]
    for k, v in pri.items():
        b = v["beta"]
        out.append(f"| {LAB[k]} | {b[0]:+.2f} | {b[1]:+.2f} | {b[2]:+.2f} | {v['s2']:.2f} |")
    return "\n".join(out)


def three_w():
    md = (ROOT / "docs" / "01_three_way_scan_dan_proposal.md").read_text(encoding="utf8")
    m = re.search(r"## Shortlist WHY / HOW / WHAT\n(.*?)\n## Proposal", md, re.S)
    return m.group(1).strip()


def main():
    t = json.loads((ROOT / "results" / "tables.json").read_text(encoding="utf8"))
    md = (ROOT / "report" / "ETAS-KAN_Laporan.md").read_text(encoding="utf8")
    rep = {"{{T_3W}}": three_w(), "{{T_SPATIAL}}": t["spatial"], "{{T_TEMPORAL}}": t["temporal"], "{{T_BOOT}}": t["bootstrap"],
           "{{T_PARAMS}}": t["params"], "{{T_FC}}": t["forecast"], "{{T_FC2026}}": t["forecast_2026"], "{{T_ADAPT}}": adapt_tables()}
    for k, v in rep.items():
        md = md.replace(k, v)
    out = ROOT / "report" / "ETAS-KAN_Laporan_final.md"
    out.write_text(md, encoding="utf8")
    subprocess.run([sys.executable, str(ROOT.parent / "_tools" / "md2pdf.py"), str(out), str(ROOT / "report" / "ETAS-KAN_Laporan.pdf")], check=True)


if __name__ == "__main__":
    main()
