# ETAS-KAN — Forecast Gempa Susulan di Indonesia

**Forecast gempa susulan di Indonesia dengan ETAS yang residualnya dipelajari Kolmogorov–Arnold Network (KAN), ditambah koreksi produktivitas empirical-Bayes per sekuens.**

Repositori ini berisi kode, katalog, hasil evaluasi, dan gambar untuk penelitian #2 (Gempa). Model mempertahankan struktur fisik Hawkes/ETAS — background adaptif, kernel Omori, dan hukum produktivitas — tetapi membiarkan **KAN** mempelajari bentuk fungsional produktivitas `κ(m, kedalaman)`, skala spasial `s(m, kedalaman)`, dan koreksi peluruhan Omori `g(τ)`. Berbeda dengan neural point process bebas-bentuk, fungsi yang dipelajari tetap dapat dibaca secara fisik.

## Tentang

- **Pertanyaan.** Apakah ETAS dengan residual KAN mengungguli ETAS klasik, ETAS + kedalaman parametrik, ETAS-MLP, dan neural TPP pada likelihood test 2024–2026 dan forecast jumlah gempa susulan setelah gempa M ≥ 6,5 — termasuk tiga gempa besar 2026 (M7,4 Bitung, M7,8 Mindanao, M7,8 Ende)? Apakah fungsi KAN yang dipelajari mengungkap hubungan fisik, misalnya produktivitas menurun dengan kedalaman?
- **Data.** Katalog **USGS ComCat 1990–2026** pada kotak 11,5°LS–6,5°LU, 93,5–141,5°BT, `Mc = 4,7` (maximum curvature 4,5 + 0,2).
  - Train 2000–2020: 12.879 event
  - Val 2021–2023: 1.470 event
  - Test 2024 – Des 2026: 1.654 event M ≥ 4,7
- **Model.** ETAS (background KDE adaptif + 5% seragam), ETAS + kedalaman, ETAS-MLP, **ETAS-KAN** (B-spline), dan neural TPP (GRU + LogNormMix). Tiga seed untuk model neural; bootstrap blok bulanan untuk uji per-event berpasangan.
- **Koreksi operasional.** Produktivitas per sekuens dikoreksi dengan empirical-Bayes, lalu di-update Bayes memakai jam-jam pertama gempa susulan.

## Hasil kunci

Log-likelihood per event pada test 2024–2026 (1.654 event M ≥ 4,7):

| Model | LL spatio-temporal / event | LL temporal / event |
|---|---|---|
| ETAS | −13,403 | −0,229 |
| ETAS + depth | −13,371 | −0,222 |
| ETAS-MLP | −13,362 ± 0,006 | −0,206 |
| **ETAS-KAN** | −13,364 ± 0,005 | −0,209 |
| Neural TPP (GRU) | — | **−0,199** |

- **ETAS-KAN vs ETAS (block bootstrap):** Δ = +0,044, 95% CI [−0,0004; +0,0894], P(Δ ≤ 0) = 0,028 pada spatio-temporal. Pada temporal Δ = +0,020, P = 0,136 (tidak signifikan); neural TPP paling baik secara temporal.
- KAN ≈ MLP dalam akurasi, tetapi fungsi aktivasinya dapat dibaca dan diplot.
- **Temuan fisik:** produktivitas gempa susulan turun sekitar **1,4 orde besaran** dari kerak dangkal ke kedalaman > 200 km.
- Semua model meremehkan sekuens M7,4–7,8 tahun 2026 sebanyak **5–10×**.
- Koreksi empirical-Bayes + update Bayes dari jam pertama memperbaiki log-score ETAS-KAN dari **−3,65 → −2,09** pada horizon +6 jam.

## Struktur repositori

| Path | Isi |
|---|---|
| `data/` | Katalog USGS ComCat (1990–2026) dan katalog Indonesia |
| `src/data.py` | Pemuatan data dan pasangan pemicu |
| `src/kan.py` | KAN (B-spline) dan MLP |
| `src/etas.py` | Model Hawkes ETAS dan variannya |
| `src/fit.py` | Fit maximum likelihood |
| `src/ntpp.py` | Neural TPP (GRU + LogNormMix) |
| `src/forecast.py` | Simulasi branching untuk forecast jumlah susulan |
| `src/adaptive.py` | Koreksi empirical-Bayes + update Bayes |
| `src/analysis.py` | Tabel, bootstrap, dan gambar |
| `src/build_report.py` | Penyusun laporan Markdown → PDF |
| `results/` | JSON/CSV hasil, log, dan checkpoint model |
| `figures/` | Gambar laporan |
| `docs/` | Scan literatur, proposal, dan ID arXiv terverifikasi |

Folder `report/` (laporan lengkap Markdown + PDF) disimpan lokal dan **tidak** dipublikasikan di repositori ini; lihat `.gitignore`.

## Reproduksi

```bash
python src/fit.py --steps 2000
python src/ntpp.py --seeds 0 1 2
python src/forecast.py --nsim 1000
python src/adaptive.py --kinds etas etas_kan etas_mlp etas_depth
python src/analysis.py
python src/build_report.py   # memerlukan report/ETAS-KAN_Laporan.md lokal
```

## Sitasi

Nathanael (Gervik002). *Forecast Gempa Susulan di Indonesia: ETAS dengan Residual Kolmogorov–Arnold Network dan Koreksi Produktivitas Empirical-Bayes.* Penelitian #2 — Gempa, 2026.
