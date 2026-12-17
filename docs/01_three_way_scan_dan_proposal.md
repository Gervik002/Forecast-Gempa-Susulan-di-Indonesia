# Penelitian #2 — ETAS-KAN: Three-Way Scan + Proposal

Mode: ARS `deep-research` three-way-scan (ringkas) + proposal. Dijalankan otonom 2026-12-17. Read scope: abstract_only.

## Urgensi (2026)
- Indonesia mengalami dua gempa besar dengan ribuan gempa susulan pada 2026: M7,6 Maluku Utara (2 April; 1.378 susulan
  hingga 9 April) dan M7,7 NTT (Agustus; 4.258 susulan hingga 21 Agustus). Proyeksi peluruhan BMKG berbasis analisis
  statistik ([RRI, Apr 2026](https://rri.co.id/voice-of-indonesia/national/2322287/bmkg-predicts-follow-up-earthquake-in-north-maluku-to-reduce-in-three-weeks);
  [RRI, Agu 2026](https://rri.co.id/en/national/2670794/bmkg-ntt-aftershocks-expected-to-decline)).
- Model ML aftershock internasional menyamai ETAS dan jauh lebih cepat ([BGS 2026](https://www.bgs.ac.uk/?p=120276)).
  Sebuah studi pembiayaan risiko di Indonesia menyatakan modelnya belum memodelkan clustering aftershock (EBSCO 2026).
- Di USGS ComCat, gempa ini tercatat sebagai M7,4 (1 Apr, dekat Bitung) dan M7,8 (14 Agu, dekat Ende), ditambah M7,8 Mindanao (7 Jun).

## Shortlist WHY / HOW / WHAT
| Paper | WHY | HOW | WHAT |
|---|---|---|---|
| EarthquakeNPP (Stockman dkk., arXiv 2410.08226, TMLR 2026) | NPP sering dibandingkan dengan baseline lemah | Benchmark spatio-temporal NPP vs ETAS | **Tidak ada NPP yang mengalahkan ETAS** pada LL spasial/temporal |
| Stockman dkk. (arXiv 2301.09948) | Forecast sekuens Apennines | Neural point process | Klaim > ETAS, kemudian dikoreksi karena katalog tak lengkap |
| KAN (Liu dkk., arXiv 2404.19756) | MLP kurang interpretable | Fungsi aktivasi spline yang dapat dipelajari di tepi | Akurasi + interpretabilitas pada fungsi ilmiah |
| KANJDP (Mathematics, MDPI 2025, 13(17):2754) | TPP interpretable | KAN dalam jump-diffusion SDE intensity | Bukan kernel pemicu Hawkes/ETAS, bukan gempa |
| Flexible triggering kernels (Isik dkk., arXiv 2202.01869) | Kernel peluruhan standar terlalu kaku | Kernel pemicu terlatih dengan sigmoid gating | Interpretable, tanpa struktur fisika gempa |
| Intensity-free TPP (Shchur dkk., 2020) | Intensitas neural sulit diintegrasikan | Mixture log-normal untuk waktu antar-event | Baseline NPP kuat (dasar RECAST) |

- Method weaknesses: not assessed (read scope: abstract_only) untuk semua entri.
- **Common WHY:** forecast aftershock yang akurat dan dapat dipercaya.
- **Divergent HOW:** parametrik-fisik (ETAS) vs neural bebas-bentuk (NPP).
- **Strongest WHAT:** ETAS tetap belum terkalahkan secara likelihood (EarthquakeNPP).
- **Gap:** belum ada model yang *mempertahankan struktur ETAS* tetapi mempelajari bentuk fungsionalnya secara fleksibel
  **dan** interpretable. Belum ada pula kajian yang mengujinya untuk subduksi Indonesia, di mana kedalaman gempa
  (dangkal sampai >600 km) diduga mengubah produktivitas aftershock.

## Proposal
**RQ:** Apakah ETAS dengan residual KAN pada produktivitas κ(m, kedalaman), skala spasial s(m, kedalaman), dan koreksi
peluruhan Omori g(τ) mengungguli ETAS klasik, ETAS + kedalaman parametrik, ETAS-MLP, dan neural TPP, pada (i) likelihood
test 2024–2026 dan (ii) forecast jumlah aftershock setelah gempa M≥6,5 (termasuk tiga gempa besar 2026)? Apakah fungsi
KAN yang dipelajari mengungkap hubungan fisik (mis. produktivitas menurun dengan kedalaman)?

**Desain:** katalog USGS ComCat 1990–2026, kotak 11,5°LS–6,5°LU, 93,5–141,5°BT, Mc = 4,7 (maximum curvature 4,5 + 0,2).
Train 2000–2020 (12.879 event), val 2021–2023 (1.470), test 2024-01-01 s.d. 2026-12-16 (1.654). Kernel waktu dinormalisasi
numerik pada (0, 365 hari], pasangan spasial < 600 km, background = KDE adaptif (fit pada train) + 5% seragam.
Seed: 3 untuk model neural (KAN/MLP/NTPP).

**Hipotesis:** H1: ETAS-KAN > ETAS pada LL test (temporal & spatio-temporal). H2: ETAS-KAN ≥ ETAS-MLP (bias induktif KAN
yang halus lebih baik daripada MLP dengan data terbatas). H3: κ yang dipelajari menurun dengan kedalaman untuk m tetap.
H4: forecast jumlah aftershock ETAS-KAN memiliki log-score lebih baik.

**Devil's advocate:** (1) mb vs Mw campuran dalam katalog USGS → heterogenitas magnitudo (diakui); (2) Mc tunggal 1990–2026
mungkin terlalu rendah untuk 1990-an, tetapi 1990-an hanya dipakai sebagai history, bukan target; (3) integral spasial
mengabaikan batas region (umum dalam ETAS praktis); (4) perbedaan LL kecil bisa jadi noise → dipakai 3 seed + uji per-event
berpasangan (bootstrap blok waktu).
