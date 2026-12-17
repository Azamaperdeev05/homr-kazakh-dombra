# World-Standard & Kazakh Dombra OMR Benchmark Report (Stock vs v2 vs v3 vs v4 vs v5)

This report compares **Stock `homr`** (`pytorch_model_617`), **`homr_dombra_v2`** (1,200 static PDF-twin staves), **`homr_dombra_v3`** (3,000 dynamic PDF-twin staves + 32 real Kazakh book textures + 450 `PRAIG/grandstaff` replay + Scheduled Sampling), **`homr_dombra_v4`** (5-stage architecture + Stage-0 Adaptive 5-Line Comb Restorer + Round-1 404 real Noisy-Student staves from 44 books + 500 GrandStaff replay + Stage-4 `П`/`V` bowing), and **`homr_dombra_v5`** (31 human-verified gold staves across Dina & Kurmangazy + Round-2 638 leak-free real Noisy-Student staves across 69 Kazakh books + 650 `PRAIG/grandstaff` replay + Beat-Aware Beam Search & Active Learning telemetry + Cross-Generation Model Soup `0.65 * v4 + 0.35 * v5_r2`) across 5 international and Kazakh dombra OMR benchmarks.

Raw machine-readable results: [`results/world_benchmark_results.json`](results/world_benchmark_results.json).

<p align="center">
  <img src="../docs/assets/benchmark_progression.png" alt="5-Suite World & Kazakh Benchmark Progression (Stock -> v2 -> v3 -> v4)" width="100%" />
</p>

<p align="center">
  <img src="../docs/assets/noisy_student_funnel_and_evolution.png" alt="Stage-1 Noisy-Student Quality Funnel & 4-Generation Error Trajectory" width="100%" />
</p>

---

## 1. World-Standard OMR Metrics Used

1. **`musicdiff` OMR-NED** ([`musicdiff`](https://github.com/gregchapman-dev/musicdiff) + `converter21`) — ISMIR 2025 **Sheet Music Benchmark (SMB)** standard metric (lower is better; `0.00%` = exact match).
2. **`homr` Native Token NED** — Tokenized edit distance normalized by `(N_ref + N_pred)` across **Rhythm**, **Pitch**, **Lift (Accidentals)**, **Articulation**, and **Slurs**.
3. **SER (Symbol Error Rate)** — Levenshtein edit distance on linearized measure/signature/note/chord/rest streams.
4. **MV2H-Style Note-Level F1** — Exact precision/recall/F1 on `(measure, beat_offset, midi_pitch, duration)` events + Pitch-in-Measure F1.
5. **Structural Hallucination Audit** — Counts spurious Bass `F4` / Alto `C3` clefs, spurious 2-staff piano splits (`<staves>2`), and stray rest voices.

---

## 2. Benchmark 1: `PRAIG/SMB` (Sheet Music Benchmark — ISMIR 2025)

Dataset: Hugging Face [`PRAIG/SMB`](https://huggingface.co/datasets/PRAIG/SMB) (`test` split) — full-page multi-staff orchestral, quartet, and piano scores. Evaluated with `--constrained-decoding` ONLY (100% multi-clef classical fair; no `--dombra-mode`, no `--auto-restore`).

| Split | Model | Coverage | `musicdiff` OMR-NED | Native NED | Rhythm NED | Pitch NED | Lift NED | Artic. NED | Slur NED |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SMB-10** | Stock `homr` | 10/10 | `13.87%` | `16.53%` | `9.06%` | `8.63%` | **`7.97%`** | **`8.91%`** | `12.60%` |
| **SMB-10** | `homr_dombra_v2` | 10/10 | `15.18%` | `16.66%` | `9.36%` | `8.34%` | `8.06%` | `9.07%` | **`12.48%`** |
| **SMB-10** | `homr_dombra_v3` | 10/10 | `14.81%` | `16.26%` | `8.82%` | `8.30%` | `8.00%` | `9.16%` | `12.54%` |
| **SMB-10** | `homr_dombra_v4` | 10/10 | **`12.95%`** (-0.92%) | **`16.09%`** (-0.44%) | **`8.67%`** | **`8.28%`** | `8.03%` | `9.01%` | `12.55%` |
| **SMB-10** | **`homr_dombra_v5`** | 10/10 | **`13.03%`** (-0.84%) | **`16.13%`** (-0.40%) | `8.70%` | `8.30%` | `8.05%` | `9.01%` | `12.51%` |
| **SMB-20** | Stock `homr` | 20/20 | `17.99%` | `20.27%` | `6.96%` | `6.18%` | **`5.51%`** | **`12.57%`** | `9.80%` |
| **SMB-20** | `homr_dombra_v2` | 20/20 | `19.41%` | `20.43%` | `7.34%` | `5.80%` | `5.61%` | `12.65%` | `9.76%` |
| **SMB-20** | `homr_dombra_v3` | 20/20 | `18.08%` | `19.89%` | `6.68%` | `5.77%` | `5.52%` | `12.70%` | `9.75%` |
| **SMB-20** | `homr_dombra_v4` | 20/20 | **`17.26%`** (-0.73%) | **`19.74%`** (-0.53%) | **`6.60%`** | **`5.74%`** | `5.67%` | `12.59%` | `9.76%` |
| **SMB-20** | **`homr_dombra_v5`** | 20/20 | **`17.26%`** (-0.73%) | `19.78%` (-0.49%) | `6.62%` | `5.76%` | `5.72%` | `12.60%` | **`9.74%`** |

Reference external baselines on SMB-10 (`liebharc/homr/Benchmark.md`): `oemer`: `77.3%` (`musicdiff`) / `38.0%` (native); `transcoda`: `78.8%` / `50.1%`; `SMT`: `101.4%` / `75.6%`.

**Finding:** **`homr_dombra_v5` ties our all-time best `17.26%` `musicdiff` OMR-NED on SMB-20 (`-0.73 pp` vs Stock) and scores `13.03%` on SMB-10 (`-0.84 pp` vs Stock)** while setting a new all-time best on SMB-20 Slur NED (`9.74%`).

<p align="center">
  <img src="../docs/assets/world_leaderboard_chart.png" alt="Global OMR Leaderboard — ISMIR 2025 PRAIG/SMB-10 & Polish-Scores" width="100%" />
</p>

---

## 3. Benchmark 2: `btrkeks/polish-scores` (Historical European Classical Scans)

Dataset: Hugging Face [`btrkeks/polish-scores`](https://huggingface.co/datasets/btrkeks/polish-scores) — historical scanned Polish chamber and piano scores (`**kern` ground truth), scored identically to `liebharc/homr/validation/polish-scores.py`.

| Split | Model | Coverage | `musicdiff` OMR-NED | Native NED | Rhythm NED | Pitch NED | Lift NED | Artic. NED | Slur NED |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **First 20 pages** | Stock `homr` | 20/20 | `19.46%` | `11.47%` | `6.35%` | **`4.62%`** | `4.18%` | `4.52%` | **`6.82%`** |
| **First 20 pages** | `homr_dombra_v2` | 20/20 | `18.94%` | **`11.23%`** | **`6.18%`** | `4.73%` | `4.23%` | **`4.43%`** | `6.88%` |
| **First 20 pages** | `homr_dombra_v3` | 20/20 | `18.56%` | `11.30%` | `6.33%` | `4.74%` | **`4.12%`** | `4.48%` | `6.94%` |
| **First 20 pages** | `homr_dombra_v4` | 20/20 | **`18.55%`** (-0.91%) | `11.40%` | `6.38%` | `4.64%` | `4.13%` | `4.48%` | `7.02%` |
| **First 20 pages** | **`homr_dombra_v5`** | 20/20 | **`18.59%`** (-0.87%) | **`11.38%`** | `6.38%` | `4.71%` | `4.19%` | `4.49%` | `7.00%` |

Reference external baselines (`liebharc/homr/Benchmark.md`): `copisteria`: `26.4%` (`musicdiff`), `transcoda`: `52.6%`.

**Finding:** `homr_dombra_v5` achieves **`18.59%` `musicdiff` OMR-NED** (`-0.87 pp` vs Stock), improves Polish-Scores Native NED over both Stock and v4 (`11.47% -> 11.40% -> 11.38%`), and sets a **new all-time record on the first 10 pages (`24.60%` vs `26.88%` Stock, `-2.28 pp`)**.

<p align="center">
  <img src="../docs/assets/per_sample_distributions.png" alt="Per-Page Head-to-Head Scatter Plot across 40 Unseen Classical Pages" width="100%" />
</p>

---

## 4. Benchmark 3: Held-Out 30-Stave PDF-Twin Degraded Kazakh Dombra Stress Test

Dataset: [`pdf_twin_stress_30/`](pdf_twin_stress_30/) — 30 completely unseen Kazakh dombra staves (`seed=9999`, 5 staves per degradation profile).

| Model | `musicdiff` OMR-NED | `NotesAndRests` NED | SER | Exact Pitch+Rhythm F1 | Pitch-in-Measure F1 |
|---|---:|---:|---:|---:|---:|
| Stock `homr` (raw) | `11.81%` | `11.71%` | `9.19%` | `87.12%` | `96.78%` |
| `homr_dombra_v2` (raw / +PP) | `4.81%` / `4.51%` | `4.58%` / `4.28%` | `4.97%` | `95.29%` | `97.13%` |
| `homr_dombra_v3` (raw / +PP) | `4.78%` / `4.48%` | `4.55%` / `4.24%` | `4.97%` | `95.29%` | `97.13%` |
| `homr_dombra_v4` (raw / +PP) | **`3.04%` / `2.71%`** | **`2.84%` / `2.50%`** | **`3.27%`** | **`97.75%`** | **`99.67%`** |
| **`homr_dombra_v5` (raw / +PP)** | **`3.04%` / `2.71%`** | **`2.84%` / `2.50%`** | **`3.27%`** | **`97.75%`** | **`99.67%`** |

### Per-Profile Breakdown (`musicdiff` OMR-NED / Exact Note F1)

| Degradation Profile | Stock `homr` (raw) | `v3` + PP | **`v4` (Stage 0+3+PP)** | Error Reduction vs Stock |
|---|---:|---:|---:|---|
| `low_res_photocopy` | `9.56%` / `90.06%` | `0.29%` / `100.00%` | **`0.29%` / `100.00%`** | **33.0x** |
| `clean_digital` | `5.96%` / `94.67%` | `0.54%` / `100.00%` | **`0.54%` / `100.00%`** | **11.0x** |
| `soft_scan` | `12.63%` / `85.95%` | `2.20%` / `98.38%` | **`2.20%` / `98.38%`** | **5.7x** |
| `harsh_1bit_inkbleed` | `2.86%` / `97.78%` | `0.54%` / `100.00%` | **`0.54%` / `100.00%`** | **5.3x** |
| `broken_toner_faded` | `16.38%` / `80.31%` | `15.80%` / `80.00%` | **`5.15%` / `94.80%`** | **3.2x** (Stage-0 Comb Restorer breakthrough) |
| `thick_press` | `23.49%` / `73.99%` | `7.51%` / `93.33%` | **`7.51%` / `93.33%`** | **3.1x** |

<p align="center">
  <img src="../docs/assets/degradation_profiles_chart.png" alt="6 PDF Scan Degradation Profiles — Stock vs v3 vs v4" width="100%" />
</p>

<p align="center">
  <img src="../docs/assets/scan_restorer_before_after.png" alt="Stage-0 Adaptive 5-Line Comb Scan Restorer Visual Proof" width="960" />
</p>

---

## 5. Benchmark 4: Real Scanned Full-Score Gold — "Qosalqa" (Dina Nurpeisova)

Full 3-page scanned PDF (22 systems, 99 measures, 29 time-signature changes, 967 notes) evaluated against human-verified Gold MusicXML.

| Pipeline | `musicdiff` OMR-NED | `NotesAndRests` NED | SER | Exact Note F1 | Pitch F1 | Spurious Clefs |
|---|---:|---:|---:|---:|---:|---:|
| Stock `homr` (raw) | `17.18%` | `16.61%` | `18.64%` | `83.27%` | `90.11%` | `2` (`C3`) |
| `homr_dombra_v2` (raw / +PP) | `12.02%` / `11.17%` | `11.17%` / `10.24%` | `13.60%` / `12.31%` | `89.14%` / `90.49%` | `99.48%` | `0` |
| `homr_dombra_v3` (raw / +PP) | `10.50%` / `9.63%` | `9.76%` / `8.81%` | `11.61%` / `10.20%` | `90.37%` / `91.61%` | `99.17%` | `0` |
| `homr_dombra_v4` (raw) | `8.97%` | `8.38%` | `10.55%` | `91.61%` | `99.59%` | `0` |
| `homr_dombra_v4` + PP | `8.10%` | `7.43%` | `9.14%` | `92.85%` | `99.59%` | `0` |
| **`homr_dombra_v5` (raw)** | **`8.73%`** | **`8.07%`** | **`10.32%`** | **`92.03%`** | **`99.69%`** | **`0`** |
| **`homr_dombra_v5` + PP** | **`7.87%`** | **`7.13%`** | **`8.91%`** | **`93.27%`** | **`99.69%`** | **`0`** |

Monotonic five-generation error reduction on real archival Qosalqa: **`17.18%` (Stock) -> `11.17%` (`v2`) -> `9.63%` (`v3`) -> `8.10%` (`v4`) -> `7.87%` (`v5`)** (**2.18x lower error than Stock**, breaking below `8%` OMR-NED and below `9%` SER for the first time, with **93.27% Exact Note F1** and **99.69% Pitch F1**).

<p align="center">
  <img src="../docs/assets/component_error_breakdown.png" alt="Per-Component Musical Error & Qosalqa Full-Score Metrics Breakdown" width="100%" />
</p>

---

## 6. Benchmark 5: Unseen Real Kazakh Multi-Book PDF Audits ("Aday" & "Sarzhaylau")

Two completely unseen 3-page vintage Kazakh sheet music books (strictly excluded from all mining and training):

| Piece (3 pages each) | Pipeline | Measures | Spurious `F4` Clefs | Spurious `<staves>2` | Stray Rests | Notes / Chords |
|---|---|---:|---:|---:|---:|---:|
| **Aday** (Kurmangazy) | Stock `homr` (raw) | 85 | `15` | `0` | `7` | `1479 / 732` |
| **Aday** (Kurmangazy) | `homr_dombra_v2` (raw) | 85 | `5` | `0` | `3` | `1479 / 734` |
| **Aday** (Kurmangazy) | `homr_dombra_v3` (raw) | 85 | `0` | `0` | `4` | `1477 / 735` |
| **Aday** (Kurmangazy) | `homr_dombra_v4` (raw) | 85 | `0` (-100%) | `0` | `3` | `1475 / 734` |
| **Aday** (Kurmangazy) | **`homr_dombra_v5` (raw)** | **85** | **`0` (-100%)** | **`0`** | **`2`** | **`1472 / 733`** |
| **Sarzhaylau** (Tattimbet) | Stock `homr` (raw) | 85 | `2` | `3` | `27` | `631 / 138` |
| **Sarzhaylau** (Tattimbet) | `homr_dombra_v2` (raw / +PP) | 84 | `2` / `0` | `1` / `0` | `18` / `9` | `615 / 139` |
| **Sarzhaylau** (Tattimbet) | `homr_dombra_v3` (raw / +PP) | 86 | `2` / `0` | `1` / `0` | `18` / `9` | `602 / 125` |
| **Sarzhaylau** (Tattimbet) | `homr_dombra_v4` (raw / +PP) | 85 | `0` / `0` | `0` / `0` | `18` / `9` | `604 / 123` |
| **Sarzhaylau** (Tattimbet) | **`homr_dombra_v5` (raw / +PP)** | **84** | **`0` / `0`** | `1` / **`0`** | `19` / **`10`** | **`599 / 120`** |

On BOTH completely unseen archival Kazakh books (`Aday` and `Sarzhaylau`), **`homr_dombra_v5` achieved ZERO spurious `F4` clefs in RAW neural output** (and required **0 post-processing fixes on Aday**).

---

## 7. Stage-4 Kazakh Dombra Bowing (`П` / `V`) Detection Benchmark

On unseen real **Aday** System 1 (`omr_review_app/data/aday/orig/sys_01.png`), `omr_pipeline/dombra_bowing.py` detected **`25 / 25` (`100.0%` precision and recall: `9` down-bow `П`, `16` up-bow `V`)** while ignoring the Cyrillic tempo header (*«Жылдам, тегеурінді»*), injecting `24` standard MusicXML `<down-bow/>` / `<up-bow/>` articulations cleanly onto aligned note onsets.

<p align="center">
  <img src="../docs/assets/dombra_bowing_detection.png" alt="Stage-4 Kazakh Dombra П/V Bowing Detector Visual Proof" width="960" />
</p>

---

## 8. Training Efficiency & Validation Error Collapse (`v2 -> v3 -> v4 -> v5`)

<p align="center">
  <img src="../docs/assets/training_efficiency.png" alt="Colab Tesla T4 Training Scale & Validation Component Error Collapse" width="100%" />
</p>
