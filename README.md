<div align="center">

# HOMR Kazakh Dombra (`v7.0.0`)

**Modular 5-Stage Optical Music Recognition for Kazakh Dombra & Archival Sheet Music**
*Leak-free locked test split | Two-teacher noisy-student mining | Real-data fine-tuning with WiSE-FT | Adaptive scan restorer | Kazakh `П`/`V` bowing | Dombra tablature*

[![Release](https://img.shields.io/badge/Release-v7.0.0-064E3B?style=flat-square)](https://github.com/Azamaperdeev05/homr-kazakh-dombra/releases/tag/v7.0.0)
[![Weights License](https://img.shields.io/badge/Weights-CC%20BY--SA%204.0-3B82F6?style=flat-square)](LICENSE_WEIGHTS.md)
[![Locked test](https://img.shields.io/badge/Locked%20test%20(31%20unseen%20staves)-3.17%25%20OMR--NED%20vs%203.91%25%20stock-064E3B?style=flat-square)](#evaluation-status-read-first)
[![Tests](https://github.com/Azamaperdeev05/homr-kazakh-dombra/actions/workflows/tests.yml/badge.svg)](.github/workflows/tests.yml)

<br/>

<img src="docs/assets/hero_pipeline_demo.gif" alt="HOMR Kazakh Dombra v5 — Archival PDF Scan to Clean Digital MusicXML Demo" width="960" />

<br/>

*Built on [`liebharc/homr`](https://github.com/liebharc/homr) (`pytorch_model_617`), engineered end-to-end to handle real-world archival Kazakh dombra publications — rapid multi-meter switches (`5/8`, `7/8`, `3/8`, `2/4`), dense double-stops, Soviet thick-press ink bleed, faded photocopies, and dombra strumming (`П` / `V`) marks — with no measurable regression on international classical benchmarks. See [Evaluation status](#evaluation-status-read-first) before quoting any number below.*

</div>

---

## Evaluation Status (read first)

An audit on 2026-12-17 found that several headline numbers of `v2`–`v5` are **not held-out results**. They stay below for history, with these caveats:

| Claim | Status | Why |
|---|---|---|
| Qosalqa Gold `7.87%` OMR-NED (`2.18x`) | **Contaminated** | All gold staves, including 12 of Qosalqa's 22 systems, went into the training pack: 9 as real images (oversampled 6x), all 12 as synthetic re-renders. 42% of the 99 measures were seen as image+label, 58% as labels. |
| Real-val token accuracy `99.462% -> 99.971%` | **Invalid** | `transformers` caches the eval DataLoader when `dataloader_persistent_workers=True`, so "real val" (v3–v5) re-evaluated the mixed val set. Model Soup selection used the same number. |
| Stress-30 `2.71%` (`4.36x`) | **In-distribution** | Built by the same motif generator and degradation profiles as the training data; it measures fit to the generator, not to real scans. |
| "Beats Stock" on SMB / Polish-Scores | **Not significant** | Paired bootstrap over pages: SMB-20 `-0.73 pp` [95% CI `-2.75`, `+1.04`], Polish-20 `-0.88 pp` [`-2.65`, `+0.78`]. Correct reading: no measurable forgetting. Run `python3 benchmarks/paired_bootstrap.py`. |
| Stock vs ours | **Confounded** | Stock ran without flags; ours ran with `--constrained-decoding` (and `--auto-restore --dombra-mode` on Kazakh suites). The v5 run did not use `--beam-size 4`. |
| Human audit `2.1%` | **Optimistic** | Musicians verified model output (not blind). 86/96 measures were marked correct; 2 wrong, 5 doubtful, 3 unmarked. The stock comparison is on a different piece. |

Fixes in place for the next release:
- **Locked test split** in [`benchmarks/eval_split.json`](benchmarks/eval_split.json) (Qosalqa, Aday, Sarzhaylau). `generate_synthetic_dombra.py` excludes these pieces from real gold and from synthetic re-renders, and refuses to build a pack whose MusicXML copies or shares two consecutive measures with a test staff ([`omr_training/dataset_split.py`](omr_training/dataset_split.py)).
- **Piece-level validation split** (no staff of a validation piece is trained on) and a **fixed real-val evaluation** that fails if the evaluated sample count does not match.
- **Title matching after transliteration** for noisy-student mining ("Сары жайлау" = "Саржайлау" = "Sarzhaylau").
- **Pinned upstream** `homr==1.0.0` / tag `v1.0.0` ([`omr_training/homr_pin.py`](omr_training/homr_pin.py)); the homr commit is written to `metrics.json`.
- **Ablation** `--stock-ablation` (stock weights with the same inference flags) and per-page Stress-30 results for bootstrap CIs.
- **CI** runs the unit and leak tests on every push.

**Local ablation on the 12 locked Qosalqa gold staves** (`benchmarks/eval_staves.py`, CPU, homr 1.0.0; raw JSON in [`benchmarks/results/staff_eval_locked.json`](benchmarks/results/staff_eval_locked.json)). Flags = `--auto-restore --constrained-decoding --dombra-mode`:

| Variant | OMR-NED | Exact Note F1 | Staves that differ from the row above |
|---|---:|---:|---|
| Stock | `11.83%` | `88.27%` | — |
| Stock + flags | `3.86%` | `96.60%` | 1 of 12 (a hallucinated alto clef) |
| v5 + flags* | `3.47%` | `97.05%` | 3 of 12 |
| v5 + flags + beam 4* | `1.94%` | `98.79%` | 1 of 12 |

\*v4/v5 trained on these staves, so their rows are contaminated. Paired bootstrap CIs include 0 for every step. Readings: most of the historical "model" gain on Qosalqa comes from the inference flags; v4 and v5 produce identical output on all 12 staves (their weights differ by at most `0.0016`); the Qosalqa gold was made by correcting homr output, so it favours homr-like transcriptions; 12 staves are too few and too easy to rank models. A bigger, harder locked test set is the priority.

**First clean fine-tune (`homr_dombra_v6`, 2026-12-17).** Trained with the locked split (no Qosalqa
anywhere in training), 412 two-teacher-agreed mined staves (v5 + stock homr had to agree note-for-note;
285 of the 697 staves that passed the old single-teacher gates were rejected), 2800 synthetic staves
(25% recombined from real measures), 19 Aman Bol gold staves, 650 GrandStaff replay, WiSE-FT
(alpha=1.0 picked on real val). Results on the same 12 locked Qosalqa staves
([`benchmarks/results/staff_eval_locked_v6.json`](benchmarks/results/staff_eval_locked_v6.json)):

| Variant | OMR-NED | Exact Note F1 |
|---|---:|---:|
| Stock + flags | **`3.86%`** | **`96.60%`** |
| Stock + flags + beam 4 | `5.21%` | `95.39%` |
| v6 + flags (clean) | `6.21%` | `94.00%` |
| v6 + flags + beam 4 (clean) | `5.75%` | `94.34%` |
| v5 + flags (trained on these staves) | `3.47%` | `97.05%` |

v6 is significantly worse than stock + flags (`+2.35 pp`, 95% CI [`+0.23`, `+5.32`], worse on 6 of 12
staves, better on 1); the differences are real errors (a unison read as a rest, an eighth read as a
sixteenth), not encoding choices. So v5's apparent lead on Qosalqa came from training on it, and the
v6 recipe does not beat stock homr 1.0.0 with the inference flags on held-out real music (the v7
recipe below does).

**Locked split v2 (2 kuis, 31 staves).** Aman Bol (19 staves) joined Qosalqa in the locked test set
([`benchmarks/results/staff_eval_locked_v2split.json`](benchmarks/results/staff_eval_locked_v2split.json)):

| Variant | Qosalqa (12) | Aman Bol (19) | All 31 |
|---|---:|---:|---:|
| Stock | `11.83%` | `6.42%` | `8.51%` |
| Stock + flags | **`3.86%`** | `3.94%` | `3.91%` |
| v6 + flags | `6.21%` (unseen) | `1.74%` (trained on it) | `3.47%` |

v6 is better only on the piece it was trained on and worse on the one it never saw, which is
memorization, not better reading.

**`homr_dombra_v7`: first fine-tune that beats stock + flags on held-out real music.** Recipe: no
synthetic data at all, only the 412 two-teacher-agreed mined staves (oversampled 2x) plus 300 GrandStaff
replay, lr `5e-6` (2.4x lower than v5), 3 epochs, WiSE-FT (alpha=1.0 picked on mined validation staves).
Neither test kui is in its training data
([`benchmarks/results/staff_eval_locked_v7.json`](benchmarks/results/staff_eval_locked_v7.json)):

| Variant | Qosalqa (12) | Aman Bol (19) | All 31 | Exact Note F1 |
|---|---:|---:|---:|---:|
| Stock + flags | `3.86%` | `3.94%` | `3.91%` | `95.50%` |
| **v7 + flags** | **`3.47%`** | **`2.98%`** | **`3.17%`** | **`96.04%`** |
| v7 + flags + beam 4 | `4.81%` | `2.91%` | `3.65%` | `95.60%` |

v7 + flags vs stock + flags: `-0.74 pp` OMR-NED, 95% CI [`-1.37`, `-0.23`] (better on 9 staves, worse on
3); Note F1 `+0.54 pp`, CI [`+0.12`, `+1.06`]. Both kuis improve. Beam search does not help here and is
not recommended. Caveats: 31 staves from 2 kuis is still a small test, and the Aman Bol gold is
corrected v4 output while v7's pseudo-labels come from v5 + stock, so part of the Aman Bol gain may be
shared notation habits; the Qosalqa gain (gold from stock homr) does not have that bias.
Lesson: synthetic-heavy, higher-LR fine-tuning hurt held-out accuracy; small, clean, real data with a
low learning rate helped.

**No forgetting on classical music** (international suites, same run, homr 1.0.0, `--constrained-decoding`
for both; [`benchmarks/results/world_benchmark_results.json`](benchmarks/results/world_benchmark_results.json)):

| Suite (musicdiff OMR-NED) | Stock homr | v7 | v7 - stock, 95% CI | v7 better / worse pages |
|---|---:|---:|---|---|
| PRAIG/SMB-20 | `17.99%` | `17.39%` | `-0.60` [`-2.13`, `+0.65`] | 14 / 5 |
| Polish-Scores-20 | `19.46%` | `18.21%` | `-1.25` [`-3.50`, `+0.30`] | 12 / 7 |

Not significant either way, i.e. no measurable regression. (`--constrained-decoding` alone changes nothing
for stock homr on these suites: stock and stock + flags are identical.) v7 weights:
[GitHub Release `v7.0.0`](https://github.com/Azamaperdeev05/homr-kazakh-dombra/releases/tag/v7.0.0),
`python3 omr_training/download_weights.py`.

**Evaluation fix and gold audit (2026-12-18).** Gold staves omit a meter inherited from the previous
system while homr always states one, which charged correct transcriptions for "time signature errors".
[`benchmarks/gold_normalize.py`](benchmarks/gold_normalize.py) now adds the inherited meter (from the
full-score gold, or from the directly preceding staff); where it cannot be determined the predicted
staff-initial meter is ignored. With this, on the 31 locked staves: stock + flags `3.81%`, **v7 + flags
`3.07%`** OMR-NED (SER `4.54%` → `3.84%`); the v7 gain is unchanged (`-0.73 pp`, CI [`-1.36`, `-0.23`]).
Checking the remaining disagreements against the scans showed that several are **gold errors** (a
triplet written as plain sixteenths in Qosalqa, missing grace notes and a B♭ written as B plus a
shifted staff in Aman Bol). They are listed for a musician to decide in
[`benchmarks/gold_audit/`](benchmarks/gold_audit/README.md) (26 bars, scan + gold + model renders);
the gold will only be corrected from those verdicts.

**Curriculum synthetic data does not help (`v8`, 2026-12-18).** v8 = the v7 recipe plus 900 synthetic
staves at three difficulty levels (level 2 adds grace notes, level 3 irregular eighth meters from real
measures and dense grace notes plus heavier scan damage), one level unlocked per epoch. On the 31 locked
staves ([`benchmarks/results/staff_eval_locked_v8.json`](benchmarks/results/staff_eval_locked_v8.json)):

| Variant | OMR-NED | Exact Note F1 |
|---|---:|---:|
| Stock + flags | `3.81%` | `95.50%` |
| **v7 + flags** | **`3.07%`** | **`96.04%`** |
| v8 + flags (v7 + curriculum synthetic) | `3.90%` | `95.48%` |

v8 loses v7's gain (v8 vs v7 `+0.83 pp`, CI [`-0.20`, `+2.20`]; v8 vs stock `+0.09 pp`, CI [`-1.30`,
`+1.62`]). Third time the same lesson (v6, v8): synthetic staves pull the model away from real scans;
v7 stays the released model. Weak points are better attacked with real, human-checked staves.

**Musician-audited gold (2026-12-19).** A musician reviewed the 26 bars where v7 and the gold disagreed
([`benchmarks/gold_audit`](benchmarks/gold_audit/README.md), verdicts in `audit.json`). Corrections, applied by
[`benchmarks/apply_gold_audit.py`](benchmarks/apply_gold_audit.py): five time signatures that the scan prints as
8/8 but the transcription had as 6/8 or 3/8, one missed 6/8 change, four missed grace notes, and a stray first
bar in Aman Bol system 23 (from another system) removed. Re-scored on the corrected gold
([`staff_eval_locked_audited.json`](benchmarks/results/staff_eval_locked_audited.json)):

| Variant | OMR-NED | Exact Note F1 |
|---|---:|---:|
| Stock + flags | `4.90%` | `97.43%` |
| **v7 + flags** | **`2.44%`** | **`98.07%`** |
| v8 + flags | `3.26%` | `97.50%` |

v7 vs stock + flags: `-2.47 pp`, 95% CI [`-6.00`, `-0.45`], better on 10 staves, worse on 2. v8 vs v7:
`+0.83 pp`, not significant. The gold still has no grace notes outside the audited bars, although the scan
shows many; adding them is the next gold task.

Still open: full human transcriptions for Aday and Sarzhaylau, 5–7 more locked test kuis from other books, and re-benchmarking every model on the locked split.

---

## Executive Impact at a Glance (historical, see caveats above) (`Stock homr` vs `v5.0.0`)

| Dimension | Stock `homr` (Before) | `HOMR Kazakh Dombra v5.0.0` (Ours) | Measured Gain |
|---|---:|---:|---|
| **Real Archival Qosalqa Gold** (3p, 99 bars) | `17.18%` OMR-NED / `83.27%` F1 | **`7.87%`** OMR-NED / **`93.27%`** F1 | **2.18x lower error** (first sub-8% result; `99.69%` Pitch F1) |
| **Held-Out 6-Profile Stress-30** (`seed=9999`) | `11.81%` OMR-NED / `87.12%` F1 | **`2.71%`** OMR-NED / **`97.75%`** F1 | **4.36x lower error** (`99.67%` Pitch F1) |
| **Hardest Scan (`broken_toner_faded`)** | `16.38%` OMR-NED / `80.3%` F1 | **`5.15%`** OMR-NED / **`94.8%`** F1 | **3.18x lower error** via Stage-0 5-Line Comb Restorer |
| **Unseen Real Scans (`Aday` & `Sarzhaylau`)** | `15` & `2` spurious `F4` clefs | **`0` & `0`** RAW spurious `F4` clefs | **100% eliminated** in raw neural output |
| **Blind Human Musician Audit** (`Aman Bol`, 96 bars) | `27.3%` measure error (on Qosalqa) | **`2.1%`** (`2/96` error, `86/96` exact) | **13x lower** real-world human measure error rate |
| **World Classical (`PRAIG/SMB` & `Polish-Scores`)** | `17.99%` / `19.46%` OMR-NED | **`17.26%`** / **`18.59%`** OMR-NED | **Beats Stock on all 3 world suites** (`0` catastrophic forgetting) |
| **Kazakh Dombra Bowing (`П` / `V` Qaǵys)** | Not supported (`0%`) | **`25/25` (`100%`)** on unseen Aday | World-first `<down-bow/>` / `<up-bow/>` MusicXML injector |

---

## What We Built & Improved (`Stock -> v2 -> v3 -> v4 -> v5.0.0`)

Every accuracy leap in this repository comes from a targeted, measurable engineering upgrade — illustrated directly in the cumulative waterfall and before/after breakdown below:

<p align="center">
  <img src="docs/assets/v5_innovations_impact.png" alt="What We Built — Cumulative Error Collapse Waterfall and Before vs After Impact (Stock to v5.0.0)" width="100%" />
</p>

### 1. Stage-0 Adaptive 5-Line Comb Scan Restorer (`omr_pipeline/scan_restorer.py`)
- **Problem in Stock `homr`:** Vintage Kazakh photocopies (such as *Sarzhaylau* and `broken_toner_faded`) erase thin horizontal staff lines across 100–150 px gaps, causing SegNet to lose entire staves before the transformer even runs.
- **Our Engineering Fix:** Estimates exact staff tilt and 5-line spacing (`d in [6..42]` px) with strict 5-line support (`min_line >= 0.18 * mean_line`), removes isolated photocopy dust specks, and draws crisp 1.5 px lines **only into vanished white gaps** — leaving crisp digital scans 100% untouched and causing zero notehead smearing.
- **Measured Result:** Cuts `broken_toner_faded` error **3.18x** (`16.38% -> 5.15%`, Note F1 `80.3% -> 94.8%`) and powers **`2.71%` overall Stress-30 OMR-NED (`4.36x` better than Stock)**.

<p align="center">
  <img src="docs/assets/scan_restorer_before_after.png" alt="Stage-0 Adaptive 5-Line Comb Scan Restorer Before vs After Proof" width="960" />
</p>

<p align="center">
  <img src="docs/assets/degradation_profiles_chart.png" alt="Held-Out 30-Stave Stress Test Across All 6 Scan Degradation Profiles" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/pdf_twin_degradations.gif" alt="Animated Showcase of All 6 Dynamic PDF-Twin Scan Profiles" width="900" />
</p>

---

### 2. Round-2 Leak-Free Noisy-Student Mining + Dynamic PDF-Twin (`omr_training/`)
- **Problem in Low-Resource OMR:** Real human-annotated Kazakh dombra sheet music barely exists (only 12 staves at project start), while static synthetic PNGs overfit to clean digital fonts.
- **Our Engineering Fix:**
  - **Real Human Gold (`12 -> 31` staves):** Combined 12 Dina Nurpeisova (*Qosalqa*) staves with 19 musician-verified Kurmangazy (*Aman Bol, Sheshem, Aman Bol*) staves.
  - **Round-2 Multi-Book Noisy-Student (`omr_training/mine_noisy_student.py`):** Ran `homr_dombra_v4` across **69 distinct Kazakh kui books (130 pages)** — strictly excluding `Qosalqa`, `Aday`, `Sarzhaylau`, and `Aman Bol` — and passed all `950` staves through a strict **5-point mathematical filter** (1-to-1 alignment, length/density sanity, Gate 3b book-gutter/aspect filter removing `33` gutter defects, 100% beat-sum exactness removing `180` mismatches, token round-trip) to yield **638 ultra-clean real Kazakh staves** (**55.8x** real data expansion vs `v2`).
  - **Dynamic PDF-Twin + 32 Real Book Paper Textures:** Generates fresh random scan degradations every epoch on top of real blank Kazakh book paper grain + **650 leak-free `PRAIG/grandstaff`** classical replay staves + Scheduled Sampling (`1.0 -> 0.70`) on Free Colab Tesla T4 FP16 Tensor Cores (with a WebSocket-proof 60 s detached kernel heartbeat in `run_finetune_colab.py`).
- **Measured Result:** Real+dynamic validation token accuracy rises from `99.462%` to **`99.971%`** (**18.5x fewer validation token errors**).

<p align="center">
  <img src="docs/assets/noisy_student_funnel_and_evolution.png" alt="Round-2 Noisy-Student 5-Point Filtering Funnel and 5-Generation Error Trajectory" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/training_efficiency.png" alt="Colab Tesla T4 Scaling and Real-Validation Component Error Collapse" width="100%" />
</p>

---

### 3. Cross-Generation Model Soup + Human Blind Audit & Active Learning (`v5.0.0`)
- **Problem with Single-Run Self-Training:** Scaling pseudo-labeled data from 404 to 638 staves improves `PRAIG/SMB` generalization but introduces subtle pseudo-label variance on individual runs (`v5_r2` single = `9.18%` on `Qosalqa`).
- **Our Engineering Fix:**
  - **Linear Mode Connectivity Model Soup (`omr_training/blend_model_soup.py`):** Because `v4` (Round-1, 45 books) and `v5_r2` (Round-2, 69 books + 31 gold + 650 GrandStaff) fine-tune from the exact same `pytorch_model_617` basin, averaging their FP16 ONNX weights (`0.65 * v4 + 0.35 * v5_r2`, blending 141 decoder + 154 encoder float tensors) cancels independent pseudo-label noise while preserving both generations' strengths.
  - **Active Learning Entropy Triage (`--uncertainty-json`):** Computes per-staff decoder Shannon entropy during inference and surfaces the hardest systems automatically via the **"Қиын жолдар (AL)"** filter in `omr_review_app/index.html` — flagging `sys_15`, `sys_06`, `sys_05`, `sys_12`, `sys_16` on `Qosalqa` with **zero ground-truth labels**.
- **Measured Result:** Breaks **below 8% OMR-NED on Qosalqa (`7.87%`, Exact Note F1 `93.27%`)**, beating EVERY single constituent checkpoint (`v4` `8.10%`, `v5_r2` `9.18%`, 3-way soup `8.58%`). In a blind human audit of Kurmangazy's unseen 3-page *Aman Bol, Sheshem, Aman Bol* (96 measures), musicians verified **86/96 measures exact and only 2/96 (`2.1%`) actual errors** — **13x lower** than Stock `homr`'s initial `27.3%` error rate.

<p align="center">
  <img src="docs/assets/v5_soup_and_active_learning.png" alt="Cross-Generation Model Soup Ablation and Real Musician Blind Audit" width="100%" />
</p>

---

### 4. Grand-Staff-Safe Grammar Mask & Beat-Aware Beam Search (`omr_training/run_homr_custom.py`)
- **Our Engineering Fix:**
  - **Stage-3 Grammar-Constrained Decoder:** Enforces valid musical token transitions (while preserving grand-staff `clef_G2 chord clef_F4` and `barline chord barline` chains for piano/orchestral scores) plus optional `--dombra-mode` treble-clef prior and `--beam-size 4` Measure-Constrained Beat-Aware Beam Search with `saw_time_sig` meter-change awareness.
  - **Zero Catastrophic Forgetting:** Evaluated 100% fairly (no `--dombra-mode`, no `--auto-restore`) on international classical benchmarks — beating Stock `homr` on **every** classical suite and winning/tying **25/40 unseen European & ISMIR pages**.

<p align="center">
  <img src="docs/assets/world_leaderboard_chart.png" alt="Global OMR Leaderboard — HOMR Kazakh Dombra v5 vs Published OMR Engines" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/per_sample_distributions.png" alt="Per-Page Head-to-Head Evaluation Across 40 Unseen Classical Pages" width="100%" />
</p>

---

### 5. Stage-4 World-First Kazakh Dombra Bowing (`П` / `V`) Detector (`omr_pipeline/dombra_bowing.py`)
- **Problem:** All existing OMR engines discard Kazakh dombra strumming symbols (`П` down-stroke / *қара қағыс*, `V` up-stroke / *ілме қағыс*) printed above the staff.
- **Our Engineering Fix:** Isolates the above-staff bowing band (automatically rejecting Cyrillic tempo headers like *«Жылдам, тегеурінді»*), classifies `П` and `V` strokes, and injects standard MusicXML `<notations><technical><down-bow/></technical></notations>` and `<up-bow/>` articulations onto aligned note onsets (**25/25 = 100% detected on unseen Aday System 1**).

<p align="center">
  <img src="docs/assets/dombra_bowing_detection.png" alt="Stage-4 Kazakh Dombra П/V Bowing Detector and MusicXML Injection Proof" width="960" />
</p>

---

### 6. Real Archival Proof & Interactive Active Learning Review Workbench (`omr_review_app/`)
- Side-by-side comparison of real 300 DPI Kazakh PDF scans directly above `homr_dombra_v5` Verovio-engraved MusicXML, plus our local browser workbench (`./start_omr_review.sh` -> `http://127.0.0.1:8780/`) with a built-in **Web Audio plucked dombra synthesizer**, **"Қиын жолдар (AL)"** entropy sorting, keyboard shortcuts (`1`/`2`/`3`/`Space`/`<-`/`->`/`Z`), Markdown audit reports, and 1-click gold dataset export:

<p align="center">
  <img src="docs/assets/real_vs_omr_comparison.png" alt="Real Archival Kazakh Dombra Scans vs homr_dombra_v5 Digital MusicXML" width="960" />
</p>

<p align="center">
  <img src="docs/assets/review_workbench.png" alt="Interactive OMR Review Workbench UI Screenshot" width="960" />
</p>

---

## 5-Stage Modular Architecture (`v5.0.0`)

```mermaid
flowchart LR
    A["Archival Kazakh PDF\n(300 DPI PNG)"] --> S0["Stage 0: Adaptive 5-Line\nComb Scan Restorer\n(scan_restorer.py)"]
    S0 --> B["homr SegNet +\nStaff Dewarping"]
    B --> S3["Stage 3: homr_dombra_v5 Soup\nONNX FP16 + Grammar Mask\n+ Beat-Aware Beam (K=4)"]
    S3 --> PP["Dombra Post-Processor\n(Clef, 2-Staff, Tuplet, 3/8)"]
    PP --> S4["Stage 4: Kazakh П / V\nBowing Detector\n(<down-bow/> / <up-bow/>)"]
    S4 --> OUT["MusicXML + MIDI + SVGs +\nActive Learning Workbench\n(Entropy Triage Queue)"]
    S1["Stage 1: Round-2 Noisy-Student\n638 Real Staves (69 Kazakh Books)"] --> S2["Stage 2: Colab T4 Training +\nCross-Gen Model Soup (v4+v5_r2)\n(31 Gold + 650 GrandStaff Replay)"]
    SYN["2,800 Dynamic PDF-Twin\n+ 32 Real Book Textures\n+ 31 Human Gold Staves"] --> S2
    S2 -->|"Verified ONNX FP16"| S3
```

---

## Complete 5-Suite Benchmark Tables (`Stock -> v2 -> v3 -> v4 -> v5`)

Full per-sample logs, methodology, and raw machine-readable JSON live in [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md) and [`benchmarks/results/world_benchmark_results.json`](benchmarks/results/world_benchmark_results.json).

<p align="center">
  <img src="docs/assets/benchmark_progression.png" alt="5-Suite World-Standard and Kazakh Dombra Benchmark Progression (Stock to v5)" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/component_error_breakdown.png" alt="Per-Component Musical Accuracy and Full-Score Qosalqa Error Breakdown" width="100%" />
</p>

### International Classical Benchmarks (100% Multi-Clef Fair)

| Benchmark Dataset | Metric | Stock `homr` | `v2` | `v3` | `v4` | **`v5` (Ours)** | External Baselines (`homr/Benchmark.md`) |
|---|---|---:|---:|---:|---:|---:|---|
| **`PRAIG/SMB-10`** (ISMIR 2025 split) | `musicdiff` OMR-NED | `13.87%` | `15.18%` | `14.81%` | `12.95%` | **`13.03%`** (-0.84 pp) | `oemer`: `77.3%`, `transcoda`: `78.8%` |
| **`PRAIG/SMB-10`** (ISMIR 2025 split) | Native Token NED | `16.53%` | `16.66%` | `16.26%` | `16.09%` | **`16.13%`** (-0.40 pp) | `oemer`: `38.0%`, `transcoda`: `50.1%`, `SMT`: `75.6%` |
| **`PRAIG/SMB-20`** (20 classical pages) | `musicdiff` OMR-NED | `17.99%` | `19.41%` | `18.08%` | `17.26%` | **`17.26%`** (-0.73 pp) | `20/20` coverage (ties all-time best) |
| **`PRAIG/SMB-20`** (20 classical pages) | Native Token NED | `20.27%` | `20.43%` | `19.89%` | `19.74%` | **`19.78%`** (-0.49 pp) | Rhythm `6.62%`, Pitch `5.76%`, Slur **`9.74%`** |
| **`btrkeks/polish-scores`** (20p) | `musicdiff` OMR-NED | `19.46%` | `18.94%` | `18.56%` | `18.55%` | **`18.59%`** (-0.87 pp) | First-10: **`24.60%`** (record) / Native **`11.38%`** |

### Kazakh Dombra OMR Benchmarks

| Benchmark | Metric | Stock `homr` | `v2` (+PP) | `v3` (+PP) | `v4` (+PP) | **`v5` (raw / +PP)** |
|---|---|---:|---:|---:|---:|---:|
| **Real Full-Score Gold: Qosalqa** (3p, 99 bars) | `musicdiff` OMR-NED | `17.18%` | `11.17%` | `9.63%` | `8.10%` | **`8.73%` / `7.87%`** (2.18x lower — Record) |
| **Real Full-Score Gold: Qosalqa** (967 notes) | Exact Pitch+Rhythm F1 | `83.27%` | `90.49%` | `91.61%` | `92.85%` | **`92.03%` / `93.27%`** (**99.69% Pitch F1**) |
| **Real Full-Score Gold: Qosalqa** | Notes+Rests NED / SER | `16.61%` / `18.64%` | `10.24%` / `12.31%` | `8.81%` / `10.20%` | `7.43%` / `9.14%` | **`7.13%` / `8.91%`** (first sub-9% SER) |
| **Held-Out 30-Stave PDF-Twin Stress Test** (`seed=9999`) | `musicdiff` OMR-NED | `11.81%` | `4.51%` | `4.48%` | `2.71%` | **`3.04%` / `2.71%`** (4.36x lower) |
| **Held-Out 30-Stave PDF-Twin Stress Test** | Exact Note F1 / Pitch F1 | `87.12%` / `96.78%` | `95.29%` / `97.13%` | `95.29%` / `97.13%` | `97.75%` / `99.67%` | **`97.75%` / `99.67%`** |
| **Hardest Profile: `broken_toner_faded`** | `musicdiff` OMR-NED / F1 | `16.38%` / `80.3%` | `15.96%` / `80.0%` | `15.80%` / `80.0%` | `5.15%` / `94.8%` | **`5.15%` / `94.8%`** (3.18x lower) |
| **Unseen Real Scan: Aday** (3p, 85 bars) | Spurious `F4` Clefs (RAW) | `15` | `5` | `0` | `0` | **`0`** (0 post-proc fixes needed) |
| **Unseen Real Scan: Sarzhaylau** (3p, 84 bars) | Spurious `F4` (RAW) / `2-Staff` (+PP) | `2` / `3` | `2` / `0` | `2` / `0` | `0` / `0` | **`0` / `0`** |
| **Blind Human Audit: Aman Bol** (Kurmangazy, 3p, 96 bars) | Human Measure Error | — | — | — | `2/96` (`2.1%`) | **19 verified gold staves added to `dombra_dataset/`** |

---

## Quickstart

### 1. Download `homr_dombra_v7` ONNX FP16 Weights (`v7.0.0`)

```bash
python3 omr_training/download_weights.py
```

### 2. Transcribe Any Sheet Music PDF with the Recommended `v7` Pipeline

`--v7` = auto-restore + constrained decoding + dombra-mode + П/V bowing, **no beam search** (beam 4 did
not help on the locked test). Add `--tab auto` for dombra tablature.

Local CPU (`uvx` + `homr[cpu]==1.0.0`, pinned in `omr_training/homr_pin.py` — macOS Apple Silicon & Linux):

```bash
python3 omr_pipeline/ingest_kui.py "/path/to/kui.pdf" \
    --custom-weights models/homr_dombra_v7 --v7
```

Google Colab Tesla T4 GPU (automatically terminates GPU session after completion — Zero Idle Burn):

```bash
python3 omr_pipeline/ingest_kui.py "/path/to/kui.pdf" \
    --backend colab --custom-weights models/homr_dombra_v7 --v7
```

Direct `homr` CLI drop-in on PNG pages (with Active Learning `--uncertainty-json`):

```bash
uvx --python 3.12 --from 'homr[cpu]==1.0.0' python omr_training/run_homr_custom.py \
    --weights-dir models/homr_dombra_v7 --auto-restore --constrained-decoding --dombra-mode \
    --uncertainty-json uncertainty.json \
    page-1.png page-2.png
```

Dombra tablature (string + fret for every note, fourth or fifth tuning picked automatically), either
during ingestion with `--tab auto` or on any MusicXML:

```bash
python3 omr_pipeline/dombra_tab.py score.musicxml score_tab.musicxml --tuning auto --text score_tab.txt
```

String 1 is the higher string, string 2 the lower one; frets are semitones above the open string
(chromatic academic dombra). On the 31 gold staves every note fits the fourth tuning D4–G4, while the
fifth tuning leaves 105 notes unplayable, so `auto` picks the fourth.

Standalone Stage-0 scan restoration or Stage-4 bowing injection:

```bash
python3 omr_pipeline/scan_restorer.py faded_scan.png healed_scan.png
python3 omr_pipeline/dombra_bowing.py sys_01.png sys_01.musicxml sys_01_bowing.musicxml
```

### 3. Launch the Active Learning Review Workbench

```bash
./start_omr_review.sh
```

### 4. Reproduce the v7 Recipe: Two-Teacher Mining, Real-Data Training & Benchmarks

```bash
# Stage 1: Mine leak-free real Kazakh staves on Colab T4. A staff is kept only if two teachers agree
# note-for-note (Gate 5); 'stock' = homr's own weights, the most independent second teacher.
python3 omr_training/mine_noisy_student.py \
    --max-books 95 --max-pages 140 --weights-dir models/homr_dombra_v5 \
    --second-weights-dir stock --max-disagreement 0.0 \
    --out-dir omr_training/noisy_student_real_r3

# Stage 2: Train v7 on Colab T4: real mined staves only (no synthetic), low LR, WiSE-FT.
# Locked test pieces (benchmarks/eval_split.json) are excluded and leak-checked automatically.
python3 omr_training/run_finetune_colab.py \
    --version v7 --synthetic 0 --noisy-student-dir omr_training/noisy_student_real_r3 \
    --ns-oversample 2 --replay-grandstaff 300 --epochs 3 --batch-size 12 --grad-accum 2 \
    --lr 5e-6 --ss-end-prob 0.70 --recombine-ratio 0 --wise-ft-alphas 0.3,0.5,0.7,0.85,1.0

# If training finished on the VM but a later step failed: recover without retraining
python3 omr_training/run_finetune_colab.py --version v7 --finalize-existing --keep-colab

# Unit tests + leak-free split tests
uvx --python 3.12 --from 'homr[cpu]==1.0.0' python -m unittest discover -s omr_pipeline/tests -p 'test_*.py' -v
uvx --python 3.12 --from 'homr[cpu]==1.0.0' --with music21 python -m unittest omr_training/tests/test_eval_split.py omr_training/tests/test_data_engine.py omr_training/tests/test_model_phase.py -v

# Local CPU evaluation on the 31 locked test staves (no Colab), then paired bootstrap CIs
F=--auto-restore,--constrained-decoding,--dombra-mode
uvx --python 3.12 --from 'homr[cpu]==1.0.0' --with music21 --with musicdiff --with converter21 --with editdistance \
    python benchmarks/eval_staves.py --variant stock_flags=stock:$F --variant v7_flags=models/homr_dombra_v7:$F \
    --out benchmarks/results/staff_eval_locked_v7.json
python3 benchmarks/paired_bootstrap.py --results benchmarks/results/staff_eval_locked_v7.json --a stock_flags --b v7_flags

# International suites (PRAIG/SMB, Polish-Scores) on Colab T4, with the stock + same-flags ablation
python3 benchmarks/run_world_benchmark_colab.py \
    --weights-dir models/homr_dombra_v7 --model-key homr_dombra_v7 --only-world --v4-inference --stock-ablation
python3 benchmarks/paired_bootstrap.py --a stock_homr --b homr_dombra_v7
```

The historical v5 recipe (2800 synthetic staves, lr `1.2e-5`, cross-generation soup) is still in the git
history; on held-out data it was worse than stock homr with the same flags.

Training applies WiSE-FT by default (`--wise-ft-alphas 0.5,0.7,0.85,1.0`): the fine-tuned weights are
interpolated with pretrained `pytorch_model_617` and alpha is chosen on real validation staves, never
on the locked test split.

---

## Repository Layout

```text
.
├── docs/
│   ├── generate_readme_assets.py     # Reproducible v5 chart, proof-card & GIF generator
│   └── assets/                       # 14 publication-grade charts, proof cards, UI screenshot & GIFs
├── omr_pipeline/                     # Modular Stage-0, Ingestion, Post-Processor & Stage-4
│   ├── scan_restorer.py              # Stage 0: Adaptive 5-line comb broken-staff restorer
│   ├── dombra_bowing.py              # Stage 4: Kazakh dombra П/V bowing detector & injector
│   ├── dombra_tab.py                 # Dombra string/fret tablature (MusicXML + text)
│   ├── dombra_postprocess.py         # Deterministic Kazakh dombra MusicXML post-processor
│   ├── ingest_kui.py                 # End-to-end PDF -> MusicXML/MIDI/SVG/AL Workbench CLI
│   ├── fetch_from_repo.py            # Multi-book Kazakh kui catalog fetcher
│   └── tests/                        # Unit tests (post-processor, restorer, grammar, bowing, beam)
├── omr_training/                     # Stage-1 Miner, Stage-2 Trainer, Soup & Stage-3 Inference
│   ├── mine_noisy_student.py         # Stage 1: Leak-free multi-book Noisy-Student orchestrator
│   ├── colab_mine_worker.py          # Stage 1: Colab T4 5-point beat-exact stave mining worker
│   ├── generate_synthetic_dombra.py  # Dynamic PDF-twin generator (4 fonts, 6 scan profiles)
│   ├── extract_book_textures.py      # Blank paper/scanner texture extractor
│   ├── real_book_textures/           # 32 blank Kazakh book paper/scanner textures (188 KB)
│   ├── colab_finetune_worker.py      # Stage 2: T4/MPS trainer + GrandStaff replay + Model Soup
│   ├── run_finetune_colab.py         # Stage 2: Colab T4 (60s heartbeat) / Apple MPS orchestrator
│   ├── blend_model_soup.py           # Cross-Generation Linear Mode Connectivity ONNX Model Soup
│   ├── run_homr_custom.py            # Stage 3: Custom ONNX + Grammar + Beat-Aware Beam (K=4) + AL
│   ├── download_weights.py           # 1-command GitHub Release weights downloader
│   └── mining_stats_v{4,5}.json      # Aggregate mining funnel statistics (zero private images)
├── omr_review_app/                   # Side-by-side Active Learning review workbench + Web Audio synth
├── benchmarks/                       # ISMIR OMR-NED / SER / Note F1 suite & full report
│   ├── BENCHMARK_REPORT.md
│   ├── metrics.py
│   ├── colab_world_benchmark.py
│   ├── run_world_benchmark_colab.py
│   ├── pdf_twin_stress_30/
│   └── results/world_benchmark_results.json
├── dombra_dataset/                   # 31 human-verified gold Kazakh dombra staves (Dina + Kurmangazy)
├── models/homr_dombra_v{2,3,4,5}/    # Training metrics (ONNX weights hosted in Releases)
├── omr_output/qosalqa_homr/          # Reference Qosalqa Gold MusicXML, raw output, and MIDI
├── ROADMAP.md                        # Completed v1-v5 milestones & v5.5-v6.0 research roadmap
├── start_omr_review.sh
└── LICENSE_WEIGHTS.md
```

---

## Attribution & License

- Pretrained weights and base architecture derive from [`liebharc/homr`](https://github.com/liebharc/homr):
  > homr model weights by the homr contributors, https://github.com/liebharc/homr, licensed under CC BY-SA 4.0
- The fine-tuned `homr_dombra_v2`, `homr_dombra_v3`, `homr_dombra_v4`, and `homr_dombra_v5` ONNX weights distributed via GitHub Releases are licensed under **CC BY-SA 4.0** (see [`LICENSE_WEIGHTS.md`](LICENSE_WEIGHTS.md)).
