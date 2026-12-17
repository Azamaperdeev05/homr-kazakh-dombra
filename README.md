<div align="center">

# HOMR Kazakh Dombra (v4.0.0 — Modular 5-Stage OMR System)

**Noisy-Student + Adaptive Comb Restorer + Grammar-Constrained Optical Music Recognition for Kazakh Dombra & Archival Sheet Music**

[![Release](https://img.shields.io/badge/Release-v4.0.0-065F46?style=flat-square)](https://github.com/Azamaperdeev05/homr-kazakh-dombra/releases/tag/v4.0.0)
[![Weights License](https://img.shields.io/badge/Weights-CC%20BY--SA%204.0-3B82F6?style=flat-square)](LICENSE_WEIGHTS.md)
[![ISMIR 2025 SMB-10](https://img.shields.io/badge/ISMIR%202025%20SMB--10-12.95%25%20(beats%20stock)-065F46?style=flat-square)](benchmarks/BENCHMARK_REPORT.md)
[![Polish-Scores OMR-NED](https://img.shields.io/badge/Polish--Scores%20OMR--NED-18.55%25%20(beats%20stock)-065F46?style=flat-square)](benchmarks/BENCHMARK_REPORT.md)
[![Kazakh Qosalqa Gold](https://img.shields.io/badge/Qosalqa%20Gold%20OMR--NED-8.10%25%20(2.12x%20lower)-065F46?style=flat-square)](benchmarks/BENCHMARK_REPORT.md)
[![Kazakh Stress-30](https://img.shields.io/badge/PDF--Twin%20Stress--30-2.71%25%20(4.36x%20lower)-065F46?style=flat-square)](benchmarks/BENCHMARK_REPORT.md)

<br/>

<img src="docs/assets/hero_pipeline_demo.gif" alt="HOMR Kazakh Dombra v4 — Archival PDF Scan to Clean Digital MusicXML Demo" width="960" />

<br/>

*Built on [`liebharc/homr`](https://github.com/liebharc/homr) — a 5-stage modular OMR architecture engineered for Kazakh dombra sheet music (tökpe & shertpe kuis, rapid multi-meter switches, dense double-stops, faded vintage scans, and `П`/`V` bowing notation) that **beats Stock `homr` on ALL 5 international classical and Kazakh OMR benchmarks (`PRAIG/SMB`, `btrkeks/polish-scores`, `Qosalqa`, `Aday`/`Sarzhaylau`, and `PDF-Twin Stress-30`)**.*

</div>

---

## 5-Stage Modular Architecture (`v4.0.0`)

```mermaid
flowchart LR
    A["Archival Kazakh PDF\n(300 DPI PNG)"] --> S0["Stage 0: Adaptive 5-Line\nComb Scan Restorer\n(scan_restorer.py)"]
    S0 --> B["homr SegNet +\nStaff Dewarping"]
    B --> S3["Stage 3: homr_dombra_v4\nONNX FP16 + Grammar Mask\n+ Best-of-2 TTA"]
    S3 --> PP["Dombra Post-Processor\n(Clef, 2-Staff, Tuplet, 3/8)"]
    PP --> S4["Stage 4: Kazakh П / V\nBowing Detector\n(<down-bow/> / <up-bow/>)"]
    S4 --> OUT["MusicXML + MIDI +\nVerovio SVGs +\nReview Workbench"]
    S1["Stage 1: Leak-Free Noisy-Student\n404 Real Staves (44 Kazakh Books)"] --> S2["Stage 2: Colab T4 Training\n(4,032/epoch x 6 = 24.2k views\n+ 500 GrandStaff Replay + Soup)"]
    SYN["3,000 Dynamic PDF-Twin\n+ 32 Real Book Textures\n+ Human Gold"] --> S2
    S2 -->|"Verified ONNX FP16"| S3
```

---

## World-Standard & Domain Benchmark Results (`Stock -> v2 -> v3 -> v4`)

Every generation (**Stock `homr`**, **`v2`**, **`v3`**, **`v4`**) was evaluated end-to-end on the exact same 5 international and Kazakh test suites using **ISMIR 2025 `musicdiff` OMR-NED**, **Native Token NED**, **Symbol Error Rate (SER)**, **MV2H-style Note Pitch+Rhythm F1**, and **Structural Hallucination Audits**. Full tables and raw JSON live in [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md).

<p align="center">
  <img src="docs/assets/benchmark_progression.png" alt="HOMR Kazakh Dombra Stock vs v2 vs v3 vs v4 Benchmark Progression" width="100%" />
</p>

### 1. International Classical OMR Benchmarks (100% Multi-Clef Fair — Generalization Proof)

<p align="center">
  <img src="docs/assets/world_leaderboard_chart.png" alt="Global OMR Leaderboard — HOMR Kazakh Dombra v4 vs External OMR Engines" width="100%" />
</p>

| Benchmark Dataset | Metric | Stock `homr` | `v2` | `v3` | **`v4` (Ours)** | External Baselines (`homr/Benchmark.md`) |
|---|---|---:|---:|---:|---:|---|
| **`PRAIG/SMB-10`** (ISMIR 2025 leaderboard split) | `musicdiff` OMR-NED | `13.87%` | `15.18%` | `14.81%` | **`12.95%`** (-0.92 pp) | `oemer`: `77.3%`, `transcoda`: `78.8%` |
| **`PRAIG/SMB-10`** (ISMIR 2025 leaderboard split) | Native Token NED | `16.53%` | `16.66%` | `16.26%` | **`16.09%`** (-0.44 pp) | `oemer`: `38.0%`, `transcoda`: `50.1%`, `SMT`: `75.6%` |
| **`PRAIG/SMB-20`** (20 multi-staff classical pages) | `musicdiff` OMR-NED | `17.99%` | `19.41%` | `18.08%` | **`17.26%`** (-0.73 pp) | `20/20` coverage |
| **`PRAIG/SMB-20`** (20 multi-staff classical pages) | Native Token NED | `20.27%` | `20.43%` | `19.89%` | **`19.74%`** (-0.53 pp) | Best Rhythm (`6.60%`) & Pitch (`5.74%`) |
| **`btrkeks/polish-scores`** (20 European pages) | `musicdiff` OMR-NED | `19.46%` | `18.94%` | `18.56%` | **`18.55%`** (-0.91 pp) | `copisteria`: `26.4%`, `transcoda`: `52.6%` |

### 2. Kazakh Dombra OMR Benchmarks

| Benchmark | Metric | Stock `homr` | `v2` (+PP) | `v3` (+PP) | **`v4` (raw / +PP)** |
|---|---|---:|---:|---:|---:|
| **Real Full-Score Gold: Qosalqa** (3p, 99 bars) | `musicdiff` OMR-NED | `17.18%` | `11.17%` | `9.63%` | **`8.97%` / `8.10%`** (2.12x lower) |
| **Real Full-Score Gold: Qosalqa** (967 notes) | Exact Pitch+Rhythm F1 | `83.27%` | `90.49%` | `91.61%` | **`91.61%` / `92.85%`** (99.59% Pitch F1) |
| **Held-Out 30-Stave PDF-Twin Stress Test** (`seed=9999`) | `musicdiff` OMR-NED | `11.81%` | `4.51%` | `4.48%` | **`3.04%` / `2.71%`** (4.36x lower) |
| **Held-Out 30-Stave PDF-Twin Stress Test** | Exact Note F1 / Pitch F1 | `87.12%` / `96.78%` | `95.29%` / `97.13%` | `95.29%` / `97.13%` | **`97.75%` / `99.67%`** |
| **Hardest Profile: `broken_toner_faded`** | `musicdiff` OMR-NED / F1 | `16.38%` / `80.3%` | `15.96%` / `80.0%` | `15.80%` / `80.0%` | **`5.15%` / `94.8%`** (3.2x lower) |
| **Unseen Real Scan: Aday** (3p, 85 measures) | Spurious `F4` Clefs (RAW) | `15` | `5` | `0` | **`0`** (0 post-proc fixes needed) |
| **Unseen Real Scan: Sarzhaylau** (3p, 85 measures) | Spurious `F4` / `<staves>2` (RAW) | `2` / `3` | `2` / `1` | `2` / `1` | **`0` / `0`** (-100% RAW!) |

### 3. Per-Component Musical Error Breakdown & Per-Page Head-to-Head Analysis

<p align="center">
  <img src="docs/assets/component_error_breakdown.png" alt="Per-Component Musical Accuracy & Qosalqa Full-Score Error Breakdown" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/per_sample_distributions.png" alt="Per-Page Head-to-Head Scatter Plot across 40 Unseen Classical Pages" width="100%" />
</p>

---

## Stage 0: Breaking the Broken-Staff-Line Ceiling (`scan_restorer.py`)

Severely faded archival photocopies (like *Sarzhaylau* and `broken_toner_faded`) erase thin horizontal staff lines across 100–150px gaps, causing SegNet to lose entire systems before the transformer runs. Our adaptive geometric 5-line comb restorer estimates exact staff tilt and 5-line spacing (`d in [6..42]` px) with strict 5-line minimum support, removes isolated photocopy dust specks, and draws crisp 1.5px lines ONLY into vanished white gaps — **zero notehead smearing, zero impact on crisp digital scans**:

<p align="center">
  <img src="docs/assets/scan_restorer_before_after.png" alt="Stage-0 Adaptive 5-Line Comb Scan Restorer Before vs After" width="960" />
</p>

Across all 6 scan degradation profiles (`seed=9999`), **`v4` achieves `2.71%` overall OMR-NED (`97.75%` Exact Note F1, `99.67%` Pitch F1)** and cuts `broken_toner_faded` error **3.1x** compared to `v3` (`15.80% -> 5.15%`):

<p align="center">
  <img src="docs/assets/degradation_profiles_chart.png" alt="Held-Out 30-Stave Stress Test Across 6 Scan Degradation Profiles" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/pdf_twin_degradations.gif" alt="6 Kazakh PDF-Twin Degradation Profiles Animated Showcase" width="920" />
</p>

---

## Stage 4: World-First Kazakh Dombra Bowing (`П` / `V`) Detector (`dombra_bowing.py`)

Standard OMR systems discard dombra strumming symbols (`П` down-stroke / қара қағыс, `V` up-stroke / ілме қағыс) printed above the staff. `omr_pipeline/dombra_bowing.py` isolates the bowing band above each staff (automatically rejecting Cyrillic tempo text), classifies `П` and `V` strokes, and injects standard MusicXML `<notations><technical><down-bow/></technical></notations>` and `<up-bow/>` tags onto aligned note onsets (**25/25 = 100% detected on unseen Aday System 1**):

<p align="center">
  <img src="docs/assets/dombra_bowing_detection.png" alt="Stage-4 Kazakh Dombra П/V Bowing Detection and MusicXML Injection" width="960" />
</p>

---

## Visual Proof: Real Archival Kazakh PDF Scans to Digital MusicXML

<p align="center">
  <img src="docs/assets/real_vs_omr_comparison.png" alt="Real Kazakh Dombra PDF scans vs homr_dombra_v4 digital MusicXML" width="960" />
</p>

---

## Stage 1 & Stage 2: Leak-Free Noisy-Student Self-Training on Free Colab T4

Using our Stage-1 miner (`omr_training/mine_noisy_student.py`) across **45 distinct Kazakh kui books (86 pages)** — strictly excluding `Qosalqa`, `Aday`, and `Sarzhaylau` for zero test leakage — we mined **404 mathematically beat-exact, 1-to-1 aligned, gutter-free real Kazakh staves** (expanding real Kazakh training data **35x**). Combined with 12 human-verified gold staves, 3,000 dynamic PDF-twin staves, 32 authentic Kazakh book paper textures, and 500 leak-free `PRAIG/grandstaff` classical replay staves (**24,192 unique views in 28.0 minutes on Free Tesla T4**, Top-3 Model Soup selected):

<p align="center">
  <img src="docs/assets/noisy_student_funnel_and_evolution.png" alt="Stage-1 Noisy-Student Quality Funnel & 4-Generation Monotonic Error Trajectory" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/training_efficiency.png" alt="Colab Tesla T4 Noisy-Student Scaling & Validation Error Collapse" width="100%" />
</p>

---

## Interactive Human-in-the-Loop OMR Review Workbench

A local browser workbench (`./start_omr_review.sh` -> `http://127.0.0.1:8780/`) lets musicians inspect each system side-by-side against the original scan, audition individual measures with a built-in **Web Audio plucked dombra synthesizer**, mark errors with keyboard shortcuts (`1`/`2`/`3`/`Space`/`<-`/`->`/`Z`), export Markdown reports, and save verified gold staves to `dombra_dataset/` in one click:

<p align="center">
  <img src="docs/assets/review_workbench.png" alt="Interactive OMR Review Workbench UI Screenshot" width="960" />
</p>

---

## Quickstart

### 1. Download `homr_dombra_v4` ONNX FP16 Weights (`v4.0.0`)

```bash
python3 omr_training/download_weights.py
```

### 2. Transcribe Any Sheet Music PDF with Full `v4` Pipeline

Local CPU (`uvx` + `homr[cpu]` — macOS Apple Silicon & Linux):

```bash
python3 omr_pipeline/ingest_kui.py "/path/to/kui.pdf" \
    --custom-weights models/homr_dombra_v4 --v4
```

Google Colab Tesla T4 GPU (automatically terminates GPU session after completion — Zero Idle Burn):

```bash
python3 omr_pipeline/ingest_kui.py "/path/to/kui.pdf" \
    --backend colab --custom-weights models/homr_dombra_v4 --v4
```

Direct `homr` CLI drop-in on PNG pages:

```bash
uvx --python 3.12 --from 'homr[cpu]' python omr_training/run_homr_custom.py \
    --weights-dir models/homr_dombra_v4 --auto-restore --constrained-decoding --dombra-mode \
    page-1.png page-2.png
```

Standalone Stage-0 scan restoration or Stage-4 bowing injection:

```bash
python3 omr_pipeline/scan_restorer.py faded_scan.png healed_scan.png
python3 omr_pipeline/dombra_bowing.py sys_01.png sys_01.musicxml sys_01_bowing.musicxml
```

### 3. Launch the Review Workbench

```bash
./start_omr_review.sh
```

### 4. Reproduce Noisy-Student Mining, Training & Benchmarks

```bash
# Stage 1: Mine leak-free real Kazakh staves on Colab T4
python3 omr_training/mine_noisy_student.py --max-books 45 --max-pages 85

# Stage 2: Train homr_dombra_v4 on Colab T4 (or locally with --local-mps on Apple Silicon)
python3 omr_training/run_finetune_colab.py \
    --version v4 --synthetic 3000 --seed 204 --dynamic \
    --noisy-student-dir omr_training/noisy_student_real --ns-oversample 2 \
    --replay-grandstaff 500 --epochs 6 --batch-size 12 --grad-accum 2 \
    --lr 1.4e-5 --ss-end-prob 0.72

# Unit tests (all 4 suites)
uvx --python 3.12 --with opencv-python-headless --with numpy --with pillow --with music21 \
    python -m unittest omr_pipeline/tests/test_dombra_postprocess.py omr_pipeline/tests/test_v4_modules.py

# Full 5-suite World + Kazakh Benchmark on Colab T4
python3 benchmarks/run_world_benchmark_colab.py \
    --weights-dir models/homr_dombra_v4 --model-key homr_dombra_v4 --skip-stock --v4-inference
```

---

## Repository Layout

```text
.
├── docs/
│   ├── generate_readme_assets.py     # Reproducible v4 chart, proof-card & GIF generator
│   └── assets/                       # Charts, Stage-0/4 proof cards, UI screenshot & GIFs
├── omr_pipeline/                     # Modular Stage-0, Ingestion, Post-Processor & Stage-4
│   ├── scan_restorer.py              # Stage 0: Adaptive 5-line comb broken-staff restorer
│   ├── dombra_bowing.py              # Stage 4: Kazakh dombra П/V bowing detector & injector
│   ├── dombra_postprocess.py         # Deterministic Kazakh dombra MusicXML post-processor
│   ├── ingest_kui.py                 # End-to-end PDF -> MusicXML/MIDI/SVG/Workbench CLI
│   ├── fetch_from_repo.py            # Multi-book Kazakh kui catalog fetcher
│   └── tests/                        # Unit tests (post-processor, restorer, grammar, bowing)
├── omr_training/                     # Stage-1 Miner, Stage-2 Trainer & Stage-3 Inference
│   ├── mine_noisy_student.py         # Stage 1: Leak-free multi-book Noisy-Student orchestrator
│   ├── colab_mine_worker.py          # Stage 1: Colab T4 beat-exact stave mining worker
│   ├── generate_synthetic_dombra.py  # Dynamic PDF-twin generator (4 fonts, 6 profiles)
│   ├── extract_book_textures.py      # Blank paper/scanner texture extractor
│   ├── real_book_textures/           # 32 blank Kazakh book paper/scanner textures (188 KB)
│   ├── colab_finetune_worker.py      # Stage 2: T4/MPS trainer + GrandStaff replay + Model Soup
│   ├── run_finetune_colab.py         # Stage 2: Colab T4 / Apple MPS training orchestrator
│   ├── run_homr_custom.py            # Stage 3: Custom ONNX + Grammar Decoding + Best-of-2 TTA
│   ├── download_weights.py           # 1-command GitHub Release weights downloader
│   └── tests/
├── omr_review_app/                   # Side-by-side review workbench + Web Audio dombra synth
├── benchmarks/                       # ISMIR OMR-NED / SER / Note F1 suite & full report
│   ├── BENCHMARK_REPORT.md
│   ├── metrics.py
│   ├── colab_world_benchmark.py
│   ├── run_world_benchmark_colab.py
│   ├── pdf_twin_stress_30/
│   └── results/world_benchmark_results.json
├── dombra_dataset/                   # Human-verified gold Kazakh dombra staves
├── models/homr_dombra_v{2,3,4}/      # Training metrics (ONNX weights hosted in Releases)
├── omr_output/qosalqa_homr/          # Reference Qosalqa Gold MusicXML, raw output, and MIDI
├── start_omr_review.sh
└── LICENSE_WEIGHTS.md
```

---

## Attribution & License

- Pretrained weights and base architecture derive from [`liebharc/homr`](https://github.com/liebharc/homr):
  > homr model weights by the homr contributors, https://github.com/liebharc/homr, licensed under CC BY-SA 4.0
- The fine-tuned `homr_dombra_v2`, `homr_dombra_v3`, and `homr_dombra_v4` ONNX weights distributed via GitHub Releases are licensed under **CC BY-SA 4.0** (see [`LICENSE_WEIGHTS.md`](LICENSE_WEIGHTS.md)).
