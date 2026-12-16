<div align="center">

# HOMR Kazakh Dombra (Enhanced OMR Edition)

**PDF-Twin Fine-Tuned Optical Music Recognition (`v3.0.0`) for Kazakh Dombra & Archival Sheet Music**

[![Release](https://img.shields.io/badge/Release-v3.0.0-0F766E?style=flat-square)](https://github.com/Azamaperdeev05/homr-kazakh-dombra/releases/tag/v3.0.0)
[![Weights License](https://img.shields.io/badge/Weights-CC%20BY--SA%204.0-3B82F6?style=flat-square)](LICENSE_WEIGHTS.md)
[![Polish-Scores OMR-NED](https://img.shields.io/badge/Polish--Scores%20OMR--NED-18.56%25%20(beats%20stock)-0F766E?style=flat-square)](benchmarks/BENCHMARK_REPORT.md)
[![PRAIG/SMB Native NED](https://img.shields.io/badge/ISMIR%202025%20SMB--20-19.89%25%20(beats%20stock)-0F766E?style=flat-square)](benchmarks/BENCHMARK_REPORT.md)
[![PDF-Twin Stress OMR-NED](https://img.shields.io/badge/Kazakh%20Stress%20OMR--NED-4.48%25%20(2.64x%20lower%20error)-0F766E?style=flat-square)](benchmarks/BENCHMARK_REPORT.md)
[![Unseen Aday Clefs](https://img.shields.io/badge/Unseen%20Aday%20Spurious%20Clefs-15%20%E2%86%92%200%20RAW-0F766E?style=flat-square)](benchmarks/BENCHMARK_REPORT.md)

<br/>

<img src="docs/assets/hero_pipeline_demo.gif" alt="HOMR Kazakh Dombra v3 — Archival PDF Scan to Clean Digital MusicXML Demo" width="960" />

<br/>

*Built on [`liebharc/homr`](https://github.com/liebharc/homr) — specialized for Kazakh dombra sheet music (tökpe & shertpe kuis, rapid multi-meter switches, dense double-stops, `П`/`V` bowing overlays, and vintage Soviet/Kazakh print scans) while **outperforming stock `homr` on BOTH international classical OMR benchmarks (`btrkeks/polish-scores` and ISMIR 2025 `PRAIG/SMB`)**.*

</div>

---

## Visual Proof: Real Archival Kazakh PDF Scans to Digital MusicXML

Direct 300 DPI archival Kazakh sheet-music scans placed above the Verovio-engraved **`homr_dombra_v3`** MusicXML output — including completely unseen **Aday** (Kurmangazy), where `v3` eliminated all **15/15 hallucinated Bass (`F4`) clefs** with zero post-processing needed:

<p align="center">
  <img src="docs/assets/real_vs_omr_comparison.png" alt="Real Kazakh Dombra PDF scans vs homr_dombra_v3 digital MusicXML" width="960" />
</p>

---

## World-Standard & Domain Benchmark Results

Every model (**Stock `homr`**, **`homr_dombra_v2`**, and **`homr_dombra_v3`**) was evaluated end-to-end on the exact same 5 international and Kazakh test suites using **ISMIR 2025 `musicdiff` OMR-NED**, **Native Token NED**, **Symbol Error Rate (SER)**, **MV2H-style Note Pitch+Rhythm F1**, and **Structural Hallucination Audits**. Full per-sample JSON and analysis are in [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md).

<p align="center">
  <img src="docs/assets/benchmark_progression.png" alt="HOMR Kazakh Dombra Stock vs v2 vs v3 Benchmark Progression" width="100%" />
</p>

### 1. International Classical OMR Benchmarks (Zero Dombra Data — Generalization Proof)

| Benchmark Dataset | Metric | Stock `homr` | `homr_dombra_v2` | **`homr_dombra_v3`** | External Baselines (`homr/Benchmark.md`) |
|---|---|---:|---:|---:|---|
| **`btrkeks/polish-scores`** (20 historical European pages) | `musicdiff` OMR-NED | `19.46%` | `18.94%` | **`18.56%`** (-0.90%) | `copisteria`: `26.4%`, `transcoda`: `52.6%` |
| **`btrkeks/polish-scores`** (first 10 pages) | `musicdiff` OMR-NED | `26.88%` | `25.17%` | **`25.07%`** (-1.81%) | — |
| **`PRAIG/SMB`** (ISMIR 2025, 20 multi-staff pages) | Native Token NED | `20.27%` | `20.43%` | **`19.89%`** (-0.38%) | Beats Stock on Rhythm (`6.68%`), Pitch (`5.77%`), Slur (`9.75%`) |
| **`PRAIG/SMB`** (first 10 leaderboard split) | Native Token NED | `16.53%` | `16.66%` | **`16.26%`** (-0.27%) | `oemer`: `38.0%`, `transcoda`: `50.1%`, `SMT`: `75.6%` |
| **`PRAIG/SMB`** (20 multi-staff pages) | `musicdiff` OMR-NED | `17.99%` | `19.41%` | **`18.08%`** | `20/20` coverage (`oemer`: `77.3%`, `transcoda`: `78.8%`) |

### 2. Kazakh Dombra OMR Benchmarks

| Benchmark | Metric | Stock `homr` (raw) | `v2` (raw / +PP) | **`v3` (raw / +PP)** |
|---|---|---:|---:|---:|
| **Unseen Real Scan: Aday** (3p, 85 measures) | Spurious Bass `F4` Clefs | `15` | `5` / `0` | **`0` / `0`** (-100% raw) |
| **Real Full-Score Gold: Qosalqa** (3p, 99 bars) | `musicdiff` OMR-NED | `17.18%` | `12.02%` / `11.17%` | **`10.50%` / `9.63%`** |
| **Real Full-Score Gold: Qosalqa** (967 notes) | Exact Pitch+Rhythm F1 | `83.27%` | `89.14%` / `90.49%` | **`90.37%` / `91.61%`** |
| **Held-Out 30-Stave PDF-Twin Stress Test** (`seed=9999`) | `musicdiff` OMR-NED | `11.81%` | `4.81%` / `4.51%` | **`4.78%` / `4.48%`** (2.64x lower error) |
| **Held-Out 30-Stave PDF-Twin Stress Test** | Exact Pitch+Rhythm F1 | `87.12%` | `95.29%` | **`95.29%`** (+8.17 pp) |
| **Unseen Real Scan: Sarzhaylau** (3p) | Spurious `<staves>2` / Rests | `3` / `27` | `1` / `18` (`0` / `9` +PP) | **`1` / `18` (`0` / `9` +PP)** |

---

## Dynamic PDF-Twin Degradation Engine (6 Real Scan Profiles)

Instead of training on clean born-digital sheet music, `v3` renders 3,000 Kazakh dombra staves across 4 engraving fonts (`Leipzig`, `Bravura`, `Gootville`, `Leland`) with authentic `П`/`V` bowing strokes and fingerings, then **dynamically composites 32 real Kazakh book paper/scanner textures and applies 6 realistic vintage PDF degradations on-the-fly every epoch** (`~18,000+` unique scan views):

<p align="center">
  <img src="docs/assets/pdf_twin_degradations.gif" alt="6 Kazakh PDF-Twin Degradation Profiles Animated Showcase" width="920" />
</p>

Across a completely unseen 30-stave held-out stress test (`seed=9999`), **`homr_dombra_v3` improved 6 out of 6 scan profiles**, hitting **100.0% Exact Pitch+Rhythm Note F1** on `low_res_photocopy`, `clean_digital`, and `harsh_1bit_inkbleed` and cutting dense Soviet `thick_press` OMR-NED by **3.1x** (`23.49% -> 7.51%`):

<p align="center">
  <img src="docs/assets/degradation_profiles_chart.png" alt="Held-Out 30-Stave Stress Test Across 6 Scan Degradation Profiles" width="100%" />
</p>

---

## System Architecture & Continuous Improvement Loop

```mermaid
flowchart LR
    A["Archival Kazakh PDF\n(300 DPI PNG)"] --> B["homr SegNet +\nStaff Detection"]
    B --> C["homr_dombra_v3\nONNX FP16 Transformer\n(CPU or CUDA)"]
    C --> D["Dombra Post-Processor\n(Clef, 2-Staff, Tuplet, 3/8)"]
    D --> E["MusicXML + MIDI +\nVerovio SVGs"]
    E --> F["Interactive Review Workbench\n(Side-by-Side + Web Audio)"]
    F -->|"1-Click Export Verified Gold"| G["dombra_dataset/\n+ 32 Book Textures\n+ 3,000 Dynamic Synth"]
    H["450 Leak-Free\nPRAIG/grandstaff Replay"] --> I["Colab Tesla T4 Turbo\n(FP16, bs=12x2, SS, Model Soup)"]
    G --> I
    I -->|"Verified ONNX FP16 Release"| C
```

---

## Tesla T4 Training Efficiency (`v2` vs `v3 Turbo`)

By moving PDF-twin degradation into fast on-the-fly OpenCV DataLoader workers, increasing FP16 batch size (`bs=12x2`), enabling `adamw_torch_fused`, calibrating progressive **Scheduled Sampling (`1.0 -> 0.78`)**, and mixing a **450-sample leak-free `PRAIG/grandstaff` classical replay buffer**, `v3` trained on **3.1x more data in LESS total time** on the exact same Free Colab Tesla T4 (`20.4 min` vs `24.6 min`, **3.7x higher throughput**):

<p align="center">
  <img src="docs/assets/training_efficiency.png" alt="Tesla T4 GPU Optimization & Validation Error Collapse" width="100%" />
</p>

---

## Interactive Human-in-the-Loop OMR Review Workbench

A local browser workbench (`./start_omr_review.sh` -> `http://127.0.0.1:8780/`) lets musicians inspect each system side-by-side against the original scan, audition individual measures with a built-in **Web Audio plucked dombra synthesizer**, mark errors with keyboard shortcuts (`1`/`2`/`3`/`Space`/`<-`/`->`/`Z`), export Markdown reports, and save verified gold staves to `dombra_dataset/` in one click:

<p align="center">
  <img src="docs/assets/review_workbench.png" alt="Interactive OMR Review Workbench UI Screenshot" width="960" />
</p>

---

## Quickstart

### 1. Download `homr_dombra_v3` ONNX FP16 Weights (`v3.0.0`)

```bash
python3 omr_training/download_weights.py
```

### 2. Transcribe Any Sheet Music PDF

Local CPU (`uvx` + `homr[cpu]` — works on macOS Apple Silicon & Linux):

```bash
python3 omr_pipeline/ingest_kui.py "/path/to/kui.pdf" --custom-weights models/homr_dombra_v3
```

Google Colab Tesla T4 GPU (automatically terminates GPU session after completion — Zero Idle Burn):

```bash
python3 omr_pipeline/ingest_kui.py "/path/to/kui.pdf" --backend colab --custom-weights models/homr_dombra_v3
```

Direct `homr` CLI drop-in on PNG pages:

```bash
uvx --python 3.12 --from 'homr[cpu]' python omr_training/run_homr_custom.py \
    --weights-dir models/homr_dombra_v3 page-1.png page-2.png
```

### 3. Launch the Review Workbench

```bash
./start_omr_review.sh
```

### 4. Train Your Own Next Iteration (`v4`, `v5`, ...) on Free Colab T4

```bash
python3 omr_training/run_finetune_colab.py \
    --synthetic 3000 --epochs 6 --batch-size 12 --lr 1.5e-5 \
    --replay-grandstaff 450 --ss-end-prob 0.78 --dynamic --version v4
```

### 5. Reproduce Unit Tests & World Benchmarks

```bash
# Local regression unit tests
python3 -m unittest omr_pipeline/tests/test_dombra_postprocess.py omr_training/tests/test_synthetic_generator.py

# Compute musicdiff OMR-NED + SER + Note F1 on any (ground_truth, predicted) MusicXML pair
uvx --python 3.12 --with musicdiff --with converter21 --with music21 --with editdistance \
    python benchmarks/metrics.py ground_truth.musicxml predicted.musicxml

# Run all 5 world & Kazakh benchmarks on Colab T4
python3 benchmarks/run_world_benchmark_colab.py --weights-dir models/homr_dombra_v3 --skip-stock
```

---

## Repository Layout

```text
.
├── docs/
│   ├── generate_readme_assets.py     # Reproducible chart, comparison & GIF generator
│   └── assets/                       # Charts, comparison cards, UI screenshot & animated GIFs
├── omr_pipeline/                     # PDF ingestion, deterministic Dombra post-processor, tests
│   ├── dombra_postprocess.py
│   ├── ingest_kui.py
│   ├── fetch_from_repo.py
│   └── tests/
├── omr_training/                     # Dynamic PDF-twin engine, book texture extractor, T4 trainer
│   ├── generate_synthetic_dombra.py
│   ├── extract_book_textures.py
│   ├── real_book_textures/           # 32 blank Kazakh book paper/scanner textures (188 KB)
│   ├── colab_finetune_worker.py
│   ├── run_finetune_colab.py
│   ├── run_homr_custom.py
│   ├── download_weights.py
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
├── models/homr_dombra_v{2,3}/        # Training metrics (ONNX weights hosted in Releases)
├── omr_output/qosalqa_homr/          # Reference Qosalqa Gold MusicXML, raw output, and MIDI
├── start_omr_review.sh
└── LICENSE_WEIGHTS.md
```

---

## Attribution & License

- Pretrained weights and base architecture derive from [`liebharc/homr`](https://github.com/liebharc/homr):
  > homr model weights by the homr contributors, https://github.com/liebharc/homr, licensed under CC BY-SA 4.0
- The fine-tuned `homr_dombra_v2` and `homr_dombra_v3` ONNX weights distributed via GitHub Releases are licensed under **CC BY-SA 4.0** (see [`LICENSE_WEIGHTS.md`](LICENSE_WEIGHTS.md)).
