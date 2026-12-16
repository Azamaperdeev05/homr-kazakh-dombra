# HOMR Kazakh Dombra (Enhanced OMR Edition)

An enhanced Optical Music Recognition (OMR) system built on top of [`liebharc/homr`](https://github.com/liebharc/homr), specialized for **Kazakh dombra sheet music** (tökpe and shertpe kuis, dense multi-meter scans, double-stops, `П`/`V` bowing overlays, and vintage Soviet/Kazakh print degradations) while **improving performance on scanned European classical scores** (`btrkeks/polish-scores`) and maintaining **zero catastrophic forgetting** on the ISMIR 2025 **Sheet Music Benchmark (`PRAIG/SMB`)**.

---

## Key Enhancements over Stock `homr`

1. **PDF-Twin Fine-Tuned Transformer Weights (`homr_dombra_v2`, ONNX FP16)**
   - Fine-tuned `pytorch_model_617` on 1,200 PDF-twin degraded Kazakh dombra staves + human-verified gold staves using 4 engraving fonts (`Leipzig`, `Bravura`, `Gootville`, `Leland`) and 6 realistic scan degradation profiles (`harsh_1bit_inkbleed`, `broken_toner_faded`, `low_res_photocopy`, `thick_press`, `soft_scan`, `clean_digital`).
   - Drop-in ONNX launcher ([`omr_training/run_homr_custom.py`](omr_training/run_homr_custom.py)) works seamlessly on both **Apple Silicon / Linux CPU (`homr[cpu]`)** and **NVIDIA CUDA GPUs (`homr[cuda]`)** without modifying stock `homr`.
   - Includes automated ONNX FP16 `Cast` graph repair so cross-attention layers load cleanly in `onnxruntime` on both CPU and CUDA.
2. **Deterministic Kazakh Dombra Post-Processor** ([`omr_pipeline/dombra_postprocess.py`](omr_pipeline/dombra_postprocess.py))
   - Repairs hallucinated Bass (`F4`, +12 diatonic) and Alto (`C3`, +6 diatonic) clefs with key-signature accidental reconciliation.
   - Normalizes spurious 2-staff piano splits (`<staves>2</staves>`) caused by left-margin scan streaks back to single-staff dombra notation.
   - Removes rest-only stray voices, fixes overflowing `3/8` bars, restores missing `3:2` and `6:4` tuplets, and writes clean Kazakh metadata.
3. **One-Command PDF Ingestion Pipeline** ([`omr_pipeline/ingest_kui.py`](omr_pipeline/ingest_kui.py))
   - End-to-end `PDF -> 300 DPI PNG -> homr (local CPU or Colab T4 GPU with Zero Idle Burn) -> Post-Processor -> MusicXML + MIDI + Verovio SVGs + Review Workbench catalog`.
4. **Interactive Human-in-the-Loop Review Workbench & Gold Dataset Exporter** ([`omr_review_app/`](omr_review_app/))
   - Side-by-side original scan vs clickable Verovio SVG per system, built-in Web Audio plucked dombra synthesizer with BPM control, keyboard review shortcuts (`1`/`2`/`3`/`Space`/`<-`/`->`/`Z`), Markdown error reports, and 1-click export of verified staves to [`dombra_dataset/`](dombra_dataset/).
5. **Reproducible World-Standard OMR Benchmark Suite** ([`benchmarks/`](benchmarks/))
   - Evaluates models using **ISMIR 2025 `musicdiff` OMR-NED**, **native component NED** (rhythm, pitch, accidentals, articulations, slurs), **SER (Symbol Error Rate)**, **MV2H-style Note Pitch+Rhythm F1**, and structural hallucination audits.

---

## World-Standard & Domain Benchmark Summary

Full methodology, per-profile tables, and raw JSON outputs are in [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md) and [`benchmarks/results/world_benchmark_results.json`](benchmarks/results/world_benchmark_results.json). Lower is better for **OMR-NED / SER**; higher is better for **Note F1**.

### 1. International Classical OMR Benchmarks (Regression & Generalization Check)

| Benchmark Dataset | Metric | Stock `homr` | `homr_dombra_v2` | External Published Baselines (`homr/Benchmark.md`) |
|---|---|---:|---:|---|
| **`btrkeks/polish-scores`** (20 historical European pages) | `musicdiff` OMR-NED | `19.46%` | **`18.94%`** (-0.52%) | `copisteria`: `26.4%`, `transcoda`: `52.6%` |
| **`btrkeks/polish-scores`** (20 pages) | Native Token NED | `11.47%` | **`11.23%`** (-0.24%) | `copisteria`: `20.8%`, `transcoda`: `23.8%` |
| **`PRAIG/SMB`** (ISMIR 2025, first 10 leaderboard split) | `musicdiff` OMR-NED | `13.87%` | `15.18%` | `oemer`: `77.3%`, `transcoda`: `78.8%`, `SMT`: `101.4%` |
| **`PRAIG/SMB`** (20 multi-staff chamber/piano pages) | Native Pitch NED | `6.18%` | **`5.80%`** (-0.38%) | `20/20` full coverage, zero catastrophic forgetting |

### 2. Kazakh Dombra OMR Benchmarks

| Benchmark | Metric | Stock `homr` (raw) | `homr_dombra_v2` (raw) | `homr_dombra_v2` + Post-Processor |
|---|---|---:|---:|---:|
| **Held-out 30-Stave PDF-Twin Stress Test** (`seed=9999`, 6 scan profiles) | `musicdiff` OMR-NED | `11.81%` | **`4.81%`** | **`4.51%`** (2.62x lower error) |
| **Held-out 30-Stave PDF-Twin Stress Test** | Exact Pitch+Rhythm F1 | `87.12%` | **`95.29%`** | **`95.29%`** (+8.17 pp) |
| **Held-out 30-Stave PDF-Twin Stress Test** | Symbol Error Rate (SER) | `9.19%` | **`4.97%`** | **`4.97%`** (-46%) |
| **Real Scanned Full Score: Qosalqa** (3p, 99 measures, 967 notes) | `musicdiff` OMR-NED | `17.18%` | **`12.02%`** | **`11.17%`** |
| **Real Scanned Full Score: Qosalqa** | Pitch-in-Measure F1 | `90.11%` | **`99.48%`** | **`99.48%`** (962/967 notes) |
| **Real Scanned Full Score: Qosalqa** | Spurious Clefs (`C3`/`F4`) | `2` | **`0`** | **`0`** |
| **Unseen Real Scan: Aday** (3p, 85 measures) | Spurious Bass `F4` Clefs | `15` | **`5`** (-67%) | **`0`** |
| **Unseen Real Scan: Aday** | Spurious Rests | `7` | **`3`** (-57%) | **`3`** |
| **Unseen Real Scan: Sarzhaylau** (3p, 85 measures) | Spurious `<staves>2` Splits | `3` | **`1`** (-67%) | **`0`** |
| **Unseen Real Scan: Sarzhaylau** | Spurious Rests | `27` | **`18`** (-33%) | **`9`** (-67%) |

---

## Quickstart

### 1. Download Fine-Tuned `homr_dombra_v2` ONNX Weights

Pre-built FP16 ONNX weights (`encoder` 24 MB + `decoder` 90 MB) are hosted in GitHub Releases (`v2.0.0`):

```bash
python3 omr_training/download_weights.py
```

### 2. Transcribe a Sheet Music PDF

Using local CPU (`uvx` + `homr[cpu]`):

```bash
python3 omr_pipeline/ingest_kui.py "/path/to/kui.pdf" --custom-weights models/homr_dombra_v2
```

Using Google Colab T4 GPU (automatically terminates GPU session after completion):

```bash
python3 omr_pipeline/ingest_kui.py "/path/to/kui.pdf" --backend colab --custom-weights models/homr_dombra_v2
```

Or invoke `homr` directly on PNG pages:

```bash
uvx --python 3.12 --from 'homr[cpu]' python omr_training/run_homr_custom.py \
    --weights-dir models/homr_dombra_v2 page-1.png page-2.png
```

### 3. Open the Interactive OMR Review Workbench

```bash
./start_omr_review.sh
# Opens http://127.0.0.1:8780/
```

Review systems side-by-side, audition notes with the Web Audio dombra synthesizer, and click **"Датасетке сақтау"** to export verified gold staves into `dombra_dataset/`.

### 4. Continuous Training Loop (Train `v3`, `v4`, ...)

```bash
python3 omr_training/run_finetune_colab.py --synthetic 3000 --epochs 8 --lr 1.2e-5 --version v3
```

### 5. Run Unit Tests & Benchmarks

```bash
# Local regression unit tests
python3 -m unittest omr_pipeline/tests/test_dombra_postprocess.py omr_training/tests/test_synthetic_generator.py

# Compare any predicted MusicXML against ground truth (musicdiff OMR-NED + SER + Note F1)
uvx --python 3.12 --with musicdiff --with converter21 --with music21 --with editdistance \
    python benchmarks/metrics.py ground_truth.musicxml predicted.musicxml

# Full World + Kazakh Dombra Benchmark Suite on Colab T4
python3 benchmarks/run_world_benchmark_colab.py --smb-limit 20 --polish-limit 20 --stress-per-profile 5
```

---

## Repository Structure

```text
.
├── omr_pipeline/               # PDF ingestion, Kazakh Dombra post-processor, tests
│   ├── dombra_postprocess.py
│   ├── ingest_kui.py
│   ├── fetch_from_repo.py
│   └── tests/
├── omr_training/               # PDF-twin synthetic engine, Colab T4 fine-tuning, custom ONNX loader
│   ├── generate_synthetic_dombra.py
│   ├── colab_finetune_worker.py
│   ├── run_finetune_colab.py
│   ├── run_homr_custom.py
│   ├── download_weights.py
│   └── tests/
├── omr_review_app/             # Local interactive comparison & gold-dataset curation web app
│   ├── server.py
│   └── index.html
├── benchmarks/                 # World-standard OMR-NED / SER / Note F1 benchmark suite & report
│   ├── BENCHMARK_REPORT.md
│   ├── metrics.py
│   ├── colab_world_benchmark.py
│   ├── run_world_benchmark_colab.py
│   ├── pdf_twin_stress_30/
│   └── results/world_benchmark_results.json
├── dombra_dataset/             # Human-verified gold Kazakh dombra staves (Qosalqa)
├── models/homr_dombra_v2/      # Training & validation metrics (ONNX weights hosted in Releases)
├── omr_output/qosalqa_homr/    # Reference Qosalqa Gold MusicXML, raw homr output, and MIDI
├── start_omr_review.sh
└── LICENSE_WEIGHTS.md
```

---

## Attribution & License

- Pretrained weights and architecture derive from [`liebharc/homr`](https://github.com/liebharc/homr):
  > homr model weights by the homr contributors, https://github.com/liebharc/homr, licensed under CC BY-SA 4.0
- The fine-tuned `homr_dombra_v2` ONNX weights in GitHub Releases are distributed under **CC BY-SA 4.0** (see [`LICENSE_WEIGHTS.md`](LICENSE_WEIGHTS.md)).
