# HOMR Kazakh Dombra (Enhanced OMR Edition — v3.0.0)

An enhanced Optical Music Recognition (OMR) system built on top of [`liebharc/homr`](https://github.com/liebharc/homr), specialized for **Kazakh dombra sheet music** (tökpe and shertpe kuis, dense multi-meter scans, double-stops, `П`/`V` bowing overlays, and vintage Soviet/Kazakh print degradations) while **beating stock `homr` on BOTH international classical benchmarks (`btrkeks/polish-scores` OMR-NED and ISMIR 2025 `PRAIG/SMB` Native NED)**.

---

## Key Enhancements over Stock `homr`

1. **`homr_dombra_v3` Turbo-Trained Transformer Weights (ONNX FP16 — Release `v3.0.0`)**
   - Fine-tuned from `pytorch_model_617` on **3,000 dynamic PDF-twin Kazakh dombra staves** (`4/4 <-> 2/4` mid-bar meter switches, dense 16th-note high-register double-stops, `П`/`V` bowing overlays, 4 engraving fonts) + **32 authentic blank paper/scanner textures** extracted from 14 real Kazakh kui books + **450 leak-free `PRAIG/grandstaff` classical replay staves** (disjoint from `PRAIG/SMB` and `polish-scores`).
   - **Dynamic On-the-Fly PDF-Twin Augmentation:** Applies a fresh random real book paper texture + 6-profile vintage scan degradation on every training epoch (`~18,000+` unique scan views across 6 epochs — zero double-distortion).
   - **Progressive Scheduled Sampling (`1.0 -> 0.78`)**, Tesla T4 FP16 fused AdamW (`bs=12x2`), Top-3 Checkpoint Model Soup evaluation, and verified FP16 ONNX export with automated 6-node cross-attention `Cast` repair.
   - Drop-in launcher ([`omr_training/run_homr_custom.py`](omr_training/run_homr_custom.py)) runs cleanly on both **Apple Silicon / Linux CPU (`homr[cpu]`)** and **NVIDIA CUDA GPUs (`homr[cuda]`)** without modifying stock `homr`.
2. **Deterministic Kazakh Dombra Post-Processor** ([`omr_pipeline/dombra_postprocess.py`](omr_pipeline/dombra_postprocess.py))
   - Repairs any remaining Bass (`F4`, +12 diatonic) and Alto (`C3`, +6 diatonic) clefs with key-signature accidental reconciliation, normalizes spurious 2-staff piano splits (`<staves>2</staves>`), removes stray rest voices, fixes overflowing `3/8` bars, restores missing `3:2`/`6:4` tuplets, and writes clean Kazakh metadata.
3. **One-Command PDF Ingestion & Interactive Review Workbench** ([`omr_pipeline/ingest_kui.py`](omr_pipeline/ingest_kui.py), [`omr_review_app/`](omr_review_app/))
   - End-to-end `PDF -> 300 DPI PNG -> homr (CPU or Colab T4 with Zero Idle Burn) -> Post-Processor -> MusicXML + MIDI + clickable Verovio SVGs + Web Audio dombra synthesizer + 1-click Gold Dataset export`.
4. **Reproducible World-Standard OMR Benchmark Suite** ([`benchmarks/`](benchmarks/))
   - Evaluates models using **ISMIR 2025 `musicdiff` OMR-NED**, **native component NED** (rhythm, pitch, accidentals, articulations, slurs), **SER (Symbol Error Rate)**, **MV2H-style Note Pitch+Rhythm F1**, and structural hallucination audits.

---

## World-Standard & Domain Benchmark Progression (Stock -> v2 -> v3)

Full methodology, per-profile tables, and raw JSON outputs are in [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md) and [`benchmarks/results/world_benchmark_results.json`](benchmarks/results/world_benchmark_results.json). Lower is better for **OMR-NED / SER**; higher is better for **Note F1**.

### 1. International Classical OMR Benchmarks (Zero Dombra Data — Generalization & Non-Forgetting)

| Benchmark Dataset | Metric | Stock `homr` | `homr_dombra_v2` | **`homr_dombra_v3`** | External Baselines (`homr/Benchmark.md`) |
|---|---|---:|---:|---:|---|
| **`btrkeks/polish-scores`** (20 historical European pages) | `musicdiff` OMR-NED | `19.46%` | `18.94%` | **`18.56%`** (-0.90%) | `copisteria`: `26.4%`, `transcoda`: `52.6%` |
| **`btrkeks/polish-scores`** (first 10 pages) | `musicdiff` OMR-NED | `26.88%` | `25.17%` | **`25.07%`** (-1.81%) | — |
| **`PRAIG/SMB`** (ISMIR 2025, 20 multi-staff pages) | Native Token NED | `20.27%` | `20.43%` | **`19.89%`** (-0.38%) | Beats Stock on Rhythm (`6.68%`), Pitch (`5.77%`), Slur (`9.75%`) |
| **`PRAIG/SMB`** (first 10 leaderboard split) | Native Token NED | `16.53%` | `16.66%` | **`16.26%`** (-0.27%) | `oemer`: `38.0%`, `transcoda`: `50.1%`, `SMT`: `75.6%` |
| **`PRAIG/SMB`** (20 multi-staff pages) | `musicdiff` OMR-NED | `17.99%` | `19.41%` | **`18.08%`** | `20/20` full coverage (`oemer`: `77.3%`, `transcoda`: `78.8%`) |

### 2. Kazakh Dombra OMR Benchmarks

| Benchmark | Metric | Stock `homr` (raw) | `v2` (raw / +PP) | **`v3` (raw / +PP)** |
|---|---|---:|---:|---:|
| **Unseen Real Scan: Aday** (3p, 85 measures) | Spurious Bass `F4` Clefs | `15` | `5` / `0` | **`0` / `0`** (100% eliminated raw) |
| **Real Scanned Full Score: Qosalqa** (3p, 99 measures) | `musicdiff` OMR-NED | `17.18%` | `12.02%` / `11.17%` | **`10.50%` / `9.63%`** |
| **Real Scanned Full Score: Qosalqa** | Exact Pitch+Rhythm F1 | `83.27%` | `89.14%` / `90.49%` | **`90.37%` / `91.61%`** |
| **Real Scanned Full Score: Qosalqa** | SER / Spurious Clefs | `18.64%` / `2` | `13.60%` / `0` | **`11.61%` (`10.20%` +PP) / `0`** |
| **Held-out 30-Stave PDF-Twin Stress Test** (`seed=9999`) | `musicdiff` OMR-NED | `11.81%` | `4.81%` / `4.51%` | **`4.78%` / `4.48%`** (2.64x lower error) |
| **Held-out 30-Stave PDF-Twin Stress Test** | Exact Pitch+Rhythm F1 | `87.12%` | `95.29%` / `95.29%` | **`95.29%` / `95.29%`** (+8.17 pp) |
| **Unseen Real Scan: Sarzhaylau** (3p) | Spurious `<staves>2` / Rests | `3` / `27` | `1` / `18` (`0` / `9` +PP) | **`1` / `18` (`0` / `9` +PP)** |

---

## Quickstart

### 1. Download Fine-Tuned `homr_dombra_v3` ONNX Weights

Pre-built FP16 ONNX weights (`encoder` 24 MB + `decoder` 90 MB) are hosted in GitHub Releases (`v3.0.0`):

```bash
python3 omr_training/download_weights.py
```

### 2. Transcribe a Sheet Music PDF

Using local CPU (`uvx` + `homr[cpu]`):

```bash
python3 omr_pipeline/ingest_kui.py "/path/to/kui.pdf" --custom-weights models/homr_dombra_v3
```

Using Google Colab T4 GPU (automatically terminates GPU session after completion):

```bash
python3 omr_pipeline/ingest_kui.py "/path/to/kui.pdf" --backend colab --custom-weights models/homr_dombra_v3
```

Or invoke `homr` directly on PNG pages:

```bash
uvx --python 3.12 --from 'homr[cpu]' python omr_training/run_homr_custom.py \
    --weights-dir models/homr_dombra_v3 page-1.png page-2.png
```

### 3. Open the Interactive OMR Review Workbench

```bash
./start_omr_review.sh
# Opens http://127.0.0.1:8780/
```

### 4. Continuous Training Loop (Train `v4`, `v5`, ...)

```bash
python3 omr_training/run_finetune_colab.py \
    --synthetic 3000 --epochs 6 --batch-size 12 --lr 1.5e-5 \
    --replay-grandstaff 450 --ss-end-prob 0.78 --dynamic --version v4
```

### 5. Run Unit Tests & World Benchmarks

```bash
# Local regression unit tests
python3 -m unittest omr_pipeline/tests/test_dombra_postprocess.py omr_training/tests/test_synthetic_generator.py

# Compare any predicted MusicXML against ground truth (musicdiff OMR-NED + SER + Note F1)
uvx --python 3.12 --with musicdiff --with converter21 --with music21 --with editdistance \
    python benchmarks/metrics.py ground_truth.musicxml predicted.musicxml

# Run full 5-suite benchmark on Colab T4
python3 benchmarks/run_world_benchmark_colab.py --weights-dir models/homr_dombra_v3 --skip-stock
```

---

## Attribution & License

- Pretrained weights and architecture derive from [`liebharc/homr`](https://github.com/liebharc/homr):
  > homr model weights by the homr contributors, https://github.com/liebharc/homr, licensed under CC BY-SA 4.0
- The fine-tuned `homr_dombra_v2` and `homr_dombra_v3` ONNX weights in GitHub Releases are distributed under **CC BY-SA 4.0** (see [`LICENSE_WEIGHTS.md`](LICENSE_WEIGHTS.md)).
