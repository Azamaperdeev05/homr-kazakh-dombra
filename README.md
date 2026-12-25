<div align="center">

# mula

### Sheet music reader for the Kazakh dombra

**Turns scans, phone photos, and handwritten sheets of Kazakh dombra kuis into MusicXML and MIDI.**

**[See and hear it on the website](https://azamaperdeev05.github.io/mula/)** (in Kazakh)

![Version: v0.3.0](https://img.shields.io/badge/version-v0.3.0-191919?style=flat-square)
![16 unseen books: 91.3% valid-meter bars](https://img.shields.io/badge/16%20unseen%20books-91.3%25%20valid%20bars-257de0?style=flat-square)
![Locked real books Pitch F1: 99.0%](https://img.shields.io/badge/real%20books%20pitch%20F1-99.0%25-257de0?style=flat-square)
![24-style median error: 3.45%](https://img.shields.io/badge/24--style%20median%20error-3.45%25-257de0?style=flat-square)
![Bowing alignment F1: 100.0%](https://img.shields.io/badge/bowing%20alignment%20F1-100.0%25-257de0?style=flat-square)
[![Weights v0.3.0](https://img.shields.io/badge/weights-download%20v0.3.0-15803d?style=flat-square)](../../releases/tag/v0.3.0)
[![Weights: CC BY-SA 4.0](https://img.shields.io/badge/weights-CC%20BY--SA%204.0-666666?style=flat-square)](LICENSE_WEIGHTS.md)

<img src="docs/assets/mula_demo.gif" alt="Three lines of scanned dombra music and the same lines as mula read them, appearing from left to right" width="100%" />

</div>

`mula` (`v0.3.0`) is built for real Kazakh dombra sheet music: vintage Soviet print, faded or broken staff lines, dense double-beams, double stops, two voices on one staff, meters that change every bar, rapid slashed grace-note chains, tuplets, handwritten notebooks, and mobile phone photos. Its goal is to digitize an archive of 3,259 kuis across 95 books into clean MusicXML, MIDI, `П` / `V` bowing marks, and ergonomic dombra tablature.

## How well `mula v0.3.0` reads

### 1. On 16 completely unseen real Kazakh books (727–732 bars)

Full JSON: [`benchmarks/results/unseen_16books_v030.json`](benchmarks/results/unseen_16books_v030.json).

| Version | Valid-meter bars | Broken bars | Change vs `v0.0.1` base |
|---|---:|---:|---:|
| `mula v0.0.1` (base) | 621 / 727 (85.42%) | 106 | baseline |
| `mula v0.0.2` (`+staff-tta`) | 651 / 727 (89.55%) | 76 | -30 broken bars (-28.3%) |
| `mula v0.1.0` (base weights) | 628 / 727 (86.38%) | 99 | -7 broken bars |
| `mula v0.1.0` (full pipeline) | 653 / 727 (89.82%) | 74 | -32 broken bars (-30.2%) |
| **`mula v0.3.0` (base weights, SFT + GRPO)** | **639 / 732 (87.30%)** | **93** | -13 broken bars (weights alone) |
| **`mula v0.3.0` (full pipeline)** | **668 / 732 (91.26%)** | **64** | **-42 broken bars (-39.6%)** |

### 2. On locked real Kazakh book staves (31 staves)

Full JSON: [`benchmarks/results/staff_eval_v030.json`](benchmarks/results/staff_eval_v030.json).

| Metric | `mula v0.0.1` | `mula v0.1.0` | **`mula v0.3.0` (GRPO)** |
|---|---:|---:|---:|
| Official OMR-NED (error, lower is better) | 3.63% | **3.57%** | 3.66% |
| Notes NED (error, lower is better) | 3.04% | **3.02%** | 3.04% |
| Symbol Error Rate (SER, lower is better) | 4.44% | 4.38% | **4.35%** |
| Pitch F1 | 98.98% | 99.02% | **99.03%** |
| Note F1 | 97.21% | 97.21% | **97.22%** |

### 3. Across 24 visual styles (72 unseen staves: vintage books, Soviet scans, handwriting, phone photos)

Lower error (symbol NED %) is better. Full JSON: [`benchmarks/results/unseen_24styles_v030.json`](benchmarks/results/unseen_24styles_v030.json).

| Test category | Legacy pre-v0.0.1 | `mula v0.1.0` | **`mula v0.3.0` (GRPO)** |
|---|---:|---:|---:|
| Overall mean error | 16.22% | 10.44% | **8.24%** (-21.1% vs `v0.1.0`) |
| Typical page (median error) | 9.52% | 5.30% | **3.45%** (-34.9% vs `v0.1.0`) |
| Dombra kui idioms (`kui_idioms`) | 5.16% | 2.84% | **2.42%** |
| Dombra general (`dombra_atlas`) | 9.78% | 5.86% | **3.67%** |
| Dense complex (`dense_complex`) | 13.53% | 9.06% | **7.38%** |
| Rare symbols (`symbol_atlas`) | 30.34% | 22.58% | **17.84%** |
| Multi-clef (`clefs_atlas`) | 23.54% | 12.73% | **10.62%** |
| Aged vintage books | 12.93% | 7.43% | **6.16%** |
| Heavy / broken Soviet scans | 24.96% | 17.04% | **12.49%** (-26.7% vs `v0.1.0`) |
| Handwritten sheets | 14.90% | 8.61% | **6.74%** |
| Mobile phone photos | 13.22% | 11.09% | **9.52%** |

### 4. Kazakh dombra bowing (`П` / `V`) & ergonomic tablature (`v0.2.0`)

- **Exact notehead-aligned `П` / `V` bowing (`omr_pipeline/dombra_bowing.py`):** Tilt-aware 5-line comb staff finder, topological `П` / `V` classifier (with fermata, beam-stem, and Cyrillic text-word rejection), and barline-locked visual notehead DP alignment.
  - Across 5 real Kazakh book staves (`33` printed bowing marks): exact note-level F1 jumped from **37.9%** (`11/33`, P 44.0%, R 33.3%) to **100.0%** (`33/33`, P 100.0%, R 100.0%), with **0 / 26** false positives on clean negative staves.
  - On extra unseen real books: modern engraved (`23/23` and `27/27`), faded broken-line Soviet scan (`2/22 -> 19/22`).
- **Minimum-hand-movement Viterbi tablature (`omr_pipeline/dombra_tab.py`):** Global dynamic programming over all onsets minimizes left-hand position shifts, eliminates physically unplayable stretches via open-string voicings, preserves hand position across open strings, and automatically detects `quint` (`теріс бұрау`, D4–A4) vs `quart` (`кварта`, D4–G4).
  - On *Qosalqa* (486 onsets): large hand jumps (`> 3` frets) cut by **-56.3%** (`16 -> 7`), max finger stretch cut from **7 -> 3 frets**, total hand movement **-7.0%**.
  - On *Zhaylau* (230 onsets, `--tab auto`): total hand movement **-20.6%** (`326 -> 259`), large jumps **-61.5%** (`13 -> 5`).
  - Across 31 locked gold staves (`--tab auto`): max finger stretch **5 -> 3 frets**, max jump **12 -> 10 frets**, ergonomic cost **-11.8%**, **0** unplayable notes.

<p align="center">
  <img src="docs/assets/mula_other_readers.png" alt="Comparison of OMR readers on PRAIG/SMB" width="100%" />
</p>

**Good to know**

- No test or exam kui is ever used in training (automated title, ID, and MusicXML `LeakDetector` checks run on every pack).
- Slashed grace notes (`<grace slash="yes"/>`) are preserved in post-processing so rendered MusicXML matches Kazakh dombra notation.
- Bar-level multi-view `--staff-tta` (`faded_heal` + `crisp_debold`) triggers only on staves with a broken-meter bar and only replaces a broken bar when the alternate view fills the exact meter with `>= 0.50` melody overlap.

## Use it

You need [`uv`](https://docs.astral.sh/uv/) and `pdftoppm` (part of Poppler).

**1. Get the `v0.3.0` model** (downloads `mula.zip` into `models/mula/`):

```bash
python3 omr_training/download_weights.py
```

**2. Read a PDF:**

```bash
uvx --python 3.12 --with music21 --with opencv-python-headless --with pillow --with numpy python omr_pipeline/ingest_kui.py "/path/to/kui.pdf"
```

The result is written to `omr_output/<kui>_mula/`: MusicXML and MIDI. A page takes about 20–30 seconds on CPU.

| Option | What it does |
|---|---|
| `--tab auto` | Also writes dombra tablature (string and fret), tuning chosen automatically |
| `--detect-bowing` | Detects `П` / `V` dombra strumming marks and writes them into MusicXML |
| `--backend colab` | Runs on a Google Colab GPU instead of this computer |
| `--one-model` | Faster: doubtful staves are not read a second time by the upstream fallback |
| `--no-fixes` | Turns off broken-staff repair, tuplets/meters fixes, and `--staff-tta` |
| `--custom-weights DIR` | Runs other ONNX weights with the same pipeline |

**3. Review by eye and ear** in the browser (scan above rendered score, with dombra audio playback):

```bash
./start_omr_review.sh
```

## How it works

```mermaid
flowchart LR
    A["Scanned PDF / Photo"] --> B["Repair scan:<br/>staff lines, dust"]
    B --> C["Find and straighten<br/>each staff"]
    C --> D["mula v0.3.0 reads<br/>each staff"]
    D --> E{"Do all bars<br/>fill meter?"}
    E -- no --> F["Bar-level Staff-TTA<br/>+ second reader"]
    F --> G
    E -- yes --> G["Post-process:<br/>MusicXML, MIDI, bowing, tab"]
```

`mula v0.3.0` is trained in two stages on **7,801 leak-checked staves** plus **144 hard broken-meter real Kazakh staves** via sequence-level **Musical-Reward GRPO RL**:

- **Stage 1 — Targeted SFT (`7,801` staves, `99.70%` realVal acc):**
  - **3,579 real Kazakh book staves across 75+ books:** 1,648 dual-teacher-verified real staves, 1,904 spliced real bars & real grace-note grafts, and 27 musician-verified gold staves.
  - **Note Atlas v2 + v3 (`4,200` exact-label staves, `omr_training/atlas_v2.py` & `omr_training/build_v030.py`):** full `homr` symbol encyclopedia plus +1,200 targeted `rare_rhythm_atlas` (double dots, 32nds/64ths, 5:4/6:4/7:4 tuplets, 5/16 & 7/16 meters, trills/mordents/turns), `soviet_dense_kui`, and `clefs_atlas` staves.
  - **24 realistic visual styles (`omr_training/book_styles.py`):** Soviet-scan & phone-photo targeted weights across 18 vintage Kazakh book styles, 3 handwritten styles, and 3 mobile phone photo styles.
- **Stage 2 — Musical-Reward GRPO (`omr_training/grpo_tromr.py`):** 240 steps (`G=4` batched KV-cache rollouts) directly optimizing exact multi-voice bar-meter validity, visual notehead-count agreement, melody pitch preservation (`pitch_overlap >= 0.65`), and sequence-level `1 - NED`, regularized with analytical Schulman KL (`beta=0.04`) + SFT anchor (`0.15`).

## Repository

| Folder | Content |
|---|---|
| `omr_pipeline/` | PDF to MusicXML, MIDI, bowing, and dombra tablature (`ingest_kui.py`, `dombra_postprocess.py`) |
| `omr_training/` | Note Atlas v2 generator, 24 visual styles, dual-teacher 95-book mining, `--staff-tta`, ONNX blending, and Colab T4 training |
| `omr_review_app/` | Browser review workbench (`/`, `/check`, `/check?set=v18`) |
| `benchmarks/` | Evaluation scripts and benchmark JSON reports |
| `dombra_dataset/` | 31 locked test staves with their reference MusicXML |
| `docs/` | Website, history, and visual assets |

Run all unit tests and leak/gold checks:

```bash
./run_tests.sh
```

What comes next is in [`ROADMAP.md`](ROADMAP.md).

## License

The weights are under CC BY-SA 4.0. Attribution and base-model notice are in [`LICENSE_WEIGHTS.md`](LICENSE_WEIGHTS.md).
