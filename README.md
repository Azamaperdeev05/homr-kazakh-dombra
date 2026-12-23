<div align="center">

# mula

### Sheet music reader for the Kazakh dombra

**Turns scans, phone photos, and handwritten sheets of Kazakh dombra kuis into MusicXML and MIDI.**

**[See and hear it on the website](https://azamaperdeev05.github.io/mula/)** (in Kazakh)

![Version: v0.0.1](https://img.shields.io/badge/version-v0.0.1-191919?style=flat-square)
![24-style median error: 4.80%](https://img.shields.io/badge/24--style%20median%20error-4.80%25-257de0?style=flat-square)
![Dombra kui idioms error: 2.69%](https://img.shields.io/badge/dombra%20idioms%20error-2.69%25-257de0?style=flat-square)
![Locked real staves Pitch F1: 99.0%](https://img.shields.io/badge/real%20books%20pitch%20F1-99.0%25-257de0?style=flat-square)
[![Weights: CC BY-SA 4.0](https://img.shields.io/badge/weights-CC%20BY--SA%204.0-666666?style=flat-square)](LICENSE_WEIGHTS.md)

<img src="docs/assets/mula_demo.gif" alt="Three lines of scanned dombra music and the same lines as mula read them, appearing from left to right" width="100%" />

</div>

`mula` (`v0.0.1`) is built for real Kazakh dombra sheet music: vintage Soviet print, faded or broken staff lines, dense double-beams, double stops, two voices on one staff, meters that change every bar, rapid slashed grace-note chains, tuplets, handwritten notebooks, and mobile phone photos. Its goal is to digitize an archive of 3,259 kuis across 95 books into clean MusicXML, MIDI, and dombra tablature.

## How well `mula v0.0.1` reads

### Across 24 visual styles (72 unseen staves: vintage books, Soviet scans, handwriting, phone photos)

Lower error (symbol NED %) is better. Full JSON: [`benchmarks/results/unseen_24styles_v18.json`](benchmarks/results/unseen_24styles_v18.json).

| Test category | Previous `mula` | **`mula v0.0.1`** |
|---|---:|---:|
| Overall mean error | 16.22% | **10.03%** |
| Typical page (median error) | 9.52% | **4.80%** |
| Dombra kui idioms (`kui_idioms`) | 5.16% | **2.69%** |
| Dombra general (`dombra_atlas`) | 9.78% | **5.07%** |
| Aged vintage books | 12.93% | **7.19%** |
| Heavy / broken Soviet scans | 24.96% | **16.60%** |
| Handwritten sheets | 14.90% | **7.88%** |
| Mobile phone photos | 13.22% | **10.40%** |

### On locked real Kazakh book staves (31 staves)

Full JSON: [`benchmarks/results/staff_eval_v18.json`](benchmarks/results/staff_eval_v18.json).

| Metric | **`mula v0.0.1`** |
|---|---:|
| Pitch F1 | **98.98%** |
| Note F1 | **97.21%** |
| Notes NED (error) | **3.04%** |
| Official OMR-NED (error) | **3.66%** |

<p align="center">
  <img src="docs/assets/mula_other_readers.png" alt="Comparison of OMR readers on PRAIG/SMB" width="100%" />
</p>

**Good to know**

- No test kui is ever used in training (automated leak detection runs on every pack).
- Slashed grace notes (`<grace slash="yes"/>`) are preserved in post-processing so rendered MusicXML matches Kazakh dombra notation.
- Very heavily degraded scans and 5–6 consecutive grace-note chains can still produce occasional rhythm errors; the built-in browser review workbench lets you inspect and listen bar-by-bar.

## Use it

You need [`uv`](https://docs.astral.sh/uv/) and `pdftoppm` (part of Poppler).

**1. Get the model** (places ONNX weights in `models/mula/`):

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
| `--one-model` | Faster: doubtful staves are not read a second time |
| `--no-fixes` | Turns off the repair of broken staves, triplets and time signatures |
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
    C --> D["mula v0.0.1 reads<br/>each staff"]
    D --> E{"Do bars fill<br/>their meter?"}
    E -- no --> F["Second model<br/>re-reads staff"]
    F --> G
    E -- yes --> G["Post-process:<br/>MusicXML, MIDI, tab"]
```

`mula v0.0.1` is trained on a leak-checked hybrid dataset built specifically for Kazakh dombra sheet music:

- **Note Atlas v2 (`omr_training/atlas_v2.py`):** 3,000 exact-label staves covering all valid `homr` symbols, whole-to-64th notes, dots, tuplets (`3:2`, `5:4`, `6:4`, `7:4`), 6 clefs, rapid slashed grace-note chains, dense 16th double-beams, and two-voice 6/8 shertpe patterns.
- **24 realistic visual styles (`omr_training/book_styles.py`):** 18 vintage Kazakh book and Soviet print styles (zincography plate cracks, heavy ink bleed, dotted mimeograph dropouts, aged paper, gutter bend, bleed-through, close `П / V / б / с` bowing and Cyrillic headers), 3 handwritten notebook styles, and 3 mobile phone photo styles.
- **Real Kazakh book staves + human-verified active learning:** real scanned book staves, grace-note grafts, spliced real bars, and musician-checked staves from unseen books, fine-tuned on Google Colab T4 with hard-example mining.

## Repository

| Folder | Content |
|---|---|
| `omr_pipeline/` | PDF to MusicXML, MIDI, bowing, and dombra tablature (`ingest_kui.py`, `dombra_postprocess.py`) |
| `omr_training/` | Note Atlas v2 generator, 24 visual styles, leak checks, ONNX blending, and Colab T4 training |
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
