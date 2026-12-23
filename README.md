<div align="center">

# mula

### Sheet music reader for the Kazakh dombra

**Turns scans of old printed books into MusicXML and MIDI.**
The most accurate reader of dombra sheet music we have tested.

**[See and hear it on the website](https://azamaperdeev05.github.io/mula/)** (in Kazakh)

![Real books: 83% of hard bars right](https://img.shields.io/badge/real%20books-83%25%20of%20hard%20bars%20right-257de0?style=flat-square)
![Grace notes found: 31 of 39](https://img.shields.io/badge/grace%20notes-31%20of%2039%20found-257de0?style=flat-square)
![Triplets: 22 of 25 bars right](https://img.shields.io/badge/triplets-22%20of%2025%20bars%20right-257de0?style=flat-square)
[![Model: release mula](https://img.shields.io/badge/model-download-191919?style=flat-square)](../../releases/tag/mula)
[![Weights: CC BY-SA 4.0](https://img.shields.io/badge/weights-CC%20BY--SA%204.0-666666?style=flat-square)](LICENSE_WEIGHTS.md)

<img src="docs/assets/mula_demo.gif" alt="Three lines of scanned dombra music and the same lines as mula read them, appearing from left to right" width="100%" />

</div>

`mula` is made for old printed books: double stops, two voices on one staff, meters that change every bar, grace notes,
triplets with a blurred digit and faded staff lines. Its purpose is to turn an archive of 3,259 kuis from 95 books into digital
scores.

## How well it reads

<p align="center">
  <img src="docs/assets/mula_real_books.png" alt="Bars fully right on hard lines: starting model 66 percent, mula 83. Printed grace notes found: 21 and 79 percent. Bars that fill their meter on 27 pages: 83 and 91 percent." width="100%" />
</p>

<p align="center">
  <img src="docs/assets/mula_other_readers.png" alt="Error on 10 pages of PRAIG/SMB: mula 16.2 percent, starting model 16.5, oemer 38.0, Transcoda 50.1, SMT 75.6." width="100%" />
</p>

| Test | Starting model | **mula** |
|---|---:|---:|
| Hard lines of real books, bars fully right (of 82) | 54 | **68** |
| Printed grace notes found on those lines (of 39) | 8 | **31** |
| 27 pages of real books, bars that fill their meter | 82.9% | **90.6%** |
| 31 locked real staves, error (OMR-NED) | 4.96% | **3.04%** |
| The same staves with the missing grace notes added to the reference | 3.76% | **2.53%** |
| Classical music, PRAIG/SMB-20, error | 17.99% | **17.12%** |
| Classical music, Polish-Scores-20, error | 19.46% | **18.84%** |

On 100 more real bars with difficult symbols, `mula` reads 22 of 25 bars with triplets, 39 of 46 on pages with many rests, and
9 of 29 handwritten bars.

**Good to know**

- No kui in these tests was used in training.
- The correct answers for the hard lines, the 100 bars and the added grace notes were written down from the scans by an AI
  assistant. A musician has not confirmed them yet.
- On dombra music `mula` was compared with the model it started from and its own earlier versions. Other programs, such as
  Audiveris or Copisteria, have not been tried on it.
- Handwriting is the weak point, and the place of the strumming marks `П` and `V` is still approximate.

Every number with its conditions: [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md).

## Use it

You need [`uv`](https://docs.astral.sh/uv/) and `pdftoppm` (part of Poppler).

**1. Get the model** (105 MB, goes to `models/mula/`):

```bash
python3 omr_training/download_weights.py
```

**2. Read a PDF:**

```bash
uvx --python 3.12 --with music21 --with opencv-python-headless --with pillow --with numpy python omr_pipeline/ingest_kui.py "/path/to/kui.pdf"
```

The result is in `omr_output/<kui>_mula/`: MusicXML and MIDI. A page takes about half a minute on a Mac.

| Option | What it does |
|---|---|
| `--tab auto` | Also writes dombra tablature (string and fret), tuning chosen automatically |
| `--backend colab` | Runs on a Google Colab GPU instead of this computer |
| `--one-model` | Faster: doubtful staves are not read a second time |
| `--no-fixes` | Turns off the repair of broken staves, triplets and time signatures |
| `--custom-weights DIR` | Runs other weights with the same steps |

**3. Check the result by eye and ear** in the browser, scan above score, with a dombra sound:

```bash
./start_omr_review.sh
```

## How it works

```mermaid
flowchart LR
    A["Scanned PDF"] --> B["Repair the scan:<br/>staff lines, dust"]
    B --> C["Find and straighten<br/>the staves"]
    C --> D["mula reads<br/>each staff"]
    D --> E{"Do the bars<br/>add up?"}
    E -- no --> F["A second model<br/>reads the staff again"]
    F --> G
    E -- yes --> G["MusicXML, MIDI,<br/>tablature"]
```

`mula` learned from real print: whole bars with triplets, rests and handwriting were cut out of 44 books and joined into new
staves, and real grace notes were cut out of scans. The full story, version by version, is in
[`docs/HISTORY.md`](docs/HISTORY.md).

## Repository

| Folder | Content |
|---|---|
| `omr_pipeline/` | From PDF to MusicXML, MIDI and tablature |
| `omr_training/` | Training data, training and leak checks |
| `omr_review_app/` | Review site in the browser |
| `benchmarks/` | Tests and results |
| `dombra_dataset/` | The 31 locked test staves with their correct scores |
| `docs/` | Website, development history and pictures |

Run all tests with `./run_tests.sh`. What comes next is in [`ROADMAP.md`](ROADMAP.md).

## License

The weights are under CC BY-SA 4.0. They were trained further from other weights, and that license requires naming them; the
notice is in [`LICENSE_WEIGHTS.md`](LICENSE_WEIGHTS.md).
