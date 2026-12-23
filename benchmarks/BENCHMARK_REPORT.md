# How mula was measured

All numbers are from 2026-12-22 and 2026-12-23, on Modal GPUs. "Starting model" is the untrained upstream model with the same
steps around it. Results of earlier experiments are in [`docs/HISTORY.md`](../docs/HISTORY.md), raw files in
[`results/`](results).

## Real books

| Test | Starting model | mula |
|---|---:|---:|
| 20 hard lines from 11 kuis, bars fully right | 54 / 82 | **68 / 82** |
| The same lines, printed grace notes found | 8 / 39 | **31 / 39** |
| 4 pages, bars with triplets | - | **22 / 25** |
| 4 pages, bars on pages with many rests | - | **39 / 46** |
| 4 pages, handwritten bars | - | **9 / 29** |
| 27 pages of kuis not used in training, bars that fill their meter | 82.9% | **90.6%** |
| The same with 10 more pages, some lines of which were in the training data | 84.5% | **92.1%** |

In these rows `mula` works as in the tool, with the second reader; the starting model works alone. The gain on the hard lines is
17 points (95% interval 8.5 to 26.2).

- The answers for the hard lines (`omr_review_app/check/truth.py`, `exam.py`) and for the 4 pages (`exam_symbols.py`) were
  written down from enlarged scans by an AI assistant. A musician has not confirmed them.
- The handwritten test page is from a book whose other kuis were used in training.
- "Fills its meter" is only a hint: a bar can add up and still have a wrong note.

## 31 locked staves

Two kuis, Qosalqa (12 staves) and Aman Bol (19), never used in training ([`eval_split.json`](eval_split.json)). The model reads
alone here, without the second reader.

| OMR-NED, lower is better | Starting model | v13 | mula |
|---|---:|---:|---:|
| Reference as audited by a musician | 4.96% | **2.27%** | 3.04% |
| Corrected copy (`gold_corrected/`) | 3.76% | 5.14% | **2.53%** |
| 23 staves without faults in the reference | - | 0.41% | **0.39%** |

The audited reference has 4 of 27 printed grace notes and wrong triplets in one staff. A model that reads them is counted as
wrong there. The corrected copy ([`gold_corrections.py`](gold_corrections.py)) waits for a musician, so both numbers are given.

## Classical music

| OMR-NED, first 20 pages | Starting model | mula |
|---|---:|---:|
| PRAIG/SMB | 17.99% | **17.12%** |
| Polish Scores | 19.46% | **18.84%** |

### Compared with other readers

Token error (OMR-NED of the upstream benchmark) on the first 10 pages of PRAIG/SMB. Only `mula` and the starting model were
measured here; the other numbers are the ones published in the
[benchmark of the starting model](https://github.com/liebharc/homr/blob/main/Benchmark.md), as of 2026-12-23.

| mula | Starting model | oemer | Transcoda | SMT |
|---:|---:|---:|---:|---:|
| **16.2%** | 16.5% (published: 16.9%) | 38.0% on 13 pages | 50.1% on 9 pages | 75.6% on 11 pages |

This does not make `mula` the best reader of all music. The measure was written for the starting model and may favour it, ten
pages are few, and [Copisteria](https://github.com/kobimusic/copisteria) reports lower errors than the starting model in its own
benchmark of classical music. No other program has been tried on dombra music.

## Invented kuis

Ten made-up kuis printed clean, on old paper and as worn black-and-white copies: [`synthetic_kuis/`](synthetic_kuis/README.md)
(notes in Kazakh). `mula` has not been run on them yet.

## Measures

- **OMR-NED** (`musicdiff`): how much has to be edited to get from the result to the reference.
- **Bar fully right:** every note has the right pitch, place and length.
- **Interval:** paired bootstrap over staves or pages.
