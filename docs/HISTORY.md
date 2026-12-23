# How mula was made

A log of the experiments that led to `mula`: what was changed, what came out, what was learned. None of these versions
is needed to use the tool.

The main number is OMR-NED on 31 real staves that no model was trained on (lower is better), always with the same steps
around the model. The untrained starting model gets `4.96%` there.

| Version | Date | What was changed | 31 staves | What was learned |
|---|---|---|---:|---|
| v2 | 2026-12-16 | 1,200 drawn staves made to look like old scans | - | Training works at all |
| v3 | 2026-12-16 | 3,000 drawn staves, damage renewed every epoch, 32 real paper textures | - | Better on drawn staves only |
| v4 | 2026-12-16 | First real staves (404), read by the model itself and filtered | - | Grammar rules in decoding and line repair help most |
| v5 | 2026-12-17 | 638 real staves; average of two models | - | Its numbers were wrong: test staves were in the training data |
| v6 | 2026-12-17 | Clean restart, test kuis locked away; 2,800 drawn staves | 6.21% on 12 staves | Too many drawn staves make reading of real books worse |
| v7 | 2026-12-17 | Only 412 real staves on which two models agree, low learning rate | 2.45% | First real gain |
| v8 | 2026-12-18 | v7 and 900 drawn staves with rising difficulty | 3.26% | Worse on clean staves, better on worn pages |
| v9 | 2026-12-19 | 1,327 real staves on which two models agree | 5.80% | Easy staves teach nothing new; one stave with a printed `ff` collapsed |
| v10 | 2026-12-20 | Same staves, half the learning rate | 6.15% | Same collapse |
| v11 | 2026-12-21 | Four errors in the training code fixed | 5.87% | The fixes stay, the data was the problem |
| v12 | 2026-12-21 | Staves with dynamics repeated three times | 6.14% | Repeating does not replace missing examples |
| v13 | 2026-12-22 | 412 real staves and 900 drawn ones with a realistic share of symbols; no new collapse allowed | 2.27% | Dynamics came back; grace notes and blurred triplets still missed |
| v14 | 2026-12-22 | 14 staves corrected by hand and 1,300 new drawn staves | 2.69% | Drawn grace notes are cleaner than printed ones and teach nothing |
| v15 | 2026-12-23 | Real grace notes cut out of scans, all kinds of notes, bent pages | 3.24% | 34 of 39 real grace notes read instead of 8, but classical music got worse |
| v16 | 2026-12-23 | 1,188 whole bars with triplets, rests and handwriting cut out of 44 books, joined into 1,100 staves | 3.61% | Best on real pages, classical music still worse |
| **mula** | 2026-12-23 | Weights of v16 and v13 averaged, 0.6 to 0.4 | 3.04% | Keeps the gain on real pages and nearly all of the classical accuracy |

Why the later models look worse on the 31 staves: 27 grace notes are printed there and the reference has 4 of them, and one
staff has wrong triplets. A model that reads them is counted as wrong. On a copy of the reference with these bars written
down, v13 gets `5.14%`, v16 `3.02%` and mula `2.53%`; on the 23 staves without such faults v13 gets `0.41%`, mula `0.39%`.

## Outside the model

- **Errors around the model.** Most mistakes of v13 came from the code around it: triplets deleted from short bars, smudged
  time signatures, broken or missed staves, faded lines. Fixing that raised bars that fill their meter on 37 real pages
  from `85.4%` to `89.3%` without any training.
- **Second reader.** The starting model reads again only the staves with a bar that does not fill its meter (`90.3%`).

## Rules that came out of this

1. Lock test kuis away before training, and check every pack for them.
2. Train on real print. Drawn staves help only with damage and rare symbols.
3. Before teaching a symbol, check that the model really misses it.
4. Check every label by machine (bars fill their meter, triplets marked, clef and key present) and look at samples by eye.
   Two models that agree on handwriting are still wrong in one bar of five.
5. After fine-tuning, average with the older model to keep what it knew.

Detailed notes in Kazakh are in [`benchmarks/synthetic_kuis/README.md`](../benchmarks/synthetic_kuis/README.md), raw numbers
in [`benchmarks/results/`](../benchmarks/results).
