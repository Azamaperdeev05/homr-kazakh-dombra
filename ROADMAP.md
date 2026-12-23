# What comes next for mula

How the model got here is in [`docs/HISTORY.md`](docs/HISTORY.md).

1. **Digitize the archive.** 3,259 kuis, 11,647 pages. Start with a first batch of kuis, look at the results, then go on.
2. **Handwriting.** `mula` reads 9 of 29 handwritten bars. It needs bars corrected by hand; so far 108 were usable.
3. **A better test.** The 31 locked staves lack 23 printed grace notes and one staff has wrong triplets. A musician should
   confirm the corrected copy in `benchmarks/gold_corrected/` and the 100 new bars. Aday and Sarzhaylau still need full
   transcriptions, and 5 to 7 more test kuis from other books would help.
4. **Symbols it has hardly seen:** 64th notes, groups of five and seven, trills, crossed note heads, clefs other than treble.
5. **Strumming marks.** `П` and `V` are found but often land on the wrong note. Place them by the position of
   the note heads and measure the accuracy on several books.
6. **Tablature.** Choose strings and frets so that the hand moves as little as possible.
