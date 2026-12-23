#!/usr/bin/env python3
"""
Second exam: triplets, rests and handwriting on four real pages of kuis that no model was trained on (2026-12-23).

Claude compared every listed bar with the enlarged scan. Bars in RIGHT are printed as v15 read them, bars in TRUTH are
written down here (notation of truth.py); bars that contradict their own meter or are not legible are left out. Not yet
confirmed by a musician.
  python3 omr_review_app/check/exam_symbols.py sym_v13_two sym_v15_two ...      folders in benchmarks/synthetic_kuis/pred
"""
from __future__ import annotations

import os
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), "benchmarks", "synthetic_kuis")]
import exam  # noqa: E402
import score_kuis as sk  # noqa: E402
import truth  # noqa: E402

BASE = "sym_v15_two"
KINDS = {"k2898-2": "rests", "k2053-2": "rests", "k2042-2": "triplets", "k2231-2": "handwriting"}
RIGHT = {
    "k2898-2": {1: (4,), 4: (1, 2, 3), 5: (1, 2, 3, 4), 6: (1, 2, 3, 4), 7: (1, 2, 3, 4), 8: (1, 2), 10: (1, 2, 3, 4)},
    "k2042-2": {1: (2, 3), 2: (1, 2, 3, 4, 5), 3: (1, 2, 3, 4, 5), 4: (1, 2, 3, 4, 5), 5: (1, 2, 3, 4, 5)},
    "k2053-2": {1: (1, 2, 3, 4), 3: (1,), 4: (1, 2, 3, 4, 5), 5: (2,), 6: (1, 3, 4, 5)},
    "k2231-2": {1: (2, 3, 4), 2: (5,), 5: (2,), 6: (5,), 8: (2, 4)},
}
OCTAVES = "[G4:.5 G4:.25 G4:.25] [G4:.5 G4:.25 G4:.25] | [C5:.5 C5:.25 C5:.25] [C5:.5 C5:.25 C5:.25]"
THREE = "[A4:.5 B-4:.5 C5:t G4:t B-4:t] | [D4:.5 F4:.5 G4:t G4:t G4:t]"
HIGH = "[F#5:.25 F#5:.25 F#5:.5 E5:.25 G4:.25] [C5:.5 B4:.5] ~C5 | [B4:.25 B4:.25 B4:.5 B4:.5] [G4:.5 G4:.5]"
LOW = "[A4:.25 A4:.25 A4:.5 C5:.25 G4:.25] [D5:.5 C5:.5] | [D4:.25 D4:.25 D4:.5 D4:.5] [A4:.5 A4:.5]"
SHORT = "[D5+A4:.25 E5+A4:.25 C5+A4:.25 B4+D4:.75]"
TRUTH = {
    "k2898-2:1:1": "[C5:.5 C5:.5 C5:.5] r:.5 | [G4:.5 G4:.5 G4:.5 A4:.5]",
    "k2898-2:1:2": "[C5:.5 C5:.5 C5:.5] r:.5 | [G4:.5 G4:.5 G4:.5 A4:.5]",
    "k2898-2:1:3": "[B4:.5 B4:.5 B4:.5] r:.5 | [G4:.5 G4:.5 G4:.5 A4:.5]",
    "k2898-2:4:4": "[G4:.5 C6:t B5:t B5:t] B5:.5 r:.5 | D4:.5 [G5:t G5:t G5:t] G5:.5 r:.5",
    "k2898-2:8:4": OCTAVES,
    "k2898-2:9:1": OCTAVES,
    "k2898-2:9:2": "[E5:T E5:T F5:T] [G5:.5 A5:.5] [B5:.5 B5:.5] | [C5:T C5:T C5:T] [D5:.5 D5:.5] [D5:.5 D5:.5]",
    "k2042-2:1:1": "[F5+B-4:T E5+A4:T D5+A4:T] E5+A4:1",
    "k2042-2:1:4": "[E5+A4:T D5+A4:T C5+A4:T] D5+A4:1",
    "k2042-2:1:5": "[D5+A4:T C5+A4:T C5+A4:T] F5+A4:1",
    "k2053-2:5:1": "G4:.5 D6:1 [C6:.25 B-5:.25 A5:.25] r:.25 [A5+F5:.25 A5+F5:.75] A5+F5:1.5 | s:1.5 r:.75 G5:.25",
    "k2053-2:5:3": "r:1.5 G5:.5 [A5:.5 G5:.5 A5:.5] A5+F5:1 A5+F5:.5 | [D4:.5 D5:.5 F5:.5 F5:.5] [F5:.5 F5:.5 F5:.5]",
    "k2231-2:1:1": THREE,
    "k2231-2:1:5": "[B4+D4:.25 C5+D4:.25 D5+D4:.5 E5+D4:.5] [F#5+D4:.5 D5+D4:.5]",
    "k2231-2:2:1": HIGH,
    "k2231-2:2:2": LOW,
    "k2231-2:2:3": SHORT,
    "k2231-2:2:4": THREE,
    "k2231-2:5:1": "[F#5+D4:.25 F#5+D4:.25 F#5+D4:.5 G5+D4:.5] ~F#5 [E5+D4:.5 E5+D4:.5]",
    "k2231-2:5:3": "[E5+D4:.25 F#5+D4:.25 G5+D4:.5 A5+D4:.5] [F#5+D4:.5 ~G5 F#5+D4:.5]",
    "k2231-2:5:4": "[A5+D4:.25 A5+D4:.25 A5+D4:.5 G5+D4:.5] [F#5+D4:.5 ~G5 D5+D4:.5]",
    "k2231-2:6:1": HIGH,
    "k2231-2:6:2": LOW,
    "k2231-2:6:3": SHORT,
    "k2231-2:6:4": THREE,
    "k2231-2:8:1": LOW,
    "k2231-2:8:3": THREE,
    "k2231-2:8:5": "[A4+F4:.25 A4+E4:.25 A4+F4:.5 A4+E4:.5] [A4+D4:.5 A4+D4:.5]",
    "k2231-2:12:1": "[F#5+D4:.25 F#5+D4:.25 F#5+D4:.5 G5+D4:.5] [F#5+D4:.5 ~A5 G5+D4:.5]",
    "k2231-2:12:2": "[A5+D4:.25 B5+D4:.25 A5+D4:.5 G5+D4:.5] [F#5+D4:.5 E5+D4:.5]",
    "k2231-2:12:3": "[D5+D4:.25 D5+D4:.25 D5+D4:.5 D5+A4:.5] [D5+D4:.5 D5+D4:.5]",
    "k2231-2:12:4": "[D5+D4:.25 D5+D4:.25 D5+D4:.5 D5+A4:.5] [D5+D4:.5 D5+D4:.5]",
    "k2231-2:12:5": "[E5+D4:.25 F#5+D4:.25 G5+D4:.5 A5+D4:.5] [F#5+D4:.5 ~G5 F#5+D4:.5]",
}


def single(bars: list[dict]) -> list[dict]:
    for b in bars:
        b["notes"] = Counter(set(b["notes"]))
    return bars


def pages() -> dict[str, tuple[list[dict], list[tuple[int, str, int]]]]:
    """page -> (true bars of the whole page for alignment, [(bar index, key, printed grace notes)])"""
    out = {}
    for page, right in RIGHT.items():
        path = os.path.join(exam.PRED, BASE, page + ".musicxml")
        bars, wanted = single(sk.read_bars(path)), []
        for n, line in enumerate(exam.lines(ET.parse(path).getroot()), 1):
            for k, (i, _) in enumerate(line, 1):
                key = f"{page}:{n}:{k}"
                if key in TRUTH:
                    assert k not in right.get(n, ()), key
                    bars[i]["notes"], graces = truth.notes(TRUTH[key])
                elif k in right.get(n, ()):
                    graces = sum(bars[i]["grace"].values())
                else:
                    continue
                wanted.append((i, key, graces))
        out[page] = (bars, wanted)
    found = {key for _, w in out.values() for _, key, _ in w}
    assert set(TRUTH) <= found, set(TRUTH) - found
    return out


def score(folder: str) -> dict[str, tuple[bool, int, int, int]]:
    """key -> (bar right, printed graces, graces found, graces read)"""
    rows = {}
    for page, (gold, wanted) in pages().items():
        path = os.path.join(exam.PRED, folder, page + ".musicxml")
        pred = single(sk.read_bars(path)) if os.path.isfile(path) else []
        pair = {g: p for g, p in sk.align(gold, pred) if g is not None}
        for i, key, graces in wanted:
            p = pred[pair[i]] if pair.get(i) is not None else None
            read = sum(p["grace"].values()) if p else 0
            rows[key] = (p is not None and p["notes"] == gold[i]["notes"], graces, min(graces, read), read)
    return rows


def main() -> None:
    first = None
    for folder in sys.argv[1:]:
        rows = score(folder)
        text = []
        for kind in ("triplets", "rests", "handwriting"):
            r = [v[0] for k, v in rows.items() if KINDS[k.split(":")[0]] == kind]
            text.append(f"{kind} {sum(r)}/{len(r)}")
        ok, printed, found, read = (sum(v[i] for v in rows.values()) for i in range(4))
        line = f"{folder:18} bars right {ok}/{len(rows)}  " + "  ".join(text) + f"  graces {found}/{printed} (read {read})"
        if first is None:
            first = rows
        else:
            lines = sorted({k.rsplit(":", 1)[0] for k in rows})
            per = {s: [rows[k][0] - first[k][0] for k in rows if k.rsplit(":", 1)[0] == s] for s in lines}
            rng, out = random.Random(0), []
            for _ in range(5000):
                z = [d for _ in lines for d in per[rng.choice(lines)]]
                out.append(100 * sum(z) / len(z))
            out.sort()
            line += f"  vs {sys.argv[1]}: {100 * (ok - sum(v[0] for v in first.values())) / len(rows):+.1f} pp [{out[125]:+.1f}; {out[4875]:+.1f}]"
        print(line)


if __name__ == "__main__":
    main()
