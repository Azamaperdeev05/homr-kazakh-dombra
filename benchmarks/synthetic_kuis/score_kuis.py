#!/usr/bin/env python3
"""
Page-level scoring of predicted MusicXML against the synthetic kui golds (stdlib only).

One lost or extra bar must not spoil the rest of the page, so bars are aligned first (dynamic
programming on shared notes) and compared after that. Reported per page:
  bars_ok     share of gold bars whose notes, onsets and durations are all right (no fix needed)
  note_f1     pitch + onset + duration
  pitch_f1    pitch only, inside the aligned bar
  lost/extra  gold bars with no counterpart, predicted bars with no counterpart
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction as F

SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def read_bars(path: str) -> list[dict]:
    """Bars of the first part; notes of all voices merged as (onset, midi, duration) in quarters."""
    part = ET.parse(path).getroot().find("part")
    div, meter, out = 1, None, []
    for m in part.findall("measure") if part is not None else []:
        t = last = F(0)
        bar = {"notes": Counter(), "grace": Counter(), "dyn": Counter(), "tuplet": 0, "chord": 0, "end": F(0), "printed_meter": None}
        for el in m:
            if el.tag == "attributes":
                div = int(el.findtext("divisions") or div)
                ti = el.find("time")
                if ti is not None and ti.findtext("beats"):
                    meter = (int(ti.findtext("beats")), int(ti.findtext("beat-type")))
                    bar["printed_meter"] = meter
            elif el.tag in ("backup", "forward"):
                d = F(int(el.findtext("duration")), div)
                t += d if el.tag == "forward" else -d
            elif el.tag == "direction":
                for dy in el.iter("dynamics"):
                    bar["dyn"].update(x.tag for x in dy)
            elif el.tag == "note":
                p = el.find("pitch")
                midi = None
                if p is not None:
                    midi = SEMI[p.findtext("step")] + int(float(p.findtext("alter") or 0)) + 12 * (int(p.findtext("octave")) + 1)
                if el.find("grace") is not None:
                    bar["grace"][midi] += 1
                    continue
                d = F(int(el.findtext("duration") or 0), div)
                if el.find("chord") is None:
                    last = t
                    t += d
                else:
                    bar["chord"] += 1
                bar["end"] = max(bar["end"], last + d)
                bar["tuplet"] += el.find("time-modification") is not None
                if midi is not None:
                    bar["notes"][(last, midi, d)] += 1
        bar["meter"] = meter
        bar["fits"] = meter is not None and bar["end"] == F(4 * meter[0], meter[1])
        out.append(bar)
    return out


def _hit(a: Counter, b: Counter) -> int:
    return sum((a & b).values())


def _pitches(b: dict) -> Counter:
    c: Counter = Counter()
    for (_, midi, _), n in b["notes"].items():
        c[midi] += n
    return c


def align(gold: list[dict], pred: list[dict]) -> list[tuple[int | None, int | None]]:
    n, m = len(gold), len(pred)
    gp, pp = [_pitches(b) for b in gold], [_pitches(b) for b in pred]

    def sim(i: int, j: int) -> float:
        size = max(1, sum(gp[i].values()) + sum(pp[j].values()))
        return (2 * _hit(gold[i]["notes"], pred[j]["notes"]) + _hit(gp[i], pp[j])) / size - 0.15

    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best[i][j] = max(best[i - 1][j - 1] + sim(i - 1, j - 1), best[i - 1][j], best[i][j - 1])
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i or j:
        if i and j and abs(best[i][j] - best[i - 1][j - 1] - sim(i - 1, j - 1)) < 1e-9:
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif i and best[i][j] == best[i - 1][j]:
            i -= 1
            pairs.append((i, None))
        else:
            j -= 1
            pairs.append((None, j))
    return pairs[::-1]


def f1(tp: int, g: int, p: int) -> float:
    return 100.0 * 2 * tp / (g + p) if g + p else 100.0


def score(gold_path: str, pred_path: str | None) -> dict:
    gold = read_bars(gold_path)
    pred = read_bars(pred_path) if pred_path else []
    r = Counter()
    bad = []
    for gi, pi in align(gold, pred):
        g, p = (gold[gi] if gi is not None else None), (pred[pi] if pi is not None else None)
        r["lost"] += p is None
        r["extra"] += g is None
        if g:
            r["bars"] += 1
            r["g_notes"] += sum(g["notes"].values())
            r["g_grace"] += sum(g["grace"].values())
            r["g_dyn"] += sum(g["dyn"].values())
        if p:
            r["p_notes"] += sum(p["notes"].values())
            r["p_grace"] += sum(p["grace"].values())
            r["p_dyn"] += sum(p["dyn"].values())
            r["fits"] += p["fits"]
            r["p_bars"] += 1
        if g and p:
            r["note_tp"] += _hit(g["notes"], p["notes"])
            r["pitch_tp"] += _hit(_pitches(g), _pitches(p))
            r["grace_tp"] += _hit(g["grace"], p["grace"])
            r["dyn_tp"] += _hit(g["dyn"], p["dyn"])
            r["meter_ok"] += g["meter"] == p["meter"]
            ok = g["notes"] == p["notes"]
            r["bars_ok"] += ok
            if g["tuplet"]:
                r["tuplet_bars"] += 1
                r["tuplet_ok"] += ok
            if not ok:
                bad.append(gi + 1)
        elif g:
            bad.append(gi + 1)
            r["tuplet_bars"] += bool(g["tuplet"])
    return dict(r, bad_bars=bad)


def summarize(rows: list[dict]) -> dict:
    t: Counter = Counter()
    for r in rows:
        t.update({k: v for k, v in r.items() if isinstance(v, int)})
    return {
        "bars": t["bars"],
        "bars_ok_pct": round(100 * t["bars_ok"] / max(1, t["bars"]), 1),
        "bars_to_fix": t["bars"] - t["bars_ok"],
        "note_f1": round(f1(t["note_tp"], t["g_notes"], t["p_notes"]), 2),
        "pitch_f1": round(f1(t["pitch_tp"], t["g_notes"], t["p_notes"]), 2),
        "lost_bars": t["lost"],
        "extra_bars": t["extra"],
        "meter_ok_pct": round(100 * t["meter_ok"] / max(1, t["bars"]), 1),
        "tuplet_bars_ok_pct": round(100 * t["tuplet_ok"] / max(1, t["tuplet_bars"]), 1),
        "grace_f1": round(f1(t["grace_tp"], t["g_grace"], t["p_grace"]), 1),
        "dyn_f1": round(f1(t["dyn_tp"], t["g_dyn"], t["p_dyn"]), 1),
        "beat_exact_pct": round(100 * t["fits"] / max(1, t["p_bars"]), 1),
    }
