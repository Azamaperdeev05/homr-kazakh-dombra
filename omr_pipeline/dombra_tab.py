#!/usr/bin/env python3
"""
Dombra tablature from MusicXML: string and fret for every note.

Dombra notation is written in treble clef with the open strings at D4 and G4 (fourth tuning,
"кварта") or D4 and A4 (fifth tuning, "квинта"). Frets are counted in semitones above the open
string, as on the chromatic academic dombra. String 1 is the higher string, string 2 the lower one,
matching MusicXML's <string> numbering.

Simultaneous notes (chords and notes of other voices at the same onset) are assigned together:
two notes go on two strings, the higher note on string 1. A note that no string can reach, or a
third simultaneous note, is reported as unplayable and left without tab marks.

Outputs:
  - the MusicXML with <technical><string/><fret/></technical> on every playable note
  - an optional plain-text tab, one block per measure

Usage:
  python3 omr_pipeline/dombra_tab.py in.musicxml out.musicxml --tuning quart --text out_tab.txt
"""

from __future__ import annotations

import argparse
import copy
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from fractions import Fraction

STEP_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
TUNINGS = {
    "quart": ("G4", "D4"),  # string 1 (high), string 2 (low)
    "quint": ("A4", "D4"),
}


def pitch_to_midi(step: str, octave: int, alter: float = 0.0) -> int:
    return 12 * (octave + 1) + STEP_SEMITONES[step] + int(round(alter))


def name_to_midi(name: str) -> int:
    """'G4', 'F#4', 'Bb3' -> MIDI number."""
    step, rest = name[0].upper(), name[1:]
    alter = 0
    while rest and rest[0] in "#b":
        alter += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    return pitch_to_midi(step, int(rest), alter)


def parse_tuning(spec: str) -> tuple[int, int]:
    """'quart', 'quint' or 'HIGH,LOW' such as 'G4,D4' -> (high_midi, low_midi)."""
    names = TUNINGS.get(spec) or tuple(x.strip() for x in spec.split(","))
    if len(names) != 2:
        raise ValueError(f"tuning must be quart, quint or HIGH,LOW, got {spec!r}")
    high, low = (name_to_midi(n) for n in names)
    if high < low:
        high, low = low, high
    return high, low


@dataclass
class TabResult:
    notes: int = 0
    tabbed: int = 0
    unplayable: list[dict] = field(default_factory=list)
    text: str = ""
    tuning: str = ""
    total_movement: int = 0
    large_shifts: int = 0
    max_jump: int = 0
    max_stretch: int = 0
    total_cost: float = 0.0

    def to_dict(self) -> dict:
        return {
            "tuning": self.tuning,
            "notes": self.notes,
            "tabbed": self.tabbed,
            "unplayable": self.unplayable,
            "totalMovement": self.total_movement,
            "largeShifts": self.large_shifts,
            "maxJump": self.max_jump,
            "maxStretch": self.max_stretch,
        }


def _note_midi(n: ET.Element) -> int | None:
    p = n.find("pitch")
    if p is None:
        return None
    return pitch_to_midi(p.findtext("step"), int(p.findtext("octave")), float(p.findtext("alter") or 0))


def _onset_groups(measure: ET.Element, divisions: int) -> list[tuple[Fraction, list[ET.Element]]]:
    """Group pitched notes by onset across voices (backup/forward aware)."""
    cursor = Fraction(0)
    last_onset = Fraction(0)
    groups: dict[Fraction, list[ET.Element]] = {}
    for el in measure:
        if el.tag == "backup":
            cursor -= Fraction(int(el.findtext("duration") or 0), divisions)
        elif el.tag == "forward":
            cursor += Fraction(int(el.findtext("duration") or 0), divisions)
        elif el.tag == "note":
            is_chord = el.find("chord") is not None
            onset = last_onset if is_chord else cursor
            if el.find("pitch") is not None:
                groups.setdefault(onset, []).append(el)
            if not is_chord:
                last_onset = cursor
                if el.find("grace") is None:
                    cursor += Fraction(int(el.findtext("duration") or 0), divisions)
    return sorted(groups.items(), key=lambda kv: kv[0])


def _fret(midi: int, open_midi: int, max_fret: int) -> int | None:
    f = midi - open_midi
    return f if 0 <= f <= max_fret else None


def assign_strings(midis: list[int], high: int, low: int, max_fret: int) -> list[tuple[int, int] | None]:
    """
    (string, fret) per note in `midis` (same order), None if unplayable.
    One note: open string if it is one, else the high string when reachable (melody string), else low.
    Two distinct notes: higher on string 1, lower on string 2. Unisons may share pitch on both strings.
    """
    if len(midis) == 1:
        m = midis[0]
        if m == low:
            return [(2, 0)]
        f1 = _fret(m, high, max_fret)
        if f1 is not None:
            return [(1, f1)]
        f2 = _fret(m, low, max_fret)
        return [(2, f2)] if f2 is not None else [None]

    out: list[tuple[int, int] | None] = [None] * len(midis)
    order = sorted(range(len(midis)), key=lambda i: midis[i], reverse=True)
    hi_i, lo_i = order[0], order[1]
    f1, f2 = _fret(midis[hi_i], high, max_fret), _fret(midis[lo_i], low, max_fret)
    if f1 is not None and f2 is not None:
        out[hi_i], out[lo_i] = (1, f1), (2, f2)
    else:
        # Try the crossed assignment (rare: both notes low on the neck)
        f1x, f2x = _fret(midis[lo_i], high, max_fret), _fret(midis[hi_i], low, max_fret)
        if f1x is not None and f2x is not None:
            out[lo_i], out[hi_i] = (1, f1x), (2, f2x)
        else:
            if f1 is not None:
                out[hi_i] = (1, f1)
            if f2 is not None:
                out[lo_i] = (2, f2)
    return out


def _candidate_assignments(
    uniq_midis: list[int],
    high: int,
    low: int,
    max_fret: int,
) -> list[tuple[list[tuple[int, int] | None], bool]]:
    """
    Generate feasible (slots, is_crossed) candidates for an onset's unique pitches (descending, <=2).
    """
    if not uniq_midis:
        return [([], False)]

    if len(uniq_midis) == 1:
        m = uniq_midis[0]
        cands: list[tuple[list[tuple[int, int] | None], bool]] = []
        f1 = _fret(m, high, max_fret)
        f2 = _fret(m, low, max_fret)
        if f1 is not None:
            cands.append(([(1, f1)], False))
        if f2 is not None:
            cands.append(([(2, f2)], False))
        return cands if cands else [([None], False)]

    hi_m, lo_m = uniq_midis[0], uniq_midis[1]
    cands = []
    f1, f2 = _fret(hi_m, high, max_fret), _fret(lo_m, low, max_fret)
    if f1 is not None and f2 is not None:
        cands.append(([(1, f1), (2, f2)], False))

    f1x, f2x = _fret(lo_m, high, max_fret), _fret(hi_m, low, max_fret)
    if f1x is not None and f2x is not None:
        # Crossed voicing is comfortable whenever one string is open or stretch <= 5 frets
        if f1x == 0 or f2x == 0 or abs(f2x - f1x) <= 5:
            cands.append(([(2, f2x), (1, f1x)], True))

    if cands:
        return cands

    # Partial fallback if only one of the two pitches is reachable
    partial: list[tuple[int, int] | None] = [
        (1, f1) if f1 is not None else None,
        (2, f2) if f2 is not None else None,
    ]
    return [(partial, False)]


def _onset_anchor_pos(slots: list[tuple[int, int] | None]) -> int | None:
    frets = [s[1] for s in slots if s is not None and s[1] > 0]
    if not frets:
        return None
    return int(round(sum(frets) / len(frets)))


def _candidate_cost(slots: list[tuple[int, int] | None], is_crossed: bool) -> float:
    frets = [s[1] for s in slots if s is not None and s[1] > 0]
    cost = 0.0
    if len(frets) == 2:
        stretch = abs(frets[0] - frets[1])
        comfort = 3 if min(frets) <= 5 else 4
        cost += 0.25 * stretch
        if stretch > comfort:
            cost += 3.0 * float((stretch - comfort) ** 2)
    if frets:
        hi_f = max(frets)
        # Cost reflects neck height (max fret) plus per-finger fretting effort (rewards open strings)
        cost += 0.15 * hi_f + 0.20 * max(0, hi_f - 12) + 0.35 * len(frets)
    if len(slots) == 1 and slots[0] is not None and slots[0][0] == 2 and slots[0][1] > 0:
        cost += 0.45
    if is_crossed:
        cost += 0.60
    return cost


def optimize_tablature_sequence(
    onset_midis: list[list[int]],
    high: int,
    low: int,
    max_fret: int = 24,
) -> tuple[list[list[tuple[int, int] | None]], float]:
    """
    Viterbi dynamic-programming optimizer choosing (string, fret) across all onsets to
    minimize left-hand position shifts, awkward finger stretches, and unnecessary string crossings.
    Open strings (fret == 0) preserve the previous left-hand position with zero shift penalty.
    """
    if not onset_midis:
        return [], 0.0

    all_cands = [_candidate_assignments(m, high, low, max_fret) for m in onset_midis]
    # dp maps current hand position (None or 1..max_fret) -> min cumulative cost
    dp: dict[int | None, float] = {None: 0.0}
    back: list[dict[int | None, tuple[int | None, int]]] = []

    for cands in all_cands:
        next_dp: dict[int | None, float] = {}
        step_back: dict[int | None, tuple[int | None, int]] = {}
        for cand_idx, (slots, is_crossed) in enumerate(cands):
            anchor = _onset_anchor_pos(slots)
            emit = _candidate_cost(slots, is_crossed)
            for prev_pos, prev_cost in dp.items():
                if anchor is None:
                    next_pos = prev_pos
                    shift = 0.0
                else:
                    next_pos = anchor
                    if prev_pos is None:
                        shift = 0.0
                    else:
                        dist = abs(next_pos - prev_pos)
                        shift = float(dist) + 0.5 * float(max(0, dist - 3))
                total = prev_cost + shift + emit
                if next_pos not in next_dp or total < next_dp[next_pos]:
                    next_dp[next_pos] = total
                    step_back[next_pos] = (prev_pos, cand_idx)
        dp = next_dp
        back.append(step_back)

    best_pos = min(dp, key=lambda p: dp[p])
    best_cost = dp[best_pos]

    chosen: list[list[tuple[int, int] | None]] = []
    cur_pos = best_pos
    for t in range(len(all_cands) - 1, -1, -1):
        prev_pos, cand_idx = back[t][cur_pos]
        chosen.append(all_cands[t][cand_idx][0])
        cur_pos = prev_pos
    chosen.reverse()
    return chosen, best_cost


def _set_technical(note: ET.Element, string: int, fret: int) -> None:
    notations = note.find("notations")
    if notations is None:
        notations = ET.SubElement(note, "notations")
    technical = notations.find("technical")
    if technical is None:
        technical = ET.SubElement(notations, "technical")
    for tag in ("string", "fret"):
        for old in technical.findall(tag):
            technical.remove(old)
    ET.SubElement(technical, "string").text = str(string)
    ET.SubElement(technical, "fret").text = str(fret)


def add_tablature(
    root: ET.Element,
    tuning: str = "quart",
    max_fret: int = 24,
    optimize: bool = True,
) -> TabResult:
    """
    Annotate every playable note of the first part with string/fret; returns stats and text tab.
    When `optimize=True` (default), uses Viterbi dynamic programming across the full piece to
    minimize left-hand neck movement and simultaneous finger stretch.
    tuning="auto" tries fourth and fifth tuning and keeps the one with fewer unplayable notes
    (ties prefer fourth tuning unless fifth tuning cuts total ergonomic cost by >= 15%).
    """
    if tuning == "auto":
        trials = {
            name: add_tablature(copy.deepcopy(root), tuning=name, max_fret=max_fret, optimize=optimize)
            for name in ("quart", "quint")
        }
        q_res, k_res = trials["quart"], trials["quint"]
        if len(k_res.unplayable) < len(q_res.unplayable):
            best_name = "quint"
        elif len(q_res.unplayable) < len(k_res.unplayable):
            best_name = "quart"
        elif optimize and k_res.total_cost < q_res.total_cost * 0.85:
            best_name = "quint"
        else:
            best_name = "quart"
        return add_tablature(root, tuning=best_name, max_fret=max_fret, optimize=optimize)

    high, low = parse_tuning(tuning)
    res = TabResult(tuning=tuning)
    part = root.find("part")
    if part is None:
        return res

    # Pass 1: collect all onset groups across every measure
    divisions = 1
    measure_onsets: list[tuple[ET.Element, list[tuple[list[ET.Element], list[int], list[int]]]]] = []
    flat_uniqs: list[list[int]] = []
    for m in part.findall("measure"):
        div_txt = m.findtext("attributes/divisions")
        if div_txt:
            divisions = int(div_txt)
        m_items = []
        for _, notes in _onset_groups(m, divisions):
            midis = [_note_midi(n) for n in notes]
            uniq = sorted(set(midis), reverse=True)[:2]
            m_items.append((notes, midis, uniq))
            flat_uniqs.append(uniq)
        measure_onsets.append((m, m_items))

    # Pass 2: assign (string, fret) via Viterbi DP or per-onset greedy baseline
    if optimize:
        flat_slots, total_cost = optimize_tablature_sequence(flat_uniqs, high, low, max_fret)
        res.total_cost = round(total_cost, 3)
    else:
        flat_slots = [assign_strings(u, high, low, max_fret) for u in flat_uniqs]
        # Compute identical ergonomic objective on the greedy path for fair comparison
        g_cost = 0.0
        g_prev: int | None = None
        for slots in flat_slots:
            crossed = len(slots) == 2 and slots[0] is not None and slots[0][0] == 2
            g_cost += _candidate_cost(slots, crossed)
            anchor = _onset_anchor_pos(slots)
            if anchor is not None:
                if g_prev is not None:
                    d = abs(anchor - g_prev)
                    g_cost += float(d) + 0.5 * float(max(0, d - 3))
                g_prev = anchor
        res.total_cost = round(g_cost, 3)

    # Pass 3: write MusicXML tags, compute ergonomic metrics, and format plain-text tab
    prev_pos: int | None = None
    flat_idx = 0
    lines: list[str] = []
    for m, m_items in measure_onsets:
        s1, s2 = [], []
        for notes, midis, uniq in m_items:
            slots = flat_slots[flat_idx]
            flat_idx += 1
            res.notes += len(notes)

            frets = [s[1] for s in slots if s is not None and s[1] > 0]
            if len(frets) == 2:
                res.max_stretch = max(res.max_stretch, abs(frets[0] - frets[1]))
            pos = _onset_anchor_pos(slots)
            if pos is not None:
                if prev_pos is not None:
                    d = abs(pos - prev_pos)
                    res.total_movement += d
                    if d > 3:
                        res.large_shifts += 1
                    if d > res.max_jump:
                        res.max_jump = d
                prev_pos = pos

            by_midi = dict(zip(uniq, slots))
            col1, col2 = "-", "-"
            for n, mid in zip(notes, midis):
                slot = by_midi.get(mid)
                if slot is None:
                    res.unplayable.append({"measure": m.get("number"), "midi": mid})
                    continue
                _set_technical(n, *slot)
                res.tabbed += 1
                if slot[0] == 1:
                    col1 = str(slot[1])
                else:
                    col2 = str(slot[1])
            w = max(len(col1), len(col2))
            s1.append(col1.rjust(w, "-"))
            s2.append(col2.rjust(w, "-"))
        lines.append(f"Т.{m.get('number')}")
        lines.append("1|-" + "-".join(s1) + "-|")
        lines.append("2|-" + "-".join(s2) + "-|")
        lines.append("")
    res.text = "\n".join(lines)
    return res


def tab_musicxml_file(src: str, dst: str, tuning: str = "auto", max_fret: int = 24, text_out: str | None = None) -> TabResult:
    tree = ET.parse(src)
    res = add_tablature(tree.getroot(), tuning=tuning, max_fret=max_fret)
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    if text_out:
        with open(text_out, "w", encoding="utf-8") as f:
            f.write(f"# Домбыра табулатурасы ({res.tuning}); 1 = жоғары ішек, 2 = төмен ішек, сан = перне\n\n{res.text}")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Add dombra string/fret tablature to MusicXML")
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--tuning", default="auto", help="auto, quart (D4-G4), quint (D4-A4) or HIGH,LOW such as A4,D4")
    parser.add_argument("--max-fret", type=int, default=24)
    parser.add_argument("--text", default=None, help="Also write a plain-text tab here")
    args = parser.parse_args()
    res = tab_musicxml_file(args.src, args.dst, args.tuning, args.max_fret, args.text)
    print(json.dumps(res.to_dict(), ensure_ascii=False))


if __name__ == "__main__":
    main()
