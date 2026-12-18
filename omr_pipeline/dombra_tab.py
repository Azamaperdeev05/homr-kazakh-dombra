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

    def to_dict(self) -> dict:
        return {"tuning": self.tuning, "notes": self.notes, "tabbed": self.tabbed, "unplayable": self.unplayable}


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


def add_tablature(root: ET.Element, tuning: str = "quart", max_fret: int = 24) -> TabResult:
    """
    Annotate every playable note of the first part with string/fret; returns stats and text tab.
    tuning="auto" tries fourth and fifth tuning and keeps the one with fewer unplayable notes
    (ties go to the fourth tuning, the more common one in kui books).
    """
    if tuning == "auto":
        best_name, best_res = "", None
        for name in ("quart", "quint"):
            trial = add_tablature(copy.deepcopy(root), tuning=name, max_fret=max_fret)
            if best_res is None or len(trial.unplayable) < len(best_res.unplayable):
                best_name, best_res = name, trial
        return add_tablature(root, tuning=best_name, max_fret=max_fret)
    high, low = parse_tuning(tuning)
    res = TabResult(tuning=tuning)
    part = root.find("part")
    if part is None:
        return res
    divisions = 1
    lines: list[str] = []
    for m in part.findall("measure"):
        div_txt = m.findtext("attributes/divisions")
        if div_txt:
            divisions = int(div_txt)
        s1, s2 = [], []
        for _, notes in _onset_groups(m, divisions):
            midis = [_note_midi(n) for n in notes]
            res.notes += len(notes)
            # Unisons and duplicates collapse to one pitch slot
            uniq = sorted(set(midis), reverse=True)
            slots = assign_strings(uniq[:2], high, low, max_fret)
            by_midi = dict(zip(uniq[:2], slots))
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
