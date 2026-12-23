#!/usr/bin/env python3
"""
Note Atlas v2: complete, 100%-exact-label MusicXML generator and real-book-proportioned
multi-engraver renderer for `mula` (v17+).

Covers every musical symbol supported by `homr`'s vocabulary plus authentic Kazakh dombra
notation across four balanced modes:
  - dombra_atlas   (45%): two-voice double stops, drones, tight 2nds, parallel 3rds,
                          frequent meter changes, triplets/sextuplets, grace notes,
                          rests, dynamics, slurs, repeats/voltas
  - symbol_atlas   (30%): balanced encyclopedia of all durations (whole..64th), single &
                          double dots, rests + multirests, valid tuplets (3:2, 5:4, 6:4, 7:4),
                          all accidentals (#, b, N, ##, bb), all articulations & ornaments
                          (staccato, staccatissimo, tenuto, accent, strong-accent, fermata,
                          trill, mordent, turn, tremolo, arpeggiate), barlines/repeats/voltas,
                          dynamics (ppp..fff, sfz, fp), slurs, ties, 8va/8vb shifts
  - clefs_atlas    (15%): G2, F4 (bass), C3 (alto), C4 (tenor), G2_8vb, G2_8va with
                          staff-appropriate pitch ranges & key signatures (-5..+5)
  - dense_complex  (10%): 5-7 bar dense Soviet-print systems, dense 16th triplets,
                          alternating 2-voice rests, tight seconds, grace chains, mid-line
                          meter & key changes

Every generated MusicXML is verified against `homr`'s exact MusicXML -> token parser rules
(exact integer durations with DIV=1680, explicit <tuplet start/stop>, valid kern durations,
and staff-safe ledger limits).
"""

from __future__ import annotations

import glob
import json
import os
import random
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from fractions import Fraction as F

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import generate_synthetic_dombra as gen

# lcm(16, 3, 5, 7) = 1680: exact integer divisions for whole..64th + 3:2, 5:4, 6:4, 7:4 tuplets
# Wait: dotted 32nd = 1/8 * 3/2 = 3/16 (int with 1680); double-dotted 16th = 1/4 * 7/4 = 7/16 (int);
# 64th = 1/16 (int = 105). All valid homr kern durations are exact integers!
DIV = 1680

TYPES: dict[F, str] = {
    F(4): "whole",
    F(2): "half",
    F(1): "quarter",
    F(1, 2): "eighth",
    F(1, 4): "16th",
    F(1, 8): "32nd",
    F(1, 16): "64th",
}

BEAMS_COUNT = {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4}

# Full circle-of-fifths key alterations (-5..+5)
KEY_ALTERS_FULL: dict[int, dict[str, int]] = {
    -5: {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1},
    -4: {"B": -1, "E": -1, "A": -1, "D": -1},
    -3: {"B": -1, "E": -1, "A": -1},
    -2: {"B": -1, "E": -1},
    -1: {"B": -1},
    0: {},
    1: {"F": 1},
    2: {"F": 1, "C": 1},
    3: {"F": 1, "C": 1, "G": 1},
    4: {"F": 1, "C": 1, "G": 1, "D": 1},
    5: {"F": 1, "C": 1, "G": 1, "D": 1, "A": 1},
}

STEPS = "CDEFGAB"

# Valid homr tuplets: (base_quarters, actual_notes, normal_notes)
# Checked against homr.transformer.vocabulary:
#   half 3:2 -> kern 3; quarter 3:2 -> 6, 5:4 -> 5, 7:4 -> 7;
#   eighth 3:2 -> 12, 5:4 -> 10, 6:4 -> 12;
#   16th 3:2 -> 24, 5:4 -> 20, 6:4 -> 24, 7:4 -> 28;
#   32nd 3:2 -> 48, 5:4 -> 40, 7:4 -> 56.
VALID_TUPLETS: list[tuple[F, int, int]] = [
    (F(1), 3, 2),       # quarter triplet (total = 2 quarters)
    (F(1, 2), 3, 2),    # eighth triplet (total = 1 quarter)
    (F(1, 2), 3, 2),    # weighted higher (most common in dombra)
    (F(1, 4), 3, 2),    # 16th triplet (total = 1/2 quarter)
    (F(1, 4), 3, 2),    # weighted higher
    (F(1, 4), 6, 4),    # 16th sextuplet (total = 1 quarter)
    (F(1, 2), 5, 4),    # eighth quintuplet (total = 2 quarters)
    (F(1, 4), 5, 4),    # 16th quintuplet (total = 1 quarter)
    (F(1, 4), 7, 4),    # 16th septuplet (total = 1 quarter)
    (F(1, 8), 3, 2),    # 32nd triplet (total = 1/4 quarter)
    (F(1, 8), 5, 4),    # 32nd quintuplet (total = 1/2 quarter)
    (F(1, 8), 7, 4),    # 32nd septuplet (total = 1/2 quarter)
    (F(1), 5, 4),       # quarter quintuplet (total = 4 quarters)
]

DOMBRA_TUPLETS: list[tuple[F, int, int]] = [
    (F(1, 2), 3, 2),
    (F(1, 2), 3, 2),
    (F(1, 4), 3, 2),
    (F(1, 4), 3, 2),
    (F(1, 4), 6, 4),
    (F(1), 3, 2),
]

# Clef specifications: (sign, line, octave_change, written_rank_min, written_rank_max, stem_mid_rank)
# Written rank is diatonic index (C4 = 28, F5 = 38). Sounding pitch = written + 7 * octave_change.
CLEF_SPECS: dict[str, tuple[str, int, int, int, int, int]] = {
    "G2": ("G", 2, 0, 26, 44, 34),       # A3..F6 (<=3 ledger lines)
    "F4": ("F", 4, 0, 14, 31, 22),       # A2..F4
    "C3": ("C", 3, 0, 20, 37, 28),       # G3..E5
    "C4": ("C", 4, 0, 18, 35, 26),       # E3..C5
    "G2_8vb": ("G", 2, -1, 26, 43, 34),  # written A3..E6, sounding A2..E5
    "G2_8va": ("G", 2, 1, 27, 43, 34),   # written B3..E6, sounding B4..E7
}

ALL_METERS: list[tuple[int, int]] = [
    (2, 4), (3, 4), (4, 4), (5, 4), (6, 4),
    (3, 8), (4, 8), (5, 8), (6, 8), (7, 8), (8, 8), (9, 8), (10, 8), (12, 8),
    (2, 2), (3, 2), (5, 16), (7, 16),
]

DOMBRA_METERS: list[tuple[int, int]] = [
    (2, 4), (2, 4), (3, 4), (4, 4), (5, 4),
    (3, 8), (4, 8), (5, 8), (5, 8), (6, 8), (7, 8), (8, 8), (9, 8),
]

# Articulations & ornaments mapped cleanly by homr/music_xml/mapping.py
ARTICULATION_TAGS = [
    ("articulations", "staccato"),
    ("articulations", "staccatissimo"),
    ("articulations", "tenuto"),
    ("articulations", "accent"),
    ("articulations", "strong-accent"),
    ("", "fermata"),
    ("ornaments", "trill-mark"),
    ("ornaments", "mordent"),
    ("ornaments", "inverted-turn"),
    ("ornaments", "tremolo"),
    ("", "arpeggiate"),
]

DYNAMICS_LIST = ["ppp", "pp", "p", "mp", "mf", "f", "ff", "fff", "sfz", "fp"]

ACCIDENTAL_NAME = {
    2: "double-sharp",
    1: "sharp",
    0: "natural",
    -1: "flat",
    -2: "flat-flat",
}

# Tighter real-book line widths (staff spaces) matching real Kazakh books (median staff_h/H ~ 33%)
REAL_BOOK_LINE_WIDTHS = (76, 86, 96, 108, 122, 138)
MSCORE_FONTS_V2 = (
    "Finale Maestro",
    "Finale Maestro",
    "Leland",
    "Leland",
    "Emmentaler",
    "Bravura",
    "Gonville",
    "Petaluma",
    "MuseJazz",
)
VEROVIO_FONTS_V2 = ("Leipzig", "Bravura", "Leland", "Petaluma", "Gootville")


class _Even:
    """Balanced deck drawer so rare symbols appear uniformly."""

    def __init__(self, values: list, rng: random.Random):
        self.values = list(values)
        self.rng = rng
        self.left: list = []

    def draw(self):
        if not self.left:
            self.left = self.values[:]
            self.rng.shuffle(self.left)
        return self.left.pop()


def _ensure_notations(note: ET.Element) -> ET.Element:
    nt = note.find("notations")
    if nt is None:
        nt = ET.SubElement(note, "notations")
    return nt


def _add_articulation(note: ET.Element, container: str, tag: str) -> None:
    if note.find("rest") is not None or note.find("grace") is not None:
        return
    # Skip arpeggiate on non-chord notes (only meaningful on chords, handled by caller)
    nt = _ensure_notations(note)
    if container == "":
        ET.SubElement(nt, tag)
    else:
        sub = nt.find(container)
        if sub is None:
            sub = ET.SubElement(nt, container)
        el = ET.SubElement(sub, tag)
        if tag == "tremolo":
            el.set("type", "single")
            el.text = "3"


def _make_note_el(
    written_rank: int | None,
    length: F,
    base: F,
    dots: int,
    voice: int,
    stem: str,
    accidental: int | None,
    fifths: int,
    octave_change: int = 0,
    chord: bool = False,
    tuplet: tuple[int, int] | None = None,
    grace: bool = False,
) -> ET.Element:
    n = ET.Element("note")
    if grace:
        ET.SubElement(n, "grace", {"slash": "yes"})
    if chord:
        ET.SubElement(n, "chord")
    if written_rank is None:
        ET.SubElement(n, "rest")
    else:
        sounding_rank = written_rank + 7 * octave_change
        step = STEPS[sounding_rank % 7]
        p = ET.SubElement(n, "pitch")
        ET.SubElement(p, "step").text = step
        alter = accidental if accidental is not None else KEY_ALTERS_FULL.get(fifths, {}).get(step, 0)
        if alter:
            ET.SubElement(p, "alter").text = str(alter)
        ET.SubElement(p, "octave").text = str(sounding_rank // 7)
    if not grace:
        d = length * DIV
        if d.denominator != 1:
            raise ValueError(f"Non-integer duration {length} * {DIV} = {d}")
        ET.SubElement(n, "duration").text = str(d.numerator)
    ET.SubElement(n, "voice").text = str(voice)
    ET.SubElement(n, "type").text = TYPES[base]
    for _ in range(dots):
        ET.SubElement(n, "dot")
    if written_rank is not None and accidental is not None:
        ET.SubElement(n, "accidental").text = ACCIDENTAL_NAME[accidental]
    if tuplet:
        tm = ET.SubElement(n, "time-modification")
        ET.SubElement(tm, "actual-notes").text = str(tuplet[0])
        ET.SubElement(tm, "normal-notes").text = str(tuplet[1])
    if written_rank is not None:
        ET.SubElement(n, "stem").text = stem
    return n


def _make_dynamics_el(mark: str, placement: str = "below") -> ET.Element:
    d = ET.Element("direction", {"placement": placement})
    dt = ET.SubElement(d, "direction-type")
    dyn = ET.SubElement(dt, "dynamics")
    ET.SubElement(dyn, mark)
    return d


def _make_barline(location: str, style: str | None = None, repeat: str | None = None,
                  ending: tuple[str, str] | None = None) -> ET.Element:
    bl = ET.Element("barline", {"location": location})
    if style:
        ET.SubElement(bl, "bar-style").text = style
    if ending:
        num, etype = ending
        ET.SubElement(bl, "ending", {"number": num, "type": etype})
    if repeat:
        ET.SubElement(bl, "repeat", {"direction": repeat})
    return bl


def _apply_beams(notes: list[ET.Element], rng: random.Random, prob: float = 0.85) -> None:
    """Apply proper multi-level beaming within beat boundaries (no beams over rests or chords)."""
    t = F(0)
    run: list[ET.Element] = []

    def close() -> None:
        if len(run) > 1 and rng.random() < prob:
            # Primary beam (number=1) across the run; secondary beams when adjacent notes share level
            levels = [BEAMS_COUNT.get(n.findtext("type") or "", 0) for n in run]
            for i, n in enumerate(run):
                lvl = levels[i]
                if lvl < 1:
                    continue
                b1 = ET.Element("beam", {"number": "1"})
                b1.text = "begin" if i == 0 else ("end" if i == len(run) - 1 else "continue")
                n.append(b1)
                for lv in range(2, lvl + 1):
                    prev_ok = i > 0 and levels[i - 1] >= lv
                    next_ok = i + 1 < len(run) and levels[i + 1] >= lv
                    b = ET.Element("beam", {"number": str(lv)})
                    if prev_ok and next_ok:
                        b.text = "continue"
                    elif next_ok:
                        b.text = "begin"
                    elif prev_ok:
                        b.text = "end"
                    else:
                        b.text = "forward hook" if i == 0 else "backward hook"
                    n.append(b)
        run.clear()

    for n in notes:
        if n.find("chord") is not None or n.find("grace") is not None:
            continue
        ntype = n.findtext("type") or ""
        is_rest = n.find("rest") is not None
        d = F(int(n.findtext("duration") or 0), DIV)
        # Break beam at integer quarter boundaries unless continuing a tuplet
        in_tuplet = n.find("time-modification") is not None
        at_beat = (t.denominator == 1) and not in_tuplet
        if is_rest or ntype not in BEAMS_COUNT or (at_beat and run):
            close()
        if not is_rest and ntype in BEAMS_COUNT:
            run.append(n)
        t += d
        # Close after a tuplet stop so adjacent groups stay cleanly separated
        if any(tp.get("type") == "stop" for tp in n.findall("notations/tuplet")):
            close()
    close()


class AtlasV2:
    """
    Balanced Note Atlas v2 generator covering all `homr` symbols + Kazakh dombra idioms.
    """

    def __init__(self, rng: random.Random, real_measure_pool: dict | None = None):
        self.rng = rng
        self.real_pool = real_measure_pool or {}

        # Balanced decks across all musical dimensions
        # Durations: whole..64th with single/double dots (all valid exact durations in homr)
        dur_choices = [
            (F(4), 0), (F(2), 0), (F(2), 1), (F(2), 2),
            (F(1), 0), (F(1), 0), (F(1), 1), (F(1), 2),
            (F(1, 2), 0), (F(1, 2), 0), (F(1, 2), 1), (F(1, 2), 2),
            (F(1, 4), 0), (F(1, 4), 0), (F(1, 4), 1),
            (F(1, 8), 0), (F(1, 8), 1),
            (F(1, 16), 0),  # 64th notes!
        ]
        self.symbol_values = _Even(dur_choices, rng)
        self.dombra_values = _Even([
            (F(2), 0), (F(1), 0), (F(1), 0), (F(1), 1),
            (F(1, 2), 0), (F(1, 2), 0), (F(1, 2), 1),
            (F(1, 4), 0), (F(1, 4), 0), (F(1, 4), 1),
            (F(1, 8), 0),
        ], rng)
        self.symbol_tuplets = _Even(VALID_TUPLETS, rng)
        self.dombra_tuplets = _Even(DOMBRA_TUPLETS, rng)
        self.intervals = _Even([0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10], rng)
        self.dombra_intervals = _Even([0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 6, 7, 7], rng)
        self.accidentals = _Even([None] * 14 + [1, 1, -1, -1, 0, 0, 2, -2], rng)
        self.dombra_accidentals = _Even([None] * 18 + [1, -1, 0, 0], rng)
        self.articulations = _Even(ARTICULATION_TAGS, rng)
        self.dynamics = _Even(DYNAMICS_LIST, rng)
        self.all_meters = _Even(ALL_METERS, rng)
        self.dombra_meters = _Even(DOMBRA_METERS, rng)
        self.clefs = _Even(["F4", "F4", "C3", "C4", "G2_8vb", "G2_8va", "G2"], rng)
        self.modes = _Even(
            ["dombra_atlas"] * 6
            + ["kui_idioms"] * 5
            + ["symbol_atlas"] * 5
            + ["clefs_atlas"] * 2
            + ["dense_complex"] * 2,
            rng,
        )

    def _pick_accidental(self, written_rank: int, fifths: int, octave_change: int,
                         used: dict[int, int], allow_double: bool) -> int | None:
        deck = self.accidentals if allow_double else self.dombra_accidentals
        sign = deck.draw()
        sounding_rank = written_rank + 7 * octave_change
        step_name = STEPS[sounding_rank % 7]
        key = KEY_ALTERS_FULL.get(fifths, {}).get(step_name, 0)
        if sign in (1, 2) and step_name in "EB":
            sign = None
        if sign in (-1, -2) and step_name in "CF":
            sign = None
        if written_rank in used and sign is None:
            sign = None if used[written_rank] == key else key
        elif sign is not None and used.get(written_rank, key) == sign:
            sign = None
        if sign is not None:
            used[written_rank] = sign
        return sign

    def _event(
        self,
        base: F,
        dots: int,
        voice: int,
        stem: str,
        fifths: int,
        clef_spec: tuple[str, int, int, int, int, int],
        used: dict[int, int],
        mode: str,
        tuplet: tuple[int, int] | None = None,
        rest_prob: float = 0.14,
        allow_chord: bool = True,
        allow_art: bool = True,
        allow_double_acc: bool = True,
    ) -> list[ET.Element]:
        _, _, oct_chg, r_min, r_max, _ = clef_spec
        length = base * (2 - F(1, 2 ** dots)) * (F(tuplet[1], tuplet[0]) if tuplet else 1)
        if self.rng.random() < rest_prob:
            return [_make_note_el(None, length, base, dots, voice, stem, None, fifths, oct_chg, tuplet=tuplet)]

        # Dombra prefers smooth stepwise / repeated-note melodic motion with steady D4/G4 double stops
        if mode in ("dombra_atlas", "dense_complex"):
            prev = getattr(self, "_last_dombra_rank", None)
            lo_r, hi_r = max(r_min + 3, 31), min(r_max, 41)
            if prev is None or self.rng.random() < 0.22:
                rank = self.rng.randint(lo_r, hi_r)
            else:
                rank = max(lo_r, min(hi_r, prev + self.rng.choice([-2, -1, -1, 0, 0, 0, 1, 1, 2])))
            self._last_dombra_rank = rank
            step = self.dombra_intervals.draw() if allow_chord else 0
            if allow_chord and self.rng.random() < 0.65:
                # Classic open dombra drone string (D4=29 or G4=32) or tight second/third
                drone = self.rng.choice([29, 32, max(29, rank - 2), max(29, rank - 1)])
                ranks = sorted({drone, rank}) if abs(rank - drone) <= 9 else [rank]
            else:
                ranks = [rank] + ([rank - step] if step and rank - step >= r_min else [])
        else:
            rank = self.rng.randint(r_min, r_max)
            step = self.intervals.draw() if allow_chord else 0
            ranks = [rank] + ([rank - step] if step and rank - step >= r_min else [])
            # Occasional 3-note triad in symbol/clefs mode
            if allow_chord and len(ranks) == 2 and self.rng.random() < 0.14 and ranks[0] + 2 <= r_max:
                third = ranks[1] + 2
                if third != ranks[0] and third <= r_max:
                    ranks.append(third)

        ranks = sorted(set(ranks))
        out: list[ET.Element] = []
        for i, r in enumerate(ranks):
            sign = self._pick_accidental(r, fifths, oct_chg, used, allow_double=allow_double_acc)
            out.append(_make_note_el(
                r, length, base, dots, voice, stem, sign, fifths,
                octave_change=oct_chg, chord=i > 0, tuplet=tuplet,
            ))

        # Articulations / ornaments on the first note of voice 1 only (avoids unmapped cross-voice combos like tremolo_trill)
        if allow_art and voice == 1 and out and base >= F(1, 8):
            art_prob = 0.24 if mode == "symbol_atlas" else 0.10
            if self.rng.random() < art_prob:
                container, tag = self.articulations.draw()
                if tag == "arpeggiate":
                    if len(out) >= 2:
                        for n in out:
                            _add_articulation(n, container, tag)
                elif tag == "tremolo":
                    if base >= F(1, 2):  # quarter/half/whole tremolo reads cleanly
                        _add_articulation(out[0], container, tag)
                elif tag in ("trill-mark", "mordent", "inverted-turn", "fermata"):
                    if base >= F(1, 2) and tuplet is None:
                        _add_articulation(out[0], container, tag)
                else:
                    _add_articulation(out[0], container, tag)

        return out

    def _fill_measure_voice(
        self,
        total: F,
        voice: int,
        stem: str,
        fifths: int,
        clef_spec: tuple[str, int, int, int, int, int],
        used: dict[int, int],
        mode: str,
        want_tuplets: bool,
        shortest: F,
        rest_prob: float,
        allow_chord: bool = True,
    ) -> list[ET.Element]:
        out: list[ET.Element] = []
        left = total
        guard = 0
        # Whole-measure rest occasionally in symbol/clefs mode (only in meters whose exact length
        # maps cleanly in homr's `_measure_rest_rhythm`: 4/4, 3/4, 2/4, 3/8, 6/8, 4/8, 2/2)
        if (
            mode in ("symbol_atlas", "clefs_atlas")
            and voice == 1
            and total in (F(4), F(3), F(2), F(3, 2), F(1), F(3, 4), F(1, 2))
            and self.rng.random() < 0.08
        ):
            n = ET.Element("note")
            ET.SubElement(n, "rest", {"measure": "yes"})
            ET.SubElement(n, "duration").text = str(int(total * DIV))
            ET.SubElement(n, "voice").text = "1"
            return [n]

        values_deck = self.symbol_values if mode in ("symbol_atlas", "clefs_atlas") else self.dombra_values
        tuplet_deck = self.symbol_tuplets if mode in ("symbol_atlas", "clefs_atlas") else self.dombra_tuplets

        while left > 0:
            guard += 1
            if want_tuplets and self.rng.random() < (0.45 if mode == "dense_complex" else 0.35):
                base, actual, normal = tuplet_deck.draw()
                group_len = base * normal
                if base >= shortest and group_len <= left and (base * F(normal, actual) * DIV).denominator == 1:
                    for i in range(actual):
                        ev = self._event(
                            base, 0, voice, stem, fifths, clef_spec, used, mode,
                            tuplet=(actual, normal), rest_prob=0.06, allow_chord=allow_chord,
                            allow_art=(mode == "symbol_atlas"),
                            allow_double_acc=(mode == "symbol_atlas"),
                        )
                        if i == 0 or i == actual - 1:
                            nt = _ensure_notations(ev[0])
                            ET.SubElement(nt, "tuplet", {"type": "start" if i == 0 else "stop"})
                        out.extend(ev)
                    left -= group_len
                    continue

            # 64th notes in pairs/quads so beaming & meter fill stay clean
            base, dots = values_deck.draw()
            if base == F(1, 16) and mode == "symbol_atlas" and left >= F(1, 4):
                for _ in range(4):
                    out.extend(self._event(
                        F(1, 16), 0, voice, stem, fifths, clef_spec, used, mode,
                        rest_prob=0.0, allow_chord=False, allow_art=False, allow_double_acc=False,
                    ))
                left -= F(1, 4)
                continue

            length = base * (2 - F(1, 2 ** dots))
            if length > left or base < shortest or (length * DIV).denominator != 1:
                if guard < 60:
                    continue
                base = max(b for b in TYPES if b <= left)
                dots, length = 0, base

            # Optional leading grace note (slashed 8th or 16th)
            if (
                base >= F(1, 2)
                and self.rng.random() < (0.14 if mode in ("dombra_atlas", "dense_complex") else 0.08)
            ):
                _, _, oct_chg, r_min, r_max, _ = clef_spec
                g_rank = self.rng.randint(max(r_min, 29), min(r_max, 42))
                g_type = F(1, 2) if self.rng.random() < 0.75 else F(1, 4)
                out.append(_make_note_el(
                    g_rank, F(0), g_type, 0, voice, "up", None, fifths,
                    octave_change=oct_chg, grace=True,
                ))

            out.extend(self._event(
                base, dots, voice, stem, fifths, clef_spec, used, mode,
                rest_prob=rest_prob, allow_chord=allow_chord,
                allow_double_acc=(mode in ("symbol_atlas", "clefs_atlas")),
            ))
            left -= length

        return out

    def _add_slurs_and_ties(self, notes: list[ET.Element], mode: str) -> None:
        """Add realistic slurs (or ties between identical adjacent pitches) inside a voice."""
        main = [n for n in notes if n.find("chord") is None and n.find("grace") is None and n.find("rest") is None]
        if len(main) < 3:
            return
        prob = 0.25 if mode == "symbol_atlas" else 0.18
        if self.rng.random() > prob:
            return
        i = self.rng.randint(0, len(main) - 3)
        span = self.rng.choice([1, 2])
        j = min(len(main) - 1, i + span)
        a, b = main[i], main[j]
        if a.find("notations/slur") is not None or b.find("notations/slur") is not None:
            return
        # If adjacent and same pitch, use a tie; otherwise a slur
        pa = (a.findtext("pitch/step"), a.findtext("pitch/alter"), a.findtext("pitch/octave"))
        pb = (b.findtext("pitch/step"), b.findtext("pitch/alter"), b.findtext("pitch/octave"))
        if j == i + 1 and pa == pb and pa[0] is not None:
            ET.SubElement(a, "tie", {"type": "start"})
            ET.SubElement(b, "tie", {"type": "stop"})
            ET.SubElement(_ensure_notations(a), "tied", {"type": "start"})
            ET.SubElement(_ensure_notations(b), "tied", {"type": "stop"})
        else:
            ET.SubElement(_ensure_notations(a), "slur", {"type": "start", "number": "1"})
            ET.SubElement(_ensure_notations(b), "slur", {"type": "stop", "number": "1"})

    def _fill_kui_idiom_measure(
        self,
        meter: tuple[int, int],
        fifths: int,
        clef_spec: tuple[str, int, int, int, int, int],
        used: dict[int, int],
    ) -> tuple[list[ET.Element], list[ET.Element]]:
        """
        Authentic Kazakh dombra kui rhythmic & melodic motifs (tökpe & shertpe traditions):
          - Aday/Qurmangazy gallop: [16th + dotted-8th] double stops on high ledger lines
          - Dauletkerey/Qosalqa 5/8 & 3/8 cascades: parallel 3rds, tight 2nds, open D4/G4 drone
          - Dina dense 8th & 16th triplets / sextuplets on steady drone
          - Tattimbet shertpe: alternating upper/lower string with rests, dotted rhythms, grace chains
        Always returns (voice1_notes, voice2_notes) with 100% exact DIV=1680 durations.
        """
        rng = self.rng
        beats, btype = meter
        total = F(4 * beats, btype)
        _, _, oct_chg, r_min, r_max, _ = clef_spec
        drone = rng.choice([29, 32])  # D4 or G4 open string
        top_start = rng.randint(33, 40)

        def _chord_notes(ranks: list[int], length: F, base: F, dots: int, voice: int, stem: str,
                         tuplet: tuple[int, int] | None = None, tuplet_mark: str | None = None,
                         grace_before: bool = False) -> list[ET.Element]:
            out: list[ET.Element] = []
            if grace_before:
                g_rank = min(r_max, max(ranks) + rng.choice([1, 1, 2, -1]))
                out.append(_make_note_el(g_rank, F(0), F(1, 2), 0, voice, "up", None, fifths, oct_chg, grace=True))
            for idx, r in enumerate(sorted(set(ranks))):
                r_c = max(r_min, min(r_max, r))
                sign = self._pick_accidental(r_c, fifths, oct_chg, used, allow_double=False)
                n = _make_note_el(r_c, length, base, dots, voice, stem, sign, fifths, oct_chg, chord=idx > 0, tuplet=tuplet)
                if idx == 0 and tuplet_mark:
                    ET.SubElement(_ensure_notations(n), "tuplet", {"type": tuplet_mark})
                out.append(n)
            return out

        v1: list[ET.Element] = []
        v2: list[ET.Element] = []

        # Pattern 0 (v18): Rapid slashed grace-note chains (4-6 grace notes per bar, like Myn Zhylqy / Kerbez Aqzheleng)
        if btype in (4, 8) and rng.random() < 0.16:
            cur = top_start
            n_steps = beats * 2 if btype == 4 else beats
            n_steps = min(n_steps, 6)
            step_len = F(1, 2)
            for idx in range(n_steps):
                cur = max(32, min(41, cur + rng.choice([-1, 0, 0, 1])))
                use_chord = rng.random() < 0.55
                ranks = [drone, cur] if use_chord else [cur]
                v1.extend(_chord_notes(ranks, step_len, F(1, 2), 0, 1, "up", grace_before=(rng.random() < 0.78)))
            rem = total - step_len * n_steps
            if rem > 0:
                v1.extend(self._fill_measure_voice(rem, 1, "up", fifths, clef_spec, used, "dombra_atlas",
                                                   want_tuplets=False, shortest=F(1, 2), rest_prob=0.1, allow_chord=True))
            return v1, v2

        # Pattern 0b (v18): Dense 16th double-beam runs (like Alym Sazy / Qypyng / Zhanabergen)
        if btype == 4 and beats in (2, 3) and rng.random() < 0.22:
            cur = top_start
            for _ in range(beats):
                if rng.random() < 0.70:
                    for _k in range(4):
                        cur = max(32, min(41, cur + rng.choice([-1, 0, 0, 1])))
                        v1.extend(_chord_notes([drone, cur], F(1, 4), F(1, 4), 0, 1, "up"))
                else:
                    for _k in range(2):
                        cur = max(32, min(41, cur + rng.choice([-1, 0, 1])))
                        v1.extend(_chord_notes([drone, cur], F(1, 2), F(1, 2), 0, 1, "up"))
            return v1, v2

        # Pattern 0c (v18): Two-voice 6/8 shertpe with lower-voice 8th rests (like Myn Zhylqy s04/s07)
        if (beats, btype) == (6, 8) and rng.random() < 0.35:
            cur = top_start
            for idx in range(6):
                cur = max(33, min(41, cur + rng.choice([-1, 0, 0, 1])))
                v1.extend(_chord_notes([cur], F(1, 2), F(1, 2), 0, 1, "up", grace_before=(idx in (1, 4) and rng.random() < 0.35)))
                if idx in (2, 5) or rng.random() < 0.30:
                    v2.append(_make_note_el(None, F(1, 2), F(1, 2), 0, 2, "down", None, fifths, oct_chg))
                else:
                    v2.extend(_chord_notes([drone], F(1, 2), F(1, 2), 0, 2, "down"))
            return v1, v2

        # Pattern 1: Aday / Qurmangazy gallop [16th + dotted-8th] or [dotted-8th + 16th] in x/4
        if btype == 4 and rng.random() < 0.38:
            high_reg = rng.random() < 0.45
            cur = rng.randint(37, 42) if high_reg else rng.randint(33, 38)
            stem = "down" if high_reg else "up"
            reverse_gal = rng.random() < 0.5
            for _ in range(beats):
                cur = max(32, min(42, cur + rng.choice([-1, 0, 0, 1])))
                d_pair = [(F(1, 4), 0), (F(3, 4), 1)] if not reverse_gal else [(F(3, 4), 1), (F(1, 4), 0)]
                b_pair = [F(1, 4), F(1, 2)] if not reverse_gal else [F(1, 2), F(1, 4)]
                for (ln, dt), bs_f in zip(d_pair, b_pair):
                    nxt_r = max(32, min(42, cur + rng.choice([-1, 0, 1])))
                    v1.extend(_chord_notes([drone, nxt_r], ln, bs_f, dt, 1, stem, grace_before=(ln == F(3, 4) and rng.random() < 0.25)))
            return v1, v2

        # Pattern 2: Tattimbet shertpe alternating two-voice rests in x/4
        if btype == 4 and beats <= 4 and rng.random() < 0.28:
            cur = top_start
            for i in range(beats * 2):
                cur = max(33, min(41, cur + rng.choice([-1, 0, 0, 1])))
                if i % 2 == 0:
                    v1.extend(_chord_notes([cur], F(1, 2), F(1, 2), 0, 1, "up", grace_before=(rng.random() < 0.20)))
                    v2.append(_make_note_el(None, F(1, 2), F(1, 2), 0, 2, "down", None, fifths, oct_chg))
                else:
                    v1.append(_make_note_el(None, F(1, 2), F(1, 2), 0, 1, "up", None, fifths, oct_chg))
                    v2.extend(_chord_notes([drone], F(1, 2), F(1, 2), 0, 2, "down"))
            return v1, v2

        # Pattern 3: Dina / tökpe triplet + sextuplet surge in x/4
        if btype == 4 and rng.random() < 0.45:
            cur = top_start
            for _ in range(beats):
                sub = rng.choice(["trip8", "trip16x2", "sext16", "eighths"])
                if sub == "trip8":
                    for k in range(3):
                        cur = max(32, min(41, cur + rng.choice([-1, 0, 1])))
                        tm = "start" if k == 0 else ("stop" if k == 2 else None)
                        v1.extend(_chord_notes([drone, cur], F(1, 3), F(1, 2), 0, 1, "up", tuplet=(3, 2), tuplet_mark=tm))
                elif sub == "sext16":
                    for k in range(6):
                        cur = max(32, min(41, cur + rng.choice([-1, 0, 1])))
                        tm = "start" if k == 0 else ("stop" if k == 5 else None)
                        v1.extend(_chord_notes([drone, cur], F(1, 6), F(1, 4), 0, 1, "up", tuplet=(6, 4), tuplet_mark=tm))
                elif sub == "trip16x2":
                    for _half in range(2):
                        for k in range(3):
                            cur = max(32, min(41, cur + rng.choice([-1, 0, 1])))
                            tm = "start" if k == 0 else ("stop" if k == 2 else None)
                            v1.extend(_chord_notes([drone, cur], F(1, 6), F(1, 4), 0, 1, "up", tuplet=(3, 2), tuplet_mark=tm))
                else:
                    for _ in range(2):
                        cur = max(32, min(41, cur + rng.choice([-1, 0, 0, 1])))
                        v1.extend(_chord_notes([drone, cur], F(1, 2), F(1, 2), 0, 1, "up", grace_before=(rng.random() < 0.22)))
            return v1, v2

        # Pattern 4: Classic 5/8, 3/8, 6/8, 7/8, 8/8 Kazakh tökpe double-stop / tight-second / parallel-3rd ostinato
        if btype == 8:
            style_k = rng.choice(["two_voice_drone", "tight_seconds", "parallel_thirds", "grace_chain", "eight_16_mix"])
            cur = top_start
            if style_k == "two_voice_drone":
                for _ in range(beats):
                    cur = max(32, min(41, cur + rng.choice([-1, 0, 0, 0, 1])))
                    v1.extend(_chord_notes([cur], F(1, 2), F(1, 2), 0, 1, "up", grace_before=(rng.random() < 0.18)))
                    v2.extend(_chord_notes([drone], F(1, 2), F(1, 2), 0, 2, "down"))
                return v1, v2
            if style_k == "tight_seconds":
                for _ in range(beats):
                    cur = max(31, min(40, cur + rng.choice([-1, 0, 0, 1])))
                    v1.extend(_chord_notes([cur - 1, cur], F(1, 2), F(1, 2), 0, 1, "up"))
                return v1, v2
            if style_k == "parallel_thirds":
                for _ in range(beats):
                    cur = max(33, min(41, cur + rng.choice([-1, -1, 0, 1])))
                    v1.extend(_chord_notes([cur - 2, cur], F(1, 2), F(1, 2), 0, 1, "up"))
                return v1, v2
            if style_k == "grace_chain":
                for idx in range(beats):
                    cur = max(32, min(41, cur + rng.choice([-1, 0, 0, 1])))
                    v1.extend(_chord_notes([drone, cur], F(1, 2), F(1, 2), 0, 1, "up", grace_before=(idx % 2 == 1)))
                return v1, v2
            # eight_16_mix (like Balbyrauyn / Qosalqa: 8th + two 16ths + 8th...)
            for idx in range(beats):
                cur = max(32, min(41, cur + rng.choice([-1, 0, 1])))
                if idx == beats - 1 or rng.random() < 0.35:
                    for _ in range(2):
                        cur = max(32, min(41, cur + rng.choice([-1, 0, 1])))
                        v1.extend(_chord_notes([drone, cur], F(1, 4), F(1, 4), 0, 1, "up"))
                else:
                    v1.extend(_chord_notes([drone, cur], F(1, 2), F(1, 2), 0, 1, "up"))
            return v1, v2

        # Fallback to smooth dombra fill for any other meter
        v1 = self._fill_measure_voice(total, 1, "up", fifths, clef_spec, used, "dombra_atlas",
                                      want_tuplets=True, shortest=F(1, 4), rest_prob=0.10, allow_chord=True)
        return v1, v2

    def system(self, forced_mode: str | None = None) -> tuple[ET.Element, str]:
        """Generate one complete MusicXML staff system and return (root, mode)."""
        rng = self.rng
        mode = forced_mode or self.modes.draw()

        root = ET.Element("score-partwise", {"version": "4.0"})
        part_list = ET.SubElement(root, "part-list")
        sp = ET.SubElement(part_list, "score-part", {"id": "P1"})
        ET.SubElement(sp, "part-name").text = ""
        part = ET.SubElement(root, "part", {"id": "P1"})

        # Clef & key signature
        clef_key = self.clefs.draw() if mode == "clefs_atlas" else "G2"
        clef_spec = CLEF_SPECS[clef_key]
        clef_sign, clef_line, clef_oct, _, _, _ = clef_spec

        if mode in ("dombra_atlas", "dense_complex", "kui_idioms"):
            fifths = rng.choice([-2, -1, -1, 0, 0, 1, 1, 2])
            n_bars = rng.choice([4, 5, 5, 6, 7]) if mode == "dense_complex" else rng.choice([4, 4, 5, 5])
        elif mode == "clefs_atlas":
            fifths = rng.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4])
            n_bars = rng.choice([3, 3, 4, 4])
        else:
            fifths = rng.choice([-3, -2, -1, 0, 0, 1, 2, 3])
            n_bars = rng.choice([3, 3, 4, 4])

        meter: tuple[int, int] | None = None
        notes_total = 0
        # Optional repeats OR volta endings (kept separate so both homr and check_labels agree 1:1 on bar count)
        has_repeat = n_bars >= 2 and rng.random() < (0.28 if mode == "symbol_atlas" else 0.16)
        has_volta = has_repeat and n_bars >= 3 and rng.random() < 0.35
        if has_volta:
            rep_start, rep_end = -1, rng.randint(2, n_bars - 1)
        elif has_repeat:
            rep_start = rng.randint(2, n_bars) if rng.random() < 0.55 else -1
            rep_end = rng.randint(max(2, rep_start), n_bars)
        else:
            rep_start, rep_end = -1, -1
        has_oct_shift = mode == "symbol_atlas" and clef_key == "G2" and rng.random() < 0.14
        oct_bar = rng.randint(1, n_bars) if has_oct_shift else -1

        two_voices_line = (
            (mode == "dombra_atlas" and rng.random() < 0.45)
            or (mode == "dense_complex" and rng.random() < 0.60)
            or (mode == "symbol_atlas" and rng.random() < 0.20)
        )
        want_tuplets_line = (
            mode == "dense_complex"
            or (mode == "symbol_atlas" and rng.random() < 0.45)
            or (mode == "dombra_atlas" and rng.random() < 0.35)
            or (mode == "clefs_atlas" and rng.random() < 0.25)
        )

        actual_bars = 0
        for i in range(1, n_bars + 1):
            m = ET.Element("measure", {"number": str(i)})
            # Left repeat barline / volta start
            if i == rep_start and i > 1:
                m.append(_make_barline("left", style="heavy-light", repeat="forward"))
            elif has_volta and i == rep_end:
                m.append(_make_barline("left", ending=("1", "start")))
            elif has_volta and i == rep_end + 1:
                m.append(_make_barline("left", ending=("2", "start")))

            # Attributes: clef/key/divisions on bar 1, occasional mid-line meter or key change
            meter_change = (
                meter is None
                or (mode in ("dombra_atlas", "dense_complex", "kui_idioms") and rng.random() < 0.40)
                or (mode == "symbol_atlas" and rng.random() < 0.30)
            )
            key_change = (i > 1 and mode == "dense_complex" and rng.random() < 0.12)
            new_meter = meter
            if meter_change:
                cand = (self.dombra_meters if mode in ("dombra_atlas", "dense_complex", "kui_idioms") else self.all_meters).draw()
                if cand != meter:
                    new_meter = cand
            if i == 1 or new_meter != meter or key_change:
                a = ET.SubElement(m, "attributes")
                if i == 1:
                    ET.SubElement(a, "divisions").text = str(DIV)
                if i == 1 or key_change:
                    if key_change:
                        fifths = rng.choice([-2, -1, 0, 1, 2])
                    ET.SubElement(ET.SubElement(a, "key"), "fifths").text = str(fifths)
                if new_meter != meter and new_meter is not None:
                    t = ET.SubElement(a, "time")
                    ET.SubElement(t, "beats").text = str(new_meter[0])
                    ET.SubElement(t, "beat-type").text = str(new_meter[1])
                    meter = new_meter
                if i == 1:
                    c = ET.SubElement(a, "clef")
                    ET.SubElement(c, "sign").text = clef_sign
                    ET.SubElement(c, "line").text = str(clef_line)
                    if clef_oct != 0:
                        ET.SubElement(c, "clef-octave-change").text = str(clef_oct)

            # Optional dynamics marking
            if (i == 1 and rng.random() < 0.45) or (i > 1 and rng.random() < 0.22):
                m.append(_make_dynamics_el(self.dynamics.draw()))

            # Optional 8va / 8vb shift across one measure in symbol_atlas
            shift_type = None
            if i == oct_bar:
                shift_type = rng.choice(["down", "up"])  # down = 8va, up = 8vb
                d = ET.SubElement(m, "direction", {"placement": "above" if shift_type == "down" else "below"})
                dt = ET.SubElement(d, "direction-type")
                ET.SubElement(dt, "octave-shift", {"type": shift_type, "size": "8"})

            assert meter is not None
            total = F(4 * meter[0], meter[1])
            used: dict[int, int] = {}
            if mode == "symbol_atlas":
                shortest = F(1, 16) if rng.random() < 0.25 else F(1, 8)
            elif mode == "dense_complex":
                shortest = F(1, 4)
            else:
                shortest = F(1, 8) if rng.random() < 0.20 else F(1, 4)

            rest_p = 0.20 if mode in ("dombra_atlas", "dense_complex") and rng.random() < 0.30 else 0.12
            # Adjust clef_spec temporarily if 8va/8vb active so sounding pitches stay valid!
            bar_clef = clef_spec
            if shift_type == "down":  # 8va: sounding is 1 octave higher
                bar_clef = (clef_sign, clef_line, clef_oct + 1, 28, 41, 34)
            elif shift_type == "up":  # 8vb: sounding is 1 octave lower
                bar_clef = (clef_sign, clef_line, clef_oct - 1, 28, 41, 34)

            if mode == "kui_idioms":
                v1, v2 = self._fill_kui_idiom_measure(meter, fifths, bar_clef, used)
                _apply_beams(v1, rng, prob=0.92)
                self._add_slurs_and_ties(v1, "dombra_atlas")
                if v2:
                    _apply_beams(v2, rng, prob=0.92)
            else:
                use_two = two_voices_line and total <= F(4) and rng.random() < 0.70
                stem1 = "up" if use_two else ("up" if rng.random() < 0.55 else "down")
                v1 = self._fill_measure_voice(
                    total, 1, stem1, fifths, bar_clef, used, mode,
                    want_tuplets=want_tuplets_line and rng.random() < 0.65,
                    shortest=shortest, rest_prob=rest_p,
                    allow_chord=not use_two,
                )
                _apply_beams(v1, rng)
                self._add_slurs_and_ties(v1, mode)

                v2 = []
                if use_two:
                    v2 = self._fill_measure_voice(
                        total, 2, "down", fifths, bar_clef, used, mode,
                        want_tuplets=False, shortest=F(1, 2), rest_prob=max(0.18, rest_p),
                        allow_chord=False,
                    )
                    _apply_beams(v2, rng)

            m.extend(v1)
            if v2:
                bk = ET.SubElement(m, "backup")
                ET.SubElement(bk, "duration").text = str(int(total * DIV))
                m.extend(v2)

            if shift_type is not None:
                d_stop = ET.SubElement(m, "direction")
                dt_stop = ET.SubElement(d_stop, "direction-type")
                ET.SubElement(dt_stop, "octave-shift", {"type": "stop", "size": "8"})

            # Right barlines: repeatEnd / double / bold-double / volta stop
            # Never emit a custom right barline right before a left repeatStart (would not merge)
            if has_volta and i == rep_end:
                m.append(_make_barline("right", ending=("1", "stop")))
            elif not has_volta and i == rep_end:
                m.append(_make_barline("right", style="light-heavy", repeat="backward"))
            elif has_volta and i == rep_end + 1:
                m.append(_make_barline("right", ending=("2", "discontinue")))
            elif i == n_bars and rng.random() < 0.35:
                m.append(_make_barline("right", style=rng.choice(["light-heavy", "light-light"])))
            elif i < n_bars and (i + 1) != rep_start and rng.random() < 0.08:
                m.append(_make_barline("right", style="light-light"))

            part.append(m)
            actual_bars += 1
            notes_total += len(v1) + len(v2)
            # Keep total token sequence well under homr max_seq_len!
            if notes_total >= (56 if mode == "dense_complex" else 42) and not (has_volta and i == rep_end):
                break

        return root, mode


def verovio_style_v2(rng: random.Random) -> dict:
    """Diverse Verovio engraving styles skewed slightly bolder to match real Soviet books."""
    bold = rng.random() < 0.55
    return {
        "font": rng.choice(VEROVIO_FONTS_V2),
        "graceFactor": round(rng.uniform(0.55, 0.85), 2),
        "staffLineWidth": round(rng.uniform(0.16, 0.32) if bold else rng.uniform(0.10, 0.22), 2),
        "stemWidth": round(rng.uniform(0.16, 0.36) if bold else rng.uniform(0.10, 0.24), 2),
        "barLineWidth": round(rng.uniform(0.22, 0.60), 2),
        "ledgerLineThickness": round(rng.uniform(0.16, 0.42), 2),
        "ledgerLineExtension": round(rng.uniform(0.30, 0.75), 2),
        "beamMaxSlope": rng.randint(2, 16),
        "slurMidpointThickness": round(rng.uniform(0.35, 1.05), 2),
        "tupletBracketThickness": round(rng.uniform(0.14, 0.40), 2),
        "spacingLinear": round(rng.uniform(0.14, 0.36), 2),
        "spacingNonLinear": round(rng.uniform(0.42, 0.68), 2),
    }


def mscore_style_v2(rng: random.Random) -> str:
    """Diverse MuseScore engraving styles including bold Soviet-weight staff/stem/beam widths."""
    bold = rng.random() < 0.60
    v = {
        "graceNoteMag": rng.uniform(0.52, 0.82),
        "stemWidth": rng.uniform(0.12, 0.24) if bold else rng.uniform(0.08, 0.16),
        "beamWidth": rng.uniform(0.48, 0.68) if bold else rng.uniform(0.38, 0.54),
        "staffLineWidth": rng.uniform(0.10, 0.20) if bold else rng.uniform(0.06, 0.13),
        "barWidth": rng.uniform(0.14, 0.32),
        "ledgerLineWidth": rng.uniform(0.14, 0.28),
        "ledgerLineLength": rng.uniform(0.25, 0.52),
        "stemLength": rng.uniform(2.6, 3.8),
        "measureSpacing": rng.uniform(1.0, 1.65),
        "slurMidWidth": rng.uniform(0.15, 0.32),
        "dotDotDistance": rng.uniform(0.40, 0.68),
    }
    return "".join(f"<{k}>{x:.3f}</{k}>" for k, x in v.items())


def finish_render_real_book_proportions(im: Image.Image, rng: random.Random) -> Image.Image:
    """
    Crop to ink and frame to match measured real Kazakh book staff crops:
      - W = 1400 px
      - Tight left/right margins (10..38 px) so notation fills the line boldly
      - Tight top/bottom margins (14..42 px) so staff_h/H lands around 28..42% (matching real books' 31..38%!)
    """
    if im.mode in ("RGBA", "LA"):
        white = Image.new("RGBA", im.size, "white")
        white.alpha_composite(im.convert("RGBA"))
        im = white
    im = im.convert("L")
    arr = np.array(im)
    ys, xs = np.where(arr < 200)
    if not len(xs):
        return Image.new("L", (1400, 190), 255)
    im = im.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

    side = 1400 - rng.randint(20, 64)
    new_h = max(48, round(im.height * side / max(1, im.width)))
    im = im.resize((side, new_h), Image.Resampling.LANCZOS)

    # Compute top/bottom padding targeting real Kazakh book heights (median ~195 px)
    top = rng.randint(18, 44)
    bottom = rng.randint(14, 38)
    height = im.height + top + bottom
    if height < 148:
        extra = (148 - height) // 2
        top += extra
        bottom += extra
        height = im.height + top + bottom

    page = Image.new("L", (1400, height), 255)
    left = rng.randint(8, max(8, 1400 - side - 8))
    page.paste(im, (left, top))
    return page


def render_atlas_v2(
    xml_paths: list[str],
    png_dir: str,
    seed: int,
    mscore_share: float = 0.60,
    style_count: int = 24,
) -> dict[str, str]:
    """
    Render MusicXML batch via MuseScore + Verovio with diverse bold/thin engraving styles
    and real-book-matched tight proportions.
    """
    rng, done = random.Random(seed), {}
    os.makedirs(png_dir, exist_ok=True)
    tmp = os.path.join(png_dir, "_tmp_atlas_v2")
    os.makedirs(tmp, exist_ok=True)

    order = xml_paths[:]
    rng.shuffle(order)
    ms = order[: int(len(order) * mscore_share)] if shutil.which("mscore") else []

    groups = [ms[i::max(1, style_count)] for i in range(max(1, style_count))]
    for group in groups:
        if not group:
            continue
        font = rng.choice(MSCORE_FONTS_V2)
        extra = mscore_style_v2(rng)
        level = rng.choices(range(4), [3, 4, 3, 2])[0]
        todo = group
        while todo and level < len(REAL_BOOK_LINE_WIDTHS):
            line = REAL_BOOK_LINE_WIDTHS[level] * 1.75 / 25.4
            with open(os.path.join(tmp, "s.mss"), "w", encoding="utf-8") as f:
                f.write(gen.MSCORE_STYLE.format(page=line + 0.4, line=line, font=font).replace("</Style>", extra + "</Style>"))
            with open(os.path.join(tmp, "job.json"), "w", encoding="utf-8") as f:
                json.dump([{"in": p, "out": os.path.join(tmp, os.path.basename(p)[:-9] + ".png")} for p in todo], f)
            subprocess.run(
                ["mscore", "-S", os.path.join(tmp, "s.mss"), "-T", "10", "-r", "300", "-j", os.path.join(tmp, "job.json")],
                capture_output=True,
                check=False,
            )
            for p in todo:
                stem = os.path.basename(p)[:-9]
                pages = sorted(glob.glob(os.path.join(tmp, stem + "-*.png")))
                if len(pages) == 1:
                    with Image.open(pages[0]) as im:
                        if im.height < 0.55 * im.width and gen._one_staff(im):
                            finish_render_real_book_proportions(im, rng).save(os.path.join(png_dir, stem + ".png"))
                            done[p] = "mscore " + font
                for fp in pages:
                    os.remove(fp)
            todo = [p for p in todo if p not in done]
            level += 1

    rest = [p for p in xml_paths if p not in done]
    code = r"""
import json, sys, verovio, cairosvg
tk = verovio.toolkit()
tk.setOptions({"fontLoadAll": True})
for item in json.load(open(sys.argv[1])):
    svg = None
    for width in item["widths"]:
        tk.resetOptions()
        tk.setOptions({
            "breaks": "auto", "scale": 60, "pageWidth": int(width * 18), "pageHeight": 3000,
            "adjustPageHeight": True, "fontLoadAll": True, "minLastJustification": 0.0,
            "pageMarginTop": 30, "pageMarginBottom": 30, "pageMarginLeft": 10, "pageMarginRight": 10,
            "svgViewBox": True, "mnumInterval": 0, "header": "none", "footer": "none",
            **item["style"],
        })
        tk.loadFile(item["xml"])
        svg = tk.renderToSVG(1)
        if tk.getPageCount() == 1 and svg.count('class="system"') == 1:
            break
    if svg:
        cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=item["png"], background_color="white", output_width=1900)
"""
    spec = [
        {
            "xml": p,
            "png": os.path.join(tmp, os.path.basename(p)[:-9] + ".png"),
            "style": verovio_style_v2(rng),
            "widths": list(REAL_BOOK_LINE_WIDTHS[rng.choices(range(4), [3, 4, 3, 2])[0]:]) + [175, 220],
        }
        for p in rest
    ]
    if spec:
        with open(os.path.join(tmp, "v.json"), "w", encoding="utf-8") as f:
            json.dump(spec, f)
        env = dict(os.environ)
        env["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:" + env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
        subprocess.run(
            ["uvx", "--python", "3.12", "--with", "verovio", "--with", "cairosvg", "python", "-c", code, os.path.join(tmp, "v.json")],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        for item in spec:
            if os.path.isfile(item["png"]):
                with Image.open(item["png"]) as im:
                    finish_render_real_book_proportions(im, rng).save(os.path.join(png_dir, os.path.basename(item["png"])))
                done[item["xml"]] = "verovio " + item["style"]["font"]

    shutil.rmtree(tmp, ignore_errors=True)
    return {os.path.basename(p): v for p, v in done.items()}


if __name__ == "__main__":
    # Quick smoke test when run standalone
    rng = random.Random(17)
    atlas = AtlasV2(rng)
    for m in ("dombra_atlas", "symbol_atlas", "clefs_atlas", "dense_complex"):
        root, mode = atlas.system(forced_mode=m)
        measures = root.findall(".//measure")
        notes = root.findall(".//note")
        print(f"mode={mode:14s} measures={len(measures)} notes={len(notes)}")
