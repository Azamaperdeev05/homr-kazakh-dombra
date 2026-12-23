#!/usr/bin/env python3
"""
Kazakh Dombra PDF-Twin Synthetic + Real Gold Dataset Generator (v2) for `homr` TrOMR.

Produces single-staff Kazakh dombra MusicXML systems + Verovio PNG images whose visual
appearance closely mirrors vintage printed Kazakh sheet-music books (1-bit scanned threshold,
ink bleed, broken/faded staff lines, photocopy dust, low-DPI softening, slight page skew,
margin streaks, authentic dombra П/V bowing marks, fingering digits 1-4, and hairpins).

Musical coverage spans both West Kazakhstan tökpe (Qurmangazy, Dina, Dauletkerey) and
Arqa shertpe (Tattimbet):
  - Meters: 5/8, 3/8, 4/8, 7/8, 2/4, 3/4, 4/4, 5/4, including mid-system meter changes
  - Dotted-8th + 16th gallops (Aday style), syncopated dotted-quarter motifs (Sarzhaylau style)
  - Tight 2nd clusters (F4+G4, G4+A4), parallel-third descending sequences, high ledger leaps
  - Tuplets: 3/2 eighth & 16th triplets, 6/4 sextuplets
  - Accidentals (natural/sharp/flat), repeat barlines, and recombined real verified measures
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import random
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset_split  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD_DATASET_DIR = os.path.join(REPO_ROOT, "dombra_dataset")

VEROVIO_FONTS = ["Leipzig", "Bravura", "Gootville", "Leland"]
VEROVIO_SCALES = [32, 36, 40, 44, 48]

STEPS = ["C", "D", "E", "F", "G", "A", "B"]
KEY_ALTERS = {
    -2: {"B": -1, "E": -1},
    -1: {"B": -1},
    0: {},
    1: {"F": 1},
    2: {"F": 1, "C": 1},
}


def _parse_pitch(s: str) -> tuple[str, int | None, int, str | None]:
    step = s[0]
    rest = s[1:]
    alter = None
    acc = None
    if rest.startswith("#"):
        alter = 1
        rest = rest[1:]
    elif rest.startswith("b"):
        alter = -1
        rest = rest[1:]
    elif rest.startswith("n"):
        alter = 0
        acc = "natural"
        rest = rest[1:]
    elif rest.startswith("!#"):
        alter = 1
        acc = "sharp"
        rest = rest[2:]
    elif rest.startswith("!b"):
        alter = -1
        acc = "flat"
        rest = rest[2:]
    return step, alter, int(rest), acc


def _make_note(
    pitch: str,
    dur: int,
    ntype: str,
    voice: int = 1,
    stem: str | None = None,
    chord: bool = False,
    beams: list[tuple[int, str]] | None = None,
    tuplet: tuple[int, int] | None = None,
    tuplet_mark: str | None = None,
    slur: str | None = None,
    slur_num: int = 1,
    dot: bool = False,
) -> ET.Element:
    n = ET.Element("note")
    if chord:
        ET.SubElement(n, "chord")
    step, alter, octave, acc = _parse_pitch(pitch)
    p = ET.SubElement(n, "pitch")
    ET.SubElement(p, "step").text = step
    if alter is not None and alter != 0:
        ET.SubElement(p, "alter").text = str(alter)
    ET.SubElement(p, "octave").text = str(octave)
    ET.SubElement(n, "duration").text = str(dur)
    ET.SubElement(n, "voice").text = str(voice)
    ET.SubElement(n, "type").text = ntype
    if dot:
        ET.SubElement(n, "dot")
    if acc:
        ET.SubElement(n, "accidental").text = acc
    if tuplet:
        tm = ET.SubElement(n, "time-modification")
        ET.SubElement(tm, "actual-notes").text = str(tuplet[0])
        ET.SubElement(tm, "normal-notes").text = str(tuplet[1])
    if stem:
        ET.SubElement(n, "stem").text = stem
    if beams:
        for bnum, bval in beams:
            b = ET.SubElement(n, "beam", {"number": str(bnum)})
            b.text = bval
    notations = []
    if tuplet_mark:
        notations.append(ET.Element("tuplet", {"type": tuplet_mark}))
    if slur:
        notations.append(ET.Element("slur", {"type": slur, "number": str(slur_num)}))
    if notations:
        nt = ET.SubElement(n, "notations")
        for it in notations:
            nt.append(it)
    return n


def _make_chord(pitches: list[str], dur: int, ntype: str, voice: int = 1, stem: str = "up", **kw) -> list[ET.Element]:
    out = []
    for i, ps in enumerate(pitches):
        if i == 0:
            out.append(_make_note(ps, dur, ntype, voice=voice, stem=stem, chord=False, **kw))
        else:
            out.append(_make_note(ps, dur, ntype, voice=voice, stem=stem, chord=True, tuplet=kw.get("tuplet"), dot=kw.get("dot", False)))
    return out


def _make_backup(dur: int) -> ET.Element:
    bk = ET.Element("backup")
    ET.SubElement(bk, "duration").text = str(dur)
    return bk


def _scale_pitch(step_idx_in_scale: int, fifths: int, force_acc: str | None = None) -> str:
    octv, s_i = divmod(step_idx_in_scale, 7)
    step = STEPS[s_i]
    if force_acc == "n":
        return f"{step}n{octv}"
    alt = KEY_ALTERS.get(fifths, {}).get(step, 0)
    alt_s = "#" if alt == 1 else ("b" if alt == -1 else "")
    return f"{step}{alt_s}{octv}"


def _build_motif_measure(rng: random.Random, mnum: int, beats: int, btype: int, fifths: int) -> ET.Element:
    """Generate one authentic Kazakh dombra measure (div=12) across tökpe & shertpe traditions."""
    m = ET.Element("measure", {"number": str(mnum)})
    base_drone = rng.choice([29, 32])  # D4 or G4 open dombra string

    if (beats, btype) == (5, 8):
        style = rng.choice(["drone_5_8", "tight_seconds_5_8", "parallel_thirds_5_8", "chord_5_8", "accidental_5_8"])
        if style == "drone_5_8":
            top_p = _scale_pitch(rng.choice([32, 33, 34, 35, 36]), fifths)
            bot_p = _scale_pitch(base_drone, fifths)
            if rng.random() < 0.45:
                m.append(_make_note(top_p, 12, "quarter", 1, "up"))
                for i in range(3):
                    m.append(_make_note(top_p, 6, "eighth", 1, "up", beams=[(1, "begin" if i == 0 else ("end" if i == 2 else "continue"))]))
                m.append(_make_backup(30))
                m.append(_make_note(bot_p, 12, "quarter", 2, "down"))
                for i in range(3):
                    m.append(_make_note(bot_p, 6, "eighth", 2, "down", beams=[(1, "begin" if i == 0 else ("end" if i == 2 else "continue"))]))
            else:
                for i in range(5):
                    m.append(_make_note(top_p, 6, "eighth", 1, "up", beams=[(1, "begin" if i == 0 else ("end" if i == 4 else "continue"))]))
                m.append(_make_backup(30))
                for i in range(5):
                    m.append(_make_note(bot_p, 6, "eighth", 2, "down", beams=[(1, "begin" if i == 0 else ("end" if i == 4 else "continue"))]))
        elif style == "tight_seconds_5_8":
            hi_idx = rng.choice([32, 33, 34])
            lo_idx = hi_idx - 1
            hi_p = _scale_pitch(hi_idx, fifths)
            lo_p = _scale_pitch(lo_idx, fifths)
            for i in range(5):
                m.append(_make_note(hi_p, 6, "eighth", 1, "up", beams=[(1, "begin" if i == 0 else ("end" if i == 4 else "continue"))]))
            m.append(_make_backup(30))
            for i in range(5):
                p = hi_p if (i == 0 and rng.random() < 0.3) else lo_p
                m.append(_make_note(p, 6, "eighth", 2, "down", beams=[(1, "begin" if i == 0 else ("end" if i == 4 else "continue"))]))
        elif style == "parallel_thirds_5_8":
            top_idx = rng.randint(34, 40)
            v1_seq = [top_idx, top_idx - 1, top_idx, top_idx, top_idx + rng.choice([0, 0, 2])]
            v2_seq = [top_idx - 2, 32, top_idx - 2, top_idx - 2, top_idx - 2]
            for i, idx in enumerate(v1_seq):
                sl = "start" if i == 0 else ("stop" if i == 1 else None)
                m.append(_make_note(_scale_pitch(idx, fifths), 6, "eighth", 1, "up",
                                    beams=[(1, "begin" if i == 0 else ("end" if i == 4 else "continue"))], slur=sl, slur_num=1))
            m.append(_make_backup(30))
            for i, idx in enumerate(v2_seq):
                sl = "start" if i == 0 else ("stop" if i == 1 else None)
                m.append(_make_note(_scale_pitch(idx, fifths), 6, "eighth", 2, "down",
                                    beams=[(1, "begin" if i == 0 else ("end" if i == 4 else "continue"))], slur=sl, slur_num=2))
        elif style == "accidental_5_8" and fifths == 1:
            # Classic F-natural + C5 Kazakh mixolydian 5/8 cadence (Qosalqa page 3)
            use_q = rng.random() < 0.5
            if use_q:
                for n in _make_chord(["Fn4", "C5"], 12, "quarter", 1, "up"):
                    m.append(n)
                for i in range(3):
                    bot = "G4" if (i == 2 and rng.random() < 0.5) else "F4"
                    for n in _make_chord([bot, "C5"], 6, "eighth", 1, "up", beams=[(1, "begin" if i == 0 else ("end" if i == 2 else "continue"))]):
                        m.append(n)
            else:
                for i in range(5):
                    bot = "Fn4" if i == 0 else ("G4" if (i == 4 and rng.random() < 0.5) else "F4")
                    for n in _make_chord([bot, "C5"], 6, "eighth", 1, "up", beams=[(1, "begin" if i == 0 else ("end" if i == 4 else "continue"))]):
                        m.append(n)
        else:
            bot_idx = rng.choice([29, 31, 32])
            top_idx = rng.randint(34, 37)
            for i in range(5):
                ti = top_idx + rng.choice([0, 0, 1, -1])
                bi = bot_idx + (1 if i == 4 and rng.random() < 0.4 else 0)
                for n in _make_chord([_scale_pitch(bi, fifths), _scale_pitch(ti, fifths)], 6, "eighth", 1, "up",
                                     beams=[(1, "begin" if i == 0 else ("end" if i == 4 else "continue"))]):
                    m.append(n)

    elif (beats, btype) == (3, 8):
        style = rng.choice(["8_8_16_16", "six_16ths", "high_ledger_3_8", "three_8ths", "dotted_quarter"])
        if style == "8_8_16_16":
            bot = rng.choice([29, 32])
            top = rng.choice([32, 33, 34, 35])
            chords = [
                [_scale_pitch(bot, fifths), _scale_pitch(top, fifths)],
                [_scale_pitch(bot, fifths), _scale_pitch(top, fifths)],
                [_scale_pitch(bot, fifths), _scale_pitch(top, fifths)],
                [_scale_pitch(bot, fifths), _scale_pitch(top + rng.choice([0, 1, 2]), fifths)],
            ]
            specs = [(6, "eighth", [(1, "begin")]), (6, "eighth", [(1, "continue")]),
                     (3, "16th", [(1, "continue"), (2, "begin")]), (3, "16th", [(1, "end"), (2, "end")])]
            for ch, (dur, nt, bm) in zip(chords, specs):
                for n in _make_chord(ch, dur, nt, 1, "up", beams=bm):
                    m.append(n)
        elif style == "six_16ths":
            v1_idxs = [33, rng.choice([33, 34]), 35, rng.choice([36, 37]), 36, 35]
            v2_idxs = [32, 32, 33, 33, 33, 33]
            for i, idx in enumerate(v1_idxs):
                b = "begin" if i == 0 else ("end" if i == 5 else "continue")
                m.append(_make_note(_scale_pitch(idx, fifths), 3, "16th", 1, "up", beams=[(1, b), (2, b)]))
            m.append(_make_backup(18))
            for i, idx in enumerate(v2_idxs):
                b = "begin" if i == 0 else ("end" if i == 5 else "continue")
                m.append(_make_note(_scale_pitch(idx, fifths), 3, "16th", 2, "down", beams=[(1, b), (2, b)]))
        elif style == "high_ledger_3_8":
            hi_seq = [rng.randint(39, 43) for _ in range(4)]
            specs = [(6, "eighth", [(1, "begin")]), (6, "eighth", [(1, "continue")]),
                     (3, "16th", [(1, "continue"), (2, "begin")]), (3, "16th", [(1, "end"), (2, "end")])]
            for hi, (dur, nt, bm) in zip(hi_seq, specs):
                for n in _make_chord([_scale_pitch(29, fifths), _scale_pitch(hi, fifths)], dur, nt, 1, "down", beams=bm):
                    m.append(n)
        elif style == "dotted_quarter":
            bot = rng.choice([29, 32])
            top = bot + rng.choice([3, 4])
            for n in _make_chord([_scale_pitch(bot, fifths), _scale_pitch(top, fifths)], 18, "quarter", 1, "up", dot=True):
                m.append(n)
        else:
            for i in range(3):
                bot = rng.choice([29, 32])
                top = bot + rng.choice([3, 4])
                for n in _make_chord([_scale_pitch(bot, fifths), _scale_pitch(top, fifths)], 6, "eighth", 1, "up",
                                     beams=[(1, "begin" if i == 0 else ("end" if i == 2 else "continue"))]):
                    m.append(n)

    elif (beats, btype) == (4, 8):
        v1 = [32, rng.choice([34, 35]), rng.choice([35, 36]), rng.choice([34, 35])]
        for i, idx in enumerate(v1):
            b = "begin" if i == 0 else ("end" if i == 3 else "continue")
            m.append(_make_note(_scale_pitch(idx, fifths), 6, "eighth", 1, "up", beams=[(1, b)]))
        m.append(_make_backup(24))
        m.append(_make_note(_scale_pitch(32, fifths), 3, "16th", 2, "down", beams=[(1, "begin"), (2, "begin")], slur="start", slur_num=1))
        m.append(_make_note(_scale_pitch(33, fifths), 3, "16th", 2, "down", beams=[(1, "continue"), (2, "end")], slur="stop", slur_num=1))
        for i in range(3):
            b = "end" if i == 2 else "continue"
            m.append(_make_note(_scale_pitch(32, fifths), 6, "eighth", 2, "down", beams=[(1, b)]))

    elif (beats, btype) == (2, 4):
        style = rng.choice(["trip_sext", "trip_quarter", "double_trip_16", "aday_dotted_2_4", "shertpe_2_4"])
        if style == "trip_sext":
            trip = [[29, 32], [29, 33], [32, 34]]
            for i, (b_i, t_i) in enumerate(trip):
                b = "begin" if i == 0 else ("end" if i == 2 else "continue")
                tm = "start" if i == 0 else ("stop" if i == 2 else None)
                for n in _make_chord([_scale_pitch(b_i, fifths), _scale_pitch(t_i, fifths)], 4, "eighth", 1, "up",
                                     beams=[(1, b)], tuplet=(3, 2), tuplet_mark=tm):
                    m.append(n)
            sext = [[32, 35], [32, 34], [32, 35], [32, 36], [32, 35], [rng.choice([29, 32]), rng.choice([33, 35])]]
            for i, (b_i, t_i) in enumerate(sext):
                b = "begin" if i == 0 else ("end" if i == 5 else "continue")
                tm = "start" if i == 0 else ("stop" if i == 5 else None)
                for n in _make_chord([_scale_pitch(b_i, fifths), _scale_pitch(t_i, fifths)], 2, "16th", 1, "up",
                                     beams=[(1, b), (2, b)], tuplet=(6, 4), tuplet_mark=tm):
                    m.append(n)
        elif style == "trip_quarter":
            for i in range(3):
                b = "begin" if i == 0 else ("end" if i == 2 else "continue")
                tm = "start" if i == 0 else ("stop" if i == 2 else None)
                m.append(_make_note(_scale_pitch(32, fifths), 4, "eighth", 1, "up", beams=[(1, b)], tuplet=(3, 2), tuplet_mark=tm))
            m.append(_make_note(_scale_pitch(32, fifths), 12, "quarter", 1, "up"))
            m.append(_make_backup(24))
            for i in range(3):
                b = "begin" if i == 0 else ("end" if i == 2 else "continue")
                tm = "start" if i == 0 else ("stop" if i == 2 else None)
                m.append(_make_note(_scale_pitch(29, fifths), 4, "eighth", 2, "down", beams=[(1, b)], tuplet=(3, 2), tuplet_mark=tm))
            m.append(_make_note(_scale_pitch(35, fifths), 12, "quarter", 2, "down"))
        elif style == "aday_dotted_2_4":
            # Aday high-register gallop: [16th + dotted-8th] x 2 on high ledger lines!
            for _beat in range(2):
                hi = rng.randint(38, 42)
                for n in _make_chord([_scale_pitch(29, fifths), _scale_pitch(hi, fifths)], 3, "16th", 1, "down",
                                     beams=[(1, "begin"), (2, "forward hook")]):
                    m.append(n)
                for n in _make_chord([_scale_pitch(29, fifths), _scale_pitch(hi + rng.choice([-1, 0, 1]), fifths)], 9, "eighth", 1, "down",
                                     dot=True, beams=[(1, "end")]):
                    m.append(n)
        elif style == "shertpe_2_4":
            # Tattimbet shertpe style: 8th + 8th + triplet
            for i in range(2):
                top = rng.randint(34, 38)
                for n in _make_chord([_scale_pitch(32, fifths), _scale_pitch(top, fifths)], 6, "eighth", 1, "up",
                                     beams=[(1, "begin" if i == 0 else "end")]):
                    m.append(n)
            for i in range(3):
                top = rng.randint(33, 37)
                b = "begin" if i == 0 else ("end" if i == 2 else "continue")
                tm = "start" if i == 0 else ("stop" if i == 2 else None)
                for n in _make_chord([_scale_pitch(29, fifths), _scale_pitch(top, fifths)], 4, "eighth", 1, "up",
                                     beams=[(1, b)], tuplet=(3, 2), tuplet_mark=tm):
                    m.append(n)
        else:
            for _beat in range(2):
                p_top = rng.choice([34, 35, 36])
                for i in range(3):
                    b = "begin" if i == 0 else ("end" if i == 2 else "continue")
                    tm = "start" if i == 0 else ("stop" if i == 2 else None)
                    for n in _make_chord([_scale_pitch(32, fifths), _scale_pitch(p_top, fifths)], 2, "16th", 1, "up",
                                         beams=[(1, b), (2, b)], tuplet=(3, 2), tuplet_mark=tm):
                        m.append(n)
                for i in range(2):
                    b = "begin" if i == 0 else "end"
                    for n in _make_chord([_scale_pitch(32, fifths), _scale_pitch(p_top + i, fifths)], 3, "16th", 1, "down",
                                         beams=[(1, b), (2, b)]):
                        m.append(n)

    elif (beats, btype) == (3, 4):
        if rng.random() < 0.5:
            # Qosalqa triplet + sextuplet + triplet
            for i, (b_i, t_i) in enumerate([[29, 32], [29, 33], [32, 34]]):
                b = "begin" if i == 0 else ("end" if i == 2 else "continue")
                tm = "start" if i == 0 else ("stop" if i == 2 else None)
                for n in _make_chord([_scale_pitch(b_i, fifths), _scale_pitch(t_i, fifths)], 4, "eighth", 1, "up",
                                     beams=[(1, b)], tuplet=(3, 2), tuplet_mark=tm):
                    m.append(n)
            for i, (b_i, t_i) in enumerate([[32, 35], [32, 34], [32, 35], [32, 36], [32, 35], [29, 33]]):
                b = "begin" if i == 0 else ("end" if i == 5 else "continue")
                tm = "start" if i == 0 else ("stop" if i == 5 else None)
                for n in _make_chord([_scale_pitch(b_i, fifths), _scale_pitch(t_i, fifths)], 2, "16th", 1, "up",
                                     beams=[(1, b), (2, b)], tuplet=(6, 4), tuplet_mark=tm):
                    m.append(n)
            for i, (b_i, t_i) in enumerate([[29, 33], [29, 33], [32, 35]]):
                b = "begin" if i == 0 else ("end" if i == 2 else "continue")
                tm = "start" if i == 0 else ("stop" if i == 2 else None)
                for n in _make_chord([_scale_pitch(b_i, fifths), _scale_pitch(t_i, fifths)], 4, "eighth", 1, "up",
                                     beams=[(1, b)], tuplet=(3, 2), tuplet_mark=tm):
                    m.append(n)
        else:
            # Sarzhaylau shertpe 3/4: quarter + dotted-8th/16th + quarter
            top = rng.randint(33, 37)
            for n in _make_chord([_scale_pitch(29, fifths), _scale_pitch(top, fifths)], 12, "quarter", 1, "up"):
                m.append(n)
            for n in _make_chord([_scale_pitch(32, fifths), _scale_pitch(top, fifths)], 9, "eighth", 1, "up", dot=True, beams=[(1, "begin")]):
                m.append(n)
            for n in _make_chord([_scale_pitch(32, fifths), _scale_pitch(top + 1, fifths)], 3, "16th", 1, "up", beams=[(1, "end"), (2, "backward hook")]):
                m.append(n)
            for n in _make_chord([_scale_pitch(32, fifths), _scale_pitch(top, fifths)], 12, "quarter", 1, "up"):
                m.append(n)

    elif (beats, btype) == (5, 4):
        # Sarzhaylau shertpe 5/4: 2 quarters + dotted-8th/16th + 2 quarters
        top = rng.randint(33, 37)
        for _ in range(2):
            for n in _make_chord([_scale_pitch(29, fifths), _scale_pitch(top, fifths)], 12, "quarter", 1, "up"):
                m.append(n)
        for n in _make_chord([_scale_pitch(32, fifths), _scale_pitch(top, fifths)], 9, "eighth", 1, "up", dot=True, beams=[(1, "begin")]):
            m.append(n)
        for n in _make_chord([_scale_pitch(32, fifths), _scale_pitch(top + 1, fifths)], 3, "16th", 1, "up", beams=[(1, "end"), (2, "backward hook")]):
            m.append(n)
        for _ in range(2):
            for n in _make_chord([_scale_pitch(32, fifths), _scale_pitch(top, fifths)], 12, "quarter", 1, "up"):
                m.append(n)

    elif (beats, btype) == (7, 8):
        for i in range(7):
            top = rng.choice([34, 35, 36])
            b = "begin" if i == 0 else ("end" if i == 6 else "continue")
            for n in _make_chord([_scale_pitch(32, fifths), _scale_pitch(top, fifths)], 6, "eighth", 1, "up", beams=[(1, b)]):
                m.append(n)

    else:  # 4/4
        style = rng.choice(["ga_quarters", "trip_three_q", "aday_gallop", "aday_high_dotted", "dense_16th_double_stops"])
        if style == "ga_quarters":
            for _ in range(4):
                m.append(_make_note(_scale_pitch(33, fifths), 12, "quarter", 1, "up"))
            m.append(_make_backup(48))
            for _ in range(4):
                m.append(_make_note(_scale_pitch(32, fifths), 12, "quarter", 2, "down"))
        elif style == "trip_three_q":
            for i, ti in enumerate([33, 34, 33]):
                b = "begin" if i == 0 else ("end" if i == 2 else "continue")
                tm = "start" if i == 0 else ("stop" if i == 2 else None)
                m.append(_make_note(_scale_pitch(ti, fifths), 4, "eighth", 1, "up", beams=[(1, b)], tuplet=(3, 2), tuplet_mark=tm))
            for _ in range(3):
                m.append(_make_note(_scale_pitch(rng.choice([32, 33]), fifths), 12, "quarter", 1, "up"))
            m.append(_make_backup(48))
            for i in range(3):
                b = "begin" if i == 0 else ("end" if i == 2 else "continue")
                tm = "start" if i == 0 else ("stop" if i == 2 else None)
                m.append(_make_note(_scale_pitch(32, fifths), 4, "eighth", 2, "down", beams=[(1, b)], tuplet=(3, 2), tuplet_mark=tm))
            for _ in range(3):
                m.append(_make_note(_scale_pitch(rng.choice([29, 32]), fifths), 12, "quarter", 2, "down"))
        elif style == "aday_high_dotted":
            # Aday page 1 bottom lines: high ledger lines C6/D6/E6 + D4 in dotted-8th + 16th!
            for _beat in range(4):
                hi = rng.randint(39, 43)
                for n in _make_chord([_scale_pitch(29, fifths), _scale_pitch(hi, fifths)], 3, "16th", 1, "down",
                                     beams=[(1, "begin"), (2, "forward hook")]):
                    m.append(n)
                for n in _make_chord([_scale_pitch(29, fifths), _scale_pitch(hi + rng.choice([-1, 0, 1]), fifths)], 9, "eighth", 1, "down",
                                     dot=True, beams=[(1, "end")]):
                    m.append(n)
        elif style == "dense_16th_double_stops":
            # Dense Soviet thick-press stress motif: 16th-16th-8th + 8th-8th high double stops (x2)
            base_low = rng.choice([29, 32, 33])
            for _half in range(2):
                hi = rng.randint(36, 42)
                for n in _make_chord([_scale_pitch(base_low, fifths), _scale_pitch(hi, fifths)], 3, "16th", 1, "up",
                                     beams=[(1, "begin"), (2, "begin")]):
                    m.append(n)
                for n in _make_chord([_scale_pitch(base_low, fifths), _scale_pitch(hi + 1, fifths)], 3, "16th", 1, "up",
                                     beams=[(1, "continue"), (2, "end")]):
                    m.append(n)
                for n in _make_chord([_scale_pitch(base_low, fifths), _scale_pitch(hi, fifths)], 6, "eighth", 1, "up",
                                     beams=[(1, "end")]):
                    m.append(n)
                for i in range(2):
                    b = "begin" if i == 0 else "end"
                    for n in _make_chord([_scale_pitch(base_low, fifths), _scale_pitch(hi + rng.choice([-1, 0, 1]), fifths)], 6, "eighth", 1, "up",
                                         beams=[(1, b)]):
                        m.append(n)
        else:
            for _half in range(2):
                top = rng.choice([34, 35, 36])
                for i in range(4):
                    b = "begin" if i == 0 else ("end" if i == 3 else "continue")
                    for n in _make_chord([_scale_pitch(29, fifths), _scale_pitch(top + (i % 2), fifths)], 6, "eighth", 1, "up", beams=[(1, b)]):
                        m.append(n)

    return m


def generate_synthetic_system_xml(rng: random.Random) -> ET.Element:
    """Create a complete standalone 3-to-5-measure Kazakh dombra single-staff MusicXML."""
    root = ET.Element("score-partwise", {"version": "4.0"})
    pl = ET.SubElement(root, "part-list")
    sp = ET.SubElement(pl, "score-part", {"id": "P1"})
    ET.SubElement(sp, "part-name").text = ""
    part = ET.SubElement(root, "part", {"id": "P1"})

    fifths = rng.choice([-2, -1, -1, 0, 1, 1, 1, 2])
    n_bars = rng.choice([3, 4, 4, 5])
    meter_pool = [(5, 8), (3, 8), (4, 8), (2, 4), (3, 4), (4, 4), (5, 4), (7, 8)]

    # 20% explicit Aday-style 4/4 -> 2/4 -> 4/4 mid-system meter switch pattern
    aday_switch_mode = n_bars >= 3 and rng.random() < 0.20
    if aday_switch_mode:
        cur_meter = (4, 4)
        switch_bar = rng.randint(2, n_bars - 1)
    else:
        cur_meter = rng.choice([(5, 8), (3, 8), (4, 8), (2, 4), (3, 4), (4, 4)])
        switch_bar = -1
    show_initial_ts = rng.random() < 0.78

    for idx in range(1, n_bars + 1):
        meter_changed = False
        if aday_switch_mode:
            if idx == switch_bar:
                cur_meter = (2, 4)
                meter_changed = True
            elif idx == switch_bar + 1:
                cur_meter = (4, 4)
                meter_changed = True
        elif idx > 1 and rng.random() < 0.30:
            new_m = rng.choice(meter_pool)
            if new_m != cur_meter:
                cur_meter = new_m
                meter_changed = True

        m = _build_motif_measure(rng, idx, cur_meter[0], cur_meter[1], fifths)
        if idx == 1 or meter_changed:
            attr = ET.Element("attributes")
            if idx == 1:
                ET.SubElement(attr, "divisions").text = "12"
                k = ET.SubElement(attr, "key")
                ET.SubElement(k, "fifths").text = str(fifths)
            if (idx == 1 and show_initial_ts) or meter_changed:
                t = ET.SubElement(attr, "time")
                ET.SubElement(t, "beats").text = str(cur_meter[0])
                ET.SubElement(t, "beat-type").text = str(cur_meter[1])
            if idx == 1:
                c = ET.SubElement(attr, "clef")
                ET.SubElement(c, "sign").text = "G"
                ET.SubElement(c, "line").text = "2"
            m.insert(0, attr)

        # Occasional repeat barline (12% chance)
        if idx == 2 and rng.random() < 0.12:
            bl = ET.SubElement(m, "barline", {"location": "right"})
            ET.SubElement(bl, "bar-style").text = "light-heavy"
            ET.SubElement(bl, "repeat", {"direction": "backward"})

        part.append(m)

    return root


RECOMBINE_DIVISIONS = 12
_DURATION_TAGS = ("duration",)


def _drop_unmatched_spanners(measure: ET.Element) -> None:
    """Remove slurs/ties that start or end outside this measure (they would dangle after recombination)."""
    open_slurs: dict[str, list[tuple[ET.Element, ET.Element]]] = {}
    for notations in measure.iter("notations"):
        for sl in list(notations.findall("slur")):
            num = sl.attrib.get("number", "1")
            if sl.attrib.get("type") == "start":
                open_slurs.setdefault(num, []).append((notations, sl))
            elif sl.attrib.get("type") == "stop":
                if open_slurs.get(num):
                    open_slurs[num].pop()
                else:
                    notations.remove(sl)
    for pending in open_slurs.values():
        for notations, sl in pending:
            notations.remove(sl)

    notes = measure.findall("note")
    for i, n in enumerate(notes):
        later = notes[i + 1:]
        earlier = notes[:i]
        for tie in list(n.findall("tie")):
            t = tie.attrib.get("type")
            if (t == "start" and not later) or (t == "stop" and not earlier):
                n.remove(tie)
        for notations in n.findall("notations"):
            for tied in list(notations.findall("tied")):
                t = tied.attrib.get("type")
                if (t == "start" and not later) or (t == "stop" and not earlier):
                    notations.remove(tied)


def _rescaled_measure(measure: ET.Element, divisions: int) -> ET.Element | None:
    """Copy a measure without layout/attributes and rescale durations to RECOMBINE_DIVISIONS."""
    from fractions import Fraction

    m = copy.deepcopy(measure)
    for tag in ("attributes", "print"):
        for el in m.findall(tag):
            m.remove(el)
    for bl in m.findall("barline"):
        if bl.attrib.get("location") == "left":
            m.remove(bl)
    m.attrib.pop("number", None)
    factor = Fraction(RECOMBINE_DIVISIONS, max(1, divisions))
    for el in m.iter():
        if el.tag in _DURATION_TAGS and el.text:
            val = Fraction(int(el.text)) * factor
            if val.denominator != 1:
                return None
            el.text = str(val.numerator)
    _drop_unmatched_spanners(m)
    return m


def _voice1_duration(measure: ET.Element) -> int:
    total = 0
    for n in measure.findall("note"):
        if n.find("grace") is not None or n.find("chord") is not None:
            continue
        if (n.findtext("voice") or "1") != "1":
            continue
        total += int(n.findtext("duration") or 0)
    return total


def _meter_for_duration(dur: int, beats: int | None, btype: int | None) -> tuple[int, int] | None:
    """Declared meter if the bar fills it, else the eighth-note meter that the bar's content fills."""
    if beats and btype and dur == RECOMBINE_DIVISIONS * beats * 4 // btype:
        return beats, btype
    eighth = RECOMBINE_DIVISIONS // 2
    if dur % eighth == 0 and 2 <= dur // eighth <= 12:
        return dur // eighth, 8
    return None


def build_real_measure_pool(xml_paths: list[str]) -> dict[tuple[int, int, int], list[ET.Element]]:
    """
    Collect complete measures from verified real transcriptions, keyed by (fifths, beats, beat_type).

    The meter is taken from the bar's actual content: real transcriptions often carry a time
    signature that the bars do not fill (e.g. eight eighths under 6/8), and the recombined system is
    re-engraved with the time signature written here, so image and label always agree. Bars that fit
    no plausible meter are skipped. Pass only non-test sources here.
    """
    pool: dict[tuple[int, int, int], list[ET.Element]] = {}
    for p in xml_paths:
        try:
            part = ET.parse(p).getroot().find("part")
        except ET.ParseError:
            continue
        if part is None:
            continue
        divisions, fifths, beats, btype = 1, 0, None, None
        for m in part.findall("measure"):
            for attr in m.findall("attributes"):
                if attr.findtext("divisions"):
                    divisions = int(attr.findtext("divisions"))
                if attr.findtext("key/fifths") is not None:
                    fifths = int(attr.findtext("key/fifths"))
                if attr.findtext("time/beats") and attr.findtext("time/beat-type"):
                    try:
                        beats, btype = int(attr.findtext("time/beats")), int(attr.findtext("time/beat-type"))
                    except ValueError:
                        beats = btype = None
            rm = _rescaled_measure(m, divisions)
            if rm is None or not rm.findall("note"):
                continue
            meter = _meter_for_duration(_voice1_duration(rm), beats, btype)
            if meter is None:
                continue
            pool.setdefault((fifths, meter[0], meter[1]), []).append(rm)
    return pool


def audit_declared_meters(xml_paths: list[str]) -> dict[str, int]:
    """Count bars whose voice-1 content does not fill the declared time signature (label quality check)."""
    out = {"bars": 0, "unknownMeter": 0, "mismatch": 0}
    for p in xml_paths:
        part = ET.parse(p).getroot().find("part")
        if part is None:
            continue
        divisions, beats, btype = 1, None, None
        for m in part.findall("measure"):
            for attr in m.findall("attributes"):
                if attr.findtext("divisions"):
                    divisions = int(attr.findtext("divisions"))
                if attr.findtext("time/beats") and attr.findtext("time/beat-type"):
                    beats, btype = int(attr.findtext("time/beats")), int(attr.findtext("time/beat-type"))
            out["bars"] += 1
            if beats is None:
                out["unknownMeter"] += 1
                continue
            rm = _rescaled_measure(m, divisions)
            if rm is None or _voice1_duration(rm) != RECOMBINE_DIVISIONS * beats * 4 // btype:
                out["mismatch"] += 1
    return out


def generate_recombined_system_xml(
    rng: random.Random, pool: dict[tuple[int, int, int], list[ET.Element]]
) -> ET.Element | None:
    """Build a 3-to-5-measure system from real verified measures sharing one key signature."""
    by_fifths: dict[int, list[tuple[int, int, int]]] = {}
    for key, ms in pool.items():
        if ms:
            by_fifths.setdefault(key[0], []).append(key)
    usable = [f for f, keys in by_fifths.items() if sum(len(pool[k]) for k in keys) >= 3]
    if not usable:
        return None
    fifths = rng.choice(sorted(usable))
    keys = sorted(by_fifths[fifths])

    root = ET.Element("score-partwise", {"version": "4.0"})
    pl = ET.SubElement(root, "part-list")
    sp = ET.SubElement(pl, "score-part", {"id": "P1"})
    ET.SubElement(sp, "part-name").text = ""
    part = ET.SubElement(root, "part", {"id": "P1"})

    cur = rng.choice(keys)
    for idx in range(1, rng.choice([3, 4, 4, 5]) + 1):
        changed = False
        if idx > 1 and len(keys) > 1 and rng.random() < 0.30:
            new = rng.choice(keys)
            changed = new != cur
            cur = new
        m = copy.deepcopy(rng.choice(pool[cur]))
        m.set("number", str(idx))
        if idx == 1 or changed:
            attr = ET.Element("attributes")
            if idx == 1:
                ET.SubElement(attr, "divisions").text = str(RECOMBINE_DIVISIONS)
                k = ET.SubElement(attr, "key")
                ET.SubElement(k, "fifths").text = str(fifths)
            t = ET.SubElement(attr, "time")
            ET.SubElement(t, "beats").text = str(cur[1])
            ET.SubElement(t, "beat-type").text = str(cur[2])
            if idx == 1:
                c = ET.SubElement(attr, "clef")
                ET.SubElement(c, "sign").text = "G"
                ET.SubElement(c, "line").text = "2"
            m.insert(0, attr)
        part.append(m)
    return root


IRREGULAR_EIGHTH_BEATS = (6, 8, 9, 11)
_STEP_ORDER = "CDEFGAB"


def generate_irregular_system_xml(
    rng: random.Random, pool: dict[tuple[int, int, int], list[ET.Element]]
) -> ET.Element | None:
    """Hard curriculum level: a system of real measures in irregular eighth meters (6/8, 8/8, 9/8, 11/8)."""
    sub = {k: v for k, v in pool.items() if v and k[2] == 8 and k[1] in IRREGULAR_EIGHTH_BEATS}
    return generate_recombined_system_xml(rng, sub) if sub else None


def _pitch_rank(note: ET.Element) -> int:
    p = note.find("pitch")
    return int(p.findtext("octave")) * 7 + _STEP_ORDER.index(p.findtext("step"))


def add_grace_notes(root: ET.Element, rng: random.Random, prob: float, max_per_measure: int = 2) -> int:
    """
    Insert dombra-style acciaccaturas (slashed grace notes) one scale step above the top note of a
    voice-1 note or double stop, as printed in kui books (e.g. Aman Bol). Returns how many were added.
    """
    fifths = 0
    added = 0
    for m in root.iter("measure"):
        fx = m.findtext("attributes/key/fifths")
        if fx is not None:
            fifths = int(fx)
        children = list(m)
        out: list[ET.Element] = []
        count = 0
        for idx, el in enumerate(children):
            is_target = (
                el.tag == "note" and idx > 0 and count < max_per_measure
                and el.find("chord") is None and el.find("rest") is None and el.find("grace") is None
                and el.find("pitch") is not None and (el.findtext("voice") or "1") == "1"
                and el.findtext("type") in ("eighth", "16th", "quarter")
            )
            if is_target and rng.random() < prob:
                group = [el]
                for nxt in children[idx + 1:]:
                    if nxt.tag == "note" and nxt.find("chord") is not None:
                        group.append(nxt)
                    else:
                        break
                top = max(group, key=_pitch_rank)
                rank = _pitch_rank(top) + 1
                step, octave = _STEP_ORDER[rank % 7], rank // 7
                g = ET.Element("note")
                ET.SubElement(g, "grace", {"slash": "yes"})
                gp = ET.SubElement(g, "pitch")
                ET.SubElement(gp, "step").text = step
                alter = KEY_ALTERS.get(fifths, {}).get(step, 0)
                if alter:
                    ET.SubElement(gp, "alter").text = str(alter)
                ET.SubElement(gp, "octave").text = str(octave)
                ET.SubElement(g, "voice").text = "1"
                ET.SubElement(g, "type").text = "eighth"
                ET.SubElement(g, "stem").text = "up"
                out.append(g)
                count += 1
                added += 1
            out.append(el)
        for el in children:
            m.remove(el)
        for el in out:
            m.append(el)
    return added


def generate_curriculum_system_xml(
    rng: random.Random, pool: dict[tuple[int, int, int], list[ET.Element]], level: int
) -> ET.Element:
    """
    Curriculum synthetic system at difficulty `level`:
      1 = real-measure recombination (or a template), no ornaments
      2 = as 1, with occasional grace notes
      3 = irregular eighth meters from real measures, frequent grace notes
    Scan degradation strength follows the same level in the training worker.
    """
    root = None
    if level >= 3:
        root = generate_irregular_system_xml(rng, pool)
    if root is None and pool and rng.random() < 0.7:
        root = generate_recombined_system_xml(rng, pool)
    if root is None:
        root = generate_synthetic_system_xml(rng)
    if level == 2:
        add_grace_notes(root, rng, prob=0.15)
    elif level >= 3:
        add_grace_notes(root, rng, prob=0.35)
    return root


# Share of staves with each feature in the realistic mix. The 412 mined round-3 staves have grace notes on
# 6.8%, tuplets on 13.1% and irregular eighth meters on 12%. Their labels under-report dynamics (the agreement
# gate ignores them and only 2 `ff` survived), so dynamics are set higher on purpose and include `ff`.
REALISTIC_GRACE = 0.05  # on top of the grace notes that real measures bring along
REALISTIC_TUPLET = 0.15
REALISTIC_IRREGULAR = 0.15
REALISTIC_DYNAMICS = 0.25
DYNAMIC_MARKS = (("p", 22), ("mf", 20), ("f", 20), ("ff", 14), ("mp", 12), ("pp", 8), ("fff", 4))


def has_tuplet(root: ET.Element) -> bool:
    return root.find(".//time-modification") is not None


def add_dynamics(root: ET.Element, rng: random.Random, extra_prob: float = 0.15) -> int:
    """Print a dynamic mark below the first bar (60%) or a random bar, and sometimes one more. Returns the count."""
    measures = [m for m in root.iter("measure") if m.find("note") is not None and m.find(".//dynamics") is None]
    if not measures:
        return 0
    chosen = [measures[0] if rng.random() < 0.6 else rng.choice(measures)]
    rest = [m for m in measures if m is not chosen[0]]
    if rest and rng.random() < extra_prob:
        chosen.append(rng.choice(rest))
    for m in chosen:
        d = ET.Element("direction", {"placement": "below"})
        marks, weights = zip(*DYNAMIC_MARKS)
        ET.SubElement(ET.SubElement(ET.SubElement(d, "direction-type"), "dynamics"), rng.choices(marks, weights)[0])
        m.insert(next(i for i, el in enumerate(m) if el.tag == "note"), d)
    return len(chosen)


def generate_realistic_system_xml(
    rng: random.Random, pool: dict[tuple[int, int, int], list[ET.Element]]
) -> ET.Element:
    """
    One synthetic system with the feature shares of real staves (REALISTIC_*). The curriculum of v8 put grace
    notes on 66% and tuplets on 31% of its staves. Scan damage is chosen separately, by difficulty level.
    """
    want_tuplet = rng.random() < REALISTIC_TUPLET
    irregular = rng.random() < REALISTIC_IRREGULAR
    # generate_recombined_system_xml picks meters evenly, which would over-represent the irregular ones
    regular = {k: v for k, v in pool.items() if not (k[2] == 8 and k[1] in IRREGULAR_EIGHTH_BEATS)}
    root = None
    for _attempt in range(60):
        root = generate_irregular_system_xml(rng, pool) if irregular else None
        if root is None and regular and rng.random() < 0.7:
            root = generate_recombined_system_xml(rng, regular)
        if root is None:
            root = generate_synthetic_system_xml(rng)
        if has_tuplet(root) == want_tuplet:
            break
    if root.find(".//grace") is None and rng.random() < REALISTIC_GRACE:
        for _attempt in range(10):
            if add_grace_notes(root, rng, prob=0.15):
                break
    if rng.random() < REALISTIC_DYNAMICS:
        add_dynamics(root, rng)
    return root


# v14: shares of staves with what the models misread on 39 hard real staves (omr_review_app/check/second_look.py):
# grace notes, rests in one of two voices, seconds, small dense triplets. Higher than in print on purpose, because
# the labels of the mined real staves miss grace notes and synthetic staves are only half of the training data.
HARD_GRACE_BEFORE = 0.08
HARD_GRACE_AFTER = 0.14
HARD_GRACE_CHAIN = 0.10
HARD_RESTS = 0.22
HARD_ALTERNATING = 0.08
HARD_SECONDS = 0.10
HARD_TUPLET = 0.22
HARD_DENSE = 0.25


def _onsets(measure: ET.Element) -> list[list[ET.Element]]:
    """Notes of voice 1 grouped by onset (a note with its chord notes), grace notes left out."""
    out: list[list[ET.Element]] = []
    for n in measure.findall("note"):
        if n.find("grace") is not None or (n.findtext("voice") or "1") != "1":
            continue
        if n.find("chord") is not None and out:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def _slur(note: ET.Element, kind: str, number: int) -> None:
    notations = note.find("notations")
    if notations is None:
        notations = ET.SubElement(note, "notations")
    ET.SubElement(notations, "slur", {"type": kind, "number": str(number)})


def add_after_graces(root: ET.Element, rng: random.Random, chain: bool = False) -> int:
    """
    Small notes slurred to the note BEFORE them, as printed for the left-hand pulls of kuis: single ones, or a `chain`
    after every beat of a bar. homr's labels tie a grace note to the note that follows, which is where it is inserted.
    """
    fifths, added = 0, 0
    measures = list(root.iter("measure"))
    chosen = [m for m in measures if m.find("note") is not None]
    chosen = rng.sample(chosen, min(len(chosen), rng.choice([1, 2, 3]) if chain else rng.choice([1, 1, 2])))
    for m in measures:
        fifths = int(m.findtext("attributes/key/fifths") or fifths)
        if m not in chosen:
            continue
        groups = [g for g in _onsets(m) if g[0].find("pitch") is not None and g[0].findtext("type") in ("quarter", "eighth", "half")
                  and g[0].find("time-modification") is None]
        if not groups:
            continue
        for g in groups if chain else rng.sample(groups, min(len(groups), rng.choice([1, 1, 2]))):
            top = max(g, key=_pitch_rank)
            rank = _pitch_rank(top) + rng.choice([0, 1, 1, 2, -1])
            step, octave = _STEP_ORDER[rank % 7], rank // 7
            grace = ET.Element("note")
            ET.SubElement(grace, "grace", {"slash": "yes"})
            pitch = ET.SubElement(grace, "pitch")
            ET.SubElement(pitch, "step").text = step
            alter = KEY_ALTERS.get(fifths, {}).get(step, 0)
            printed = None
            if rng.random() < 0.08 and alter == 0 and step in "EAB":
                alter, printed = -1, "flat"
            if alter:
                ET.SubElement(pitch, "alter").text = str(alter)
            ET.SubElement(pitch, "octave").text = str(octave)
            ET.SubElement(grace, "voice").text = "1"
            ET.SubElement(grace, "type").text = "eighth"
            if printed:
                ET.SubElement(grace, "accidental").text = printed
            ET.SubElement(grace, "stem").text = "up"
            if g[0].find("notations/slur") is None and rng.random() < 0.85:
                _slur(g[0], "start", 5)
                _slur(grace, "stop", 5)
            m.insert(list(m).index(g[-1]) + 1, grace)
            added += 1
    return added


def _rest_like(note: ET.Element) -> ET.Element:
    r = ET.Element("note")
    ET.SubElement(r, "rest")
    for tag in ("duration", "voice", "type", "dot"):
        if note.find(tag) is not None:
            ET.SubElement(r, tag).text = note.findtext(tag)
    return r


def add_rests(root: ET.Element, rng: random.Random) -> int:
    """Silence single beats: in one of two voices while the other goes on, or in the whole staff."""
    done = 0
    for m in root.iter("measure"):
        if rng.random() < 0.45:
            continue
        voices = sorted({n.findtext("voice") or "1" for n in m.findall("note")})
        voice = rng.choice(voices)
        notes = m.findall("note")
        spots = [i for i, n in enumerate(notes) if (n.findtext("voice") or "1") == voice and n.find("chord") is None
                 and n.find("grace") is None and n.find("rest") is None and n.find("time-modification") is None
                 and n.find("notations/slur") is None and n.find("notations/tied") is None and n.findtext("type") in ("quarter", "eighth", "16th")]
        if len(spots) < 3:
            continue
        for i in sorted(rng.sample(spots, rng.choice([1, 1, 2])), reverse=True):
            at = list(m).index(notes[i])
            for extra in notes[i + 1:]:
                if extra.find("chord") is None:
                    break
                m.remove(extra)
            m.remove(notes[i])
            m.insert(at, _rest_like(notes[i]))
            done += 1
    for note in root.iter("note"):  # a beam may not run over a new rest
        for b in note.findall("beam") if done else []:
            note.remove(b)
    return done


def make_alternating(root: ET.Element, rng: random.Random) -> int:
    """Upper and lower string in turn, each resting while the other plays (one or two bars in x/4)."""
    fifths, meter, done = 0, None, 0
    for m in root.iter("measure"):
        fifths = int(m.findtext("attributes/key/fifths") or fifths)
        if m.findtext("attributes/time/beats"):
            meter = (int(m.findtext("attributes/time/beats")), int(m.findtext("attributes/time/beat-type")))
        if not meter or meter[1] != 4 or done >= 2 or rng.random() < 0.4:
            continue
        for el in [e for e in m if e.tag in ("note", "backup", "forward")]:
            m.remove(el)
        at = next((i for i, e in enumerate(m) if e.tag == "barline" and e.get("location") == "right"), len(m))
        top, low, new = rng.randint(34, 40), rng.choice([29, 32]), []
        for voice in (1, 2):
            for i in range(meter[0] * 2):
                if i % 2 == voice - 1:
                    rank = top + rng.choice([-1, 0, 0, 1]) if voice == 1 else low
                    new.append(_make_note(_scale_pitch(rank, fifths), 6, "eighth", voice, "up" if voice == 1 else "down"))
                else:
                    new.append(_rest_like(_make_note("D4", 6, "eighth", voice)))
            if voice == 1:
                new.append(_make_backup(meter[0] * 12))
        for k, el in enumerate(new):
            m.insert(at + k, el)
        done += 1
    return done


def make_seconds(root: ET.Element, rng: random.Random) -> int:
    """Turn the double stops of some bars into seconds, whose note heads run together in thick print."""
    fifths, done = 0, 0
    for m in root.iter("measure"):
        fifths = int(m.findtext("attributes/key/fifths") or fifths)
        if rng.random() < 0.4:
            continue
        for g in _onsets(m):
            if len(g) != 2 or any(n.find("pitch") is None or n.find("accidental") is not None for n in g):
                continue
            high, low = sorted(g, key=_pitch_rank, reverse=True)
            rank = _pitch_rank(high) - 1
            if rank < 29:
                continue
            step, pitch = _STEP_ORDER[rank % 7], low.find("pitch")
            for old in list(pitch):
                pitch.remove(old)
            ET.SubElement(pitch, "step").text = step
            alter = KEY_ALTERS.get(fifths, {}).get(step, 0)
            if alter:
                ET.SubElement(pitch, "alter").text = str(alter)
            ET.SubElement(pitch, "octave").text = str(rank // 7)
            done += 1
    return done


def lengthen(root: ET.Element, more: ET.Element) -> None:
    """Append the bars of `more` (same key) so that the staff is printed small and dense."""
    part, extra = root.find("part"), more.find("part")
    last = None
    for t in part.iter("time"):
        last = t
    for i, m in enumerate(extra.findall("measure")):
        a = m.find("attributes")
        if i == 0 and a is not None:
            for tag in ("divisions", "key", "clef"):
                for el in a.findall(tag):
                    a.remove(el)
            t = a.find("time")
            if t is not None and last is not None and ET.tostring(t).strip() == ET.tostring(last).strip():
                a.remove(t)
            if len(a) == 0:
                m.remove(a)
        part.append(m)
    for i, m in enumerate(part.findall("measure"), 1):
        m.set("number", str(i))


def generate_hard_system_xml(rng: random.Random, pool: dict[tuple[int, int, int], list[ET.Element]]) -> ET.Element:
    """One synthetic system for v14: real measures or templates plus what the models misread most on real pages."""
    regular = {k: v for k, v in pool.items() if not (k[2] == 8 and k[1] in IRREGULAR_EIGHTH_BEATS)}
    want_tuplet, irregular = rng.random() < HARD_TUPLET, rng.random() < REALISTIC_IRREGULAR

    def base() -> ET.Element:
        root = generate_irregular_system_xml(rng, pool) if irregular else None
        if root is None and regular and rng.random() < 0.7:
            root = generate_recombined_system_xml(rng, regular)
        return root if root is not None else generate_synthetic_system_xml(rng)

    root = base()
    for _attempt in range(60):
        if has_tuplet(root) == want_tuplet:
            break
        root = base()
    if rng.random() < HARD_DENSE:
        key = root.findtext(".//key/fifths")
        for _attempt in range(40):
            more = base()
            if more.findtext(".//key/fifths") == key and more.find(".//time") is not None:
                lengthen(root, more)
                break
    r = rng.random()
    if r < HARD_ALTERNATING:
        make_alternating(root, rng)
    elif r < HARD_ALTERNATING + HARD_RESTS:
        add_rests(root, rng)
    if rng.random() < HARD_SECONDS:
        make_seconds(root, rng)
    r = rng.random()
    if r < HARD_GRACE_AFTER:
        add_after_graces(root, rng)
    elif r < HARD_GRACE_AFTER + HARD_GRACE_CHAIN:
        add_after_graces(root, rng, chain=True)
    elif r < HARD_GRACE_AFTER + HARD_GRACE_CHAIN + HARD_GRACE_BEFORE:
        add_grace_notes(root, rng, prob=0.2)
    if rng.random() < REALISTIC_DYNAMICS:
        add_dynamics(root, rng)
    return root


def _draw_dombra_overlays(gray_img: Image.Image, rng: random.Random) -> Image.Image:
    """
    Draw authentic Kazakh dombra markings ABOVE/BELOW the staff that are NOT in MusicXML tokens:
    - П (down-stroke) & V (up-stroke) bowing marks
    - Fingering digits (1, 2, 3, 4) or Cyrillic thumb/finger marks (б, с, п)
    - Occasional hairpin wedge below staff
    - Occasional left-margin photocopy dark vertical streak (like Sarzhaylau!)
    """
    arr = np.array(gray_img)
    h, w = arr.shape
    row_dark = (arr < 180).sum(axis=1)
    staff_rows = np.where(row_dark > w * 0.35)[0]
    top_y = int(staff_rows[0]) if len(staff_rows) else int(h * 0.35)
    bot_y = int(staff_rows[-1]) if len(staff_rows) else int(h * 0.65)

    out = gray_img.copy()
    draw = ImageDraw.Draw(out)

    # 1. П / V bowing strokes cleanly placed above local ink (never colliding with high notes/beams!)
    if rng.random() < 0.65 and top_y > 26:
        base_stroke_y = max(8, top_y - rng.randint(24, 42))
        x = int(w * rng.uniform(0.12, 0.22))
        end_x = int(w * rng.uniform(0.65, 0.94))
        step = rng.randint(36, 66)
        while x < end_x:
            if rng.random() < 0.72:
                mark = rng.choice(["down", "up"])
                sz = rng.randint(10, 14)
                lw = rng.choice([2, 3])
                # Find local highest dark pixel at this column window
                col_slice = arr[:, max(0, x - 3):min(w, x + sz + 4)]
                dark_ys = np.where((col_slice < 180).any(axis=1))[0]
                local_top = int(dark_ys[0]) if len(dark_ys) else top_y
                sy = min(base_stroke_y, local_top - sz - rng.randint(8, 14))
                if sy >= 4:
                    if mark == "down":
                        draw.line([(x, sy), (x + sz, sy)], fill=10, width=lw + 1)
                        draw.line([(x, sy), (x, sy + sz)], fill=10, width=lw)
                        draw.line([(x + sz, sy), (x + sz, sy + sz)], fill=10, width=lw)
                    else:
                        draw.line([(x, sy), (x + sz // 2, sy + sz)], fill=10, width=lw)
                        draw.line([(x + sz, sy), (x + sz // 2, sy + sz)], fill=10, width=lw)
            x += step

    # 2. Fingering numbers (1-4) above staff (25% of staves, like Aday!)
    if rng.random() < 0.25 and top_y > 20:
        fy = max(4, top_y - rng.randint(16, 30))
        x = int(w * 0.16)
        while x < int(w * 0.90):
            if rng.random() < 0.45:
                draw.text((x, fy), rng.choice(["1", "2", "3", "4"]), fill=20)
            x += rng.randint(45, 85)

    # 3. Hairpin wedge below staff (20% of staves)
    if rng.random() < 0.20 and bot_y + 38 < h:
        hy = min(h - 16, bot_y + rng.randint(24, 42))
        x1 = int(w * rng.uniform(0.12, 0.45))
        x2 = min(w - 30, x1 + int(w * rng.uniform(0.18, 0.38)))
        if rng.random() < 0.5:  # crescendo <
            draw.line([(x1, hy), (x2, hy - 5)], fill=15, width=2)
            draw.line([(x1, hy), (x2, hy + 5)], fill=15, width=2)
        else:  # diminuendo >
            draw.line([(x1, hy - 5), (x2, hy)], fill=15, width=2)
            draw.line([(x1, hy + 5), (x2, hy)], fill=15, width=2)

    # 4. Occasional photocopy left-margin dark streak (10% of staves, teaches homr NOT to emit <staves>2!)
    if rng.random() < 0.10:
        sx = rng.randint(2, 16)
        sy1 = rng.randint(0, h // 4)
        sy2 = rng.randint(h // 2, h)
        draw.line([(sx, sy1), (sx + rng.randint(-1, 1), sy2)], fill=rng.randint(10, 60), width=rng.randint(2, 5))

    return out


DEGRADATION_PROFILES = [
    "harsh_1bit_inkbleed",
    "broken_toner_faded",
    "low_res_photocopy",
    "thick_press",
    "soft_scan",
    "clean_digital",
]


def degrade_like_kazakh_pdf(
    img: Image.Image, rng: random.Random, forced_profile: str | None = None
) -> Image.Image:
    """
    Apply realistic vintage Soviet/Kazakh sheet-music PDF degradation profiles:
      - harsh_1bit_inkbleed (Qosalqa / Aday stark 1-bit thick print)
      - broken_toner_faded (Sarzhaylau broken staff lines + uneven toner fade)
      - low_res_photocopy (downscale 120-160 DPI + upscale + hard threshold)
      - thick_press (heavy ink dilation + speckle dust)
      - soft_scan (grayscale scan with paper grain & blur)
      - clean_digital (modern engraved PDF)
    """
    gray = _draw_dombra_overlays(img.convert("L"), rng)
    h, w = gray.height, gray.width
    rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))

    # Slight scan rotation (-1.5 to +1.5 degrees)
    if rng.random() < 0.80:
        angle = rng.uniform(-1.5, 1.5)
        gray = gray.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=255)

    profile = forced_profile or rng.choices(
        DEGRADATION_PROFILES,
        weights=[0.30, 0.22, 0.18, 0.14, 0.10, 0.06],
        k=1,
    )[0]

    if profile == "harsh_1bit_inkbleed":
        # Classic Qosalqa / Aday look: slight ink spread -> blur -> crisp 1-bit threshold -> dust specks
        if rng.random() < 0.75:
            gray = gray.filter(ImageFilter.MinFilter(3))
        gray = gray.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.1)))
        arr = np.array(gray, dtype=np.float32)
        arr += rng_np.normal(0, rng.uniform(6.0, 14.0), arr.shape)
        thr = rng.uniform(155, 205)
        bin_arr = np.where(arr < thr, 0, 255).astype(np.uint8)
        # Random photocopy pepper specks
        specks = rng_np.random(bin_arr.shape) < rng.uniform(0.0003, 0.0012)
        bin_arr[specks] = 0
        return Image.fromarray(bin_arr, mode="L").convert("RGB")

    if profile == "broken_toner_faded":
        # Classic Sarzhaylau look: uneven horizontal/vertical toner fade + eroded/broken staff lines!
        gray = gray.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 0.9)))
        arr = np.array(gray, dtype=np.float32)
        # Smooth uneven illumination field (simulates uneven scanner lamp / faded toner bands)
        gx = np.linspace(0, 1, w)[None, :]
        gy = np.linspace(0, 1, h)[:, None]
        wave = (
            rng.uniform(18, 45) * np.sin(2 * np.pi * (rng.uniform(1.0, 3.5) * gx + rng.random()))
            + rng.uniform(12, 30) * np.cos(2 * np.pi * (rng.uniform(0.8, 2.5) * gy + rng.random()))
        )
        arr = arr + wave + rng_np.normal(0, rng.uniform(12.0, 22.0), arr.shape)
        # Higher threshold breaks thin staff lines into dashes just like Sarzhaylau!
        thr = rng.uniform(110, 155)
        bin_arr = np.where(arr < thr, 0, 255).astype(np.uint8)
        # Add sparse dust + micro horizontal dropouts
        specks = rng_np.random(bin_arr.shape) < rng.uniform(0.0005, 0.0018)
        bin_arr[specks] = 0
        return Image.fromarray(bin_arr, mode="L").convert("RGB")

    if profile == "low_res_photocopy":
        # Downscale to ~45-65% then upscale back + binarize -> chunky vintage scan edges
        scale = rng.uniform(0.45, 0.65)
        small = gray.resize((int(w * scale), max(32, int(h * scale))), Image.Resampling.BILINEAR)
        up = small.resize((w, h), Image.Resampling.BICUBIC)
        arr = np.array(up, dtype=np.float32) + rng_np.normal(0, rng.uniform(5.0, 12.0), (h, w))
        thr = rng.uniform(165, 200)
        bin_arr = np.where(arr < thr, 0, 255).astype(np.uint8)
        specks = rng_np.random(bin_arr.shape) < 0.0006
        bin_arr[specks] = 0
        return Image.fromarray(bin_arr, mode="L").convert("RGB")

    if profile == "thick_press":
        # Heavy bold print where close noteheads almost kiss (dense Soviet print)
        gray = gray.filter(ImageFilter.MinFilter(3))
        gray = gray.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.7, 1.3)))
        arr = np.array(gray, dtype=np.float32) + rng_np.normal(0, 8.0, (h, w))
        thr = rng.uniform(180, 215)
        bin_arr = np.where(arr < thr, 0, 255).astype(np.uint8)
        specks = rng_np.random(bin_arr.shape) < 0.0007
        bin_arr[specks] = 0
        return Image.fromarray(bin_arr, mode="L").convert("RGB")

    if profile == "soft_scan":
        gray = gray.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.2)))
        arr = np.array(gray, dtype=np.float32)
        arr = np.clip(arr * rng.uniform(0.86, 1.04) + rng.uniform(-14, 4) + rng_np.normal(0, 9.0, arr.shape), 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="L").convert("RGB")

    # clean_digital
    return gray.convert("RGB")


def render_xml_batch_to_pngs(xml_paths: list[str], png_dir: str, seed: int) -> None:
    os.makedirs(png_dir, exist_ok=True)
    spec_path = os.path.join(png_dir, "_render_spec.json")
    rng = random.Random(seed)
    spec = [
        {
            "xml": p,
            "png": os.path.join(png_dir, os.path.basename(p).replace(".musicxml", ".png")),
            "font": rng.choice(VEROVIO_FONTS),
            "scale": rng.choice(VEROVIO_SCALES),
        }
        for p in xml_paths
    ]
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec, f)

    render_py = r'''
import json, sys, verovio, cairosvg
spec = json.load(open(sys.argv[1]))
tk = verovio.toolkit()
ok = 0
for item in spec:
    tk.setOptions({
        "breaks": "none",
        "font": item["font"],
        "scale": item["scale"],
        "pageMarginTop": 38,
        "pageMarginBottom": 38,
        "pageMarginLeft": 22,
        "pageMarginRight": 22,
        "adjustPageHeight": True,
        "adjustPageWidth": True,
        "svgViewBox": True,
        "mnumInterval": 0,
    })
    tk.loadFile(item["xml"])
    svg = tk.renderToSVG(1)
    cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=item["png"], background_color="white", output_width=1400)
    ok += 1
    if ok % 200 == 0 or ok == len(spec):
        print(f"Verovio+CairoSVG rendered {ok}/{len(spec)} PNGs", flush=True)
'''
    env = dict(os.environ)
    env["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:" + env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    subprocess.run(
        ["uvx", "--python", "3.12", "--with", "verovio", "--with", "cairosvg", "python", "-c", render_py, spec_path],
        env=env,
        check=True,
    )
    os.remove(spec_path)


# Width of a printed line in staff spaces. Real mined staves: 5% 85, 50% 101, 95% 133. The renders of v8 and v13 were
# scaled to one width whatever they held, so short systems came out with notes two or three times too large.
LINE_WIDTHS = (88, 100, 112, 126, 142, 160)
MSCORE_FONTS = ("Finale Maestro", "Finale Maestro", "Leland", "Emmentaler", "Bravura", "Petaluma", "Gonville")
MSCORE_STYLE = """<?xml version="1.0"?><museScore version="4.50"><Style>
<pageWidth>{page:.3f}</pageWidth><pageHeight>5</pageHeight><pagePrintableWidth>{line:.3f}</pagePrintableWidth>
<pageEvenLeftMargin>0.2</pageEvenLeftMargin><pageOddLeftMargin>0.2</pageOddLeftMargin>
<pageEvenTopMargin>1</pageEvenTopMargin><pageOddTopMargin>1</pageOddTopMargin>
<spatium>1.75</spatium><musicalSymbolFont>{font}</musicalSymbolFont><showMeasureNumber>0</showMeasureNumber>
<lastSystemFillLimit>0</lastSystemFillLimit><minMeasureWidth>4</minMeasureWidth>
<showHeader>0</showHeader><showFooter>0</showFooter><hideInstrumentNameIfOneInstrument>1</hideInstrumentNameIfOneInstrument>
</Style></museScore>"""


def _finish_render(im: Image.Image, rng: random.Random) -> Image.Image:
    """Crop to the ink, scale to the training width and leave a margin like the crops of real staves."""
    if im.mode in ("RGBA", "LA"):
        white = Image.new("RGBA", im.size, "white")
        white.alpha_composite(im.convert("RGBA"))
        im = white
    im = im.convert("L")
    ys, xs = np.where(np.array(im) < 200)
    im = im.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    side, height = 1400 - rng.randint(24, 70), 0
    im = im.resize((side, max(20, round(im.height * side / im.width))), Image.LANCZOS)
    top, bottom = rng.randint(22, 60), rng.randint(16, 46)
    height = im.height + top + bottom
    page = Image.new("L", (1400, height), 255)
    page.paste(im, (rng.randint(8, 1400 - side - 8), top))
    return page


def render_book_like(xml_paths: list[str], png_dir: str, seed: int, mscore_share: float = 0.75) -> dict[str, str]:
    """
    Print each system on one full line, note size as in the books, half by MuseScore and half by Verovio.
    Returns {file name: program}. A system that does not fit on a line is tried again on a longer one.
    """
    rng = random.Random(seed)
    os.makedirs(png_dir, exist_ok=True)
    done: dict[str, str] = {}
    start = {p: rng.choices(range(len(LINE_WIDTHS)), weights=[22, 26, 22, 14, 10, 6])[0] for p in xml_paths}
    use_mscore = {p for p in xml_paths if rng.random() < mscore_share} if shutil.which("mscore") else set()
    tmp = os.path.join(png_dir, "_tmp")
    os.makedirs(tmp, exist_ok=True)
    font_of = {p: rng.choice(MSCORE_FONTS) for p in xml_paths}
    for p in use_mscore:  # MuseScore does not draw a slur to a grace note, so the label must not have it either
        tree = ET.parse(p)
        for notations in tree.getroot().iter("notations"):
            for sl in [x for x in notations.findall("slur") if x.get("number") == "5"]:
                notations.remove(sl)
        tree.write(p, encoding="utf-8", xml_declaration=True)
    for level in range(len(LINE_WIDTHS)):
        for font in sorted(set(MSCORE_FONTS)):
            todo = [p for p in sorted(use_mscore) if p not in done and font_of[p] == font and start[p] <= level]
            if not todo:
                continue
            line = LINE_WIDTHS[level] * 1.75 / 25.4
            style, job = os.path.join(tmp, "s.mss"), os.path.join(tmp, "job.json")
            with open(style, "w", encoding="utf-8") as f:
                f.write(MSCORE_STYLE.format(page=line + 0.4, line=line, font=font))
            with open(job, "w", encoding="utf-8") as f:
                json.dump([{"in": p, "out": os.path.join(tmp, os.path.basename(p)[:-9] + ".png")} for p in todo], f)
            subprocess.run(["mscore", "-S", style, "-T", "10", "-r", "300", "-j", job], capture_output=True, check=False)
            for p in todo:
                stem = os.path.basename(p)[:-9]
                pages = sorted(glob.glob(os.path.join(tmp, stem + "-*.png")))
                if len(pages) == 1:
                    with Image.open(pages[0]) as im:
                        if im.height < 0.45 * im.width and im.width > 0.8 * line * 300 and _one_staff(im):
                            _finish_render(im, rng).save(os.path.join(png_dir, stem + ".png"))
                            done[p] = "mscore " + font
                for f in pages:
                    os.remove(f)
    rest = [p for p in xml_paths if p not in done]
    render_py = r"""
import json, sys, verovio, cairosvg
spec = json.load(open(sys.argv[1]))
tk = verovio.toolkit()
for item in spec:
    for width in item["widths"]:
        tk.setOptions({"breaks": "auto", "font": item["font"], "scale": 60, "pageWidth": int(width * 18), "pageHeight": 3000, "adjustPageHeight": True,
                       "minLastJustification": 0.0, "pageMarginTop": 40, "pageMarginBottom": 40, "pageMarginLeft": 10, "pageMarginRight": 10,
                       "svgViewBox": True, "mnumInterval": 0, "header": "none", "footer": "none"})
        tk.loadFile(item["xml"])
        svg = tk.renderToSVG(1)
        if tk.getPageCount() == 1 and svg.count('class="system"') == 1:
            break
    cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=item["png"], background_color="white", output_width=1900)
"""
    spec = [{"xml": p, "png": os.path.join(tmp, os.path.basename(p)[:-9] + ".png"), "font": rng.choice(["Leipzig", "Bravura"]),
             "widths": list(LINE_WIDTHS[start[p]:]) + [190, 230]} for p in rest]
    if spec:
        with open(os.path.join(tmp, "v.json"), "w", encoding="utf-8") as f:
            json.dump(spec, f)
        env = dict(os.environ)
        env["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:" + env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
        subprocess.run(["uvx", "--python", "3.12", "--with", "verovio", "--with", "cairosvg", "python", "-c", render_py, os.path.join(tmp, "v.json")],
                       env=env, check=True, stderr=subprocess.DEVNULL)
        for item in spec:
            with Image.open(item["png"]) as im:
                _finish_render(im, rng).save(os.path.join(png_dir, os.path.basename(item["png"])))
            done[item["xml"]] = "verovio"
    shutil.rmtree(tmp)
    return {os.path.basename(p): v for p, v in done.items()}


def _one_staff(im: Image.Image) -> bool:
    """Exactly five long dark rows groups: one staff line system, not two."""
    white = Image.new("RGBA", im.size, "white")
    white.alpha_composite(im.convert("RGBA"))
    dark = (np.array(white.convert("L")) < 140).mean(1) > 0.6
    return int((dark[1:] & ~dark[:-1]).sum() + dark[0]) == 5


def build_training_pack(
    out_dir: str,
    num_synthetic: int = 1200,
    seed: int = 42,
    zip_path: str | None = None,
    dynamic_mode: bool = False,
    noisy_student_dir: str | None = None,
    allow_leaks: bool = False,
    recombine_ratio: float = 0.25,
    curriculum: bool = False,
    realistic: bool = False,
    hard: bool = False,
    extra_gold_dir: str | None = None,
    val_only_dir: str | None = None,
    val_only_count: int = 0,
    val_only_exclude: set[int] | None = None,
) -> dict:
    rng = random.Random(seed)
    split_cfg = dataset_split.load_split_config()
    test_piece_ids = dataset_split.locked_test_piece_ids(split_cfg)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    synth_xml_dir = os.path.join(out_dir, "synthetic", "musicxml")
    synth_png_dir = os.path.join(out_dir, "synthetic", "images")
    real_xml_dir = os.path.join(out_dir, "real_gold", "musicxml")
    real_png_dir = os.path.join(out_dir, "real_gold", "images")
    ns_xml_dir = os.path.join(out_dir, "noisy_student", "musicxml")
    ns_png_dir = os.path.join(out_dir, "noisy_student", "images")
    for d in (synth_xml_dir, synth_png_dir, real_xml_dir, real_png_dir, ns_xml_dir, ns_png_dir):
        os.makedirs(d, exist_ok=True)

    # Bundle authentic real Kazakh book paper/scanner textures when present
    tex_src_dir = os.path.join(REPO_ROOT, "omr_training", "real_book_textures")
    tex_rel_paths: list[str] = []
    if os.path.isdir(tex_src_dir):
        tex_dst_dir = os.path.join(out_dir, "textures")
        os.makedirs(tex_dst_dir, exist_ok=True)
        for tp in sorted(glob.glob(os.path.join(tex_src_dir, "*.png"))):
            dst_tp = os.path.join(tex_dst_dir, os.path.basename(tp))
            shutil.copy2(tp, dst_tp)
            tex_rel_paths.append(f"textures/{os.path.basename(tp)}")

    # 1. Copy verified real gold samples from dombra_dataset/, EXCEPT locked test pieces
    #    (benchmarks/eval_split.json). Test staves are kept aside for the leak check below.
    real_records = []
    test_gold_xmls: list[str] = []
    held_out_gold = 0
    manifest = os.path.join(GOLD_DATASET_DIR, "manifest.jsonl")
    if os.path.isfile(manifest):
        with open(manifest, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                src_i = os.path.join(GOLD_DATASET_DIR, rec["imageRelPath"])
                src_x = os.path.join(GOLD_DATASET_DIR, rec["musicxmlRelPath"])
                piece_id = rec.get("pieceId", "unknown")
                is_test = piece_id in test_piece_ids or dataset_split.title_matches_test_piece(
                    rec.get("title", ""), split_cfg
                )
                if is_test:
                    held_out_gold += 1
                    if os.path.isfile(src_x):
                        test_gold_xmls.append(src_x)
                    continue
                if os.path.isfile(src_i) and os.path.isfile(src_x):
                    sid = rec["sampleId"]
                    shutil.copy2(src_i, os.path.join(real_png_dir, f"{sid}.png"))
                    shutil.copy2(src_x, os.path.join(real_xml_dir, f"{sid}.musicxml"))
                    real_records.append({
                        "sampleId": sid,
                        "pieceId": piece_id,
                        "source": "real_gold",
                        "image": f"real_gold/images/{sid}.png",
                        "musicxml": f"real_gold/musicxml/{sid}.musicxml",
                    })
    # 1a. More human-checked real staves in the same layout as dombra_dataset (omr_review_app/check/train_gold)
    if extra_gold_dir:
        with open(os.path.join(extra_gold_dir, "manifest.jsonl"), "r", encoding="utf-8") as f:
            for rec in (json.loads(line) for line in f if line.strip()):
                if dataset_split.title_matches_test_piece(rec.get("title", ""), split_cfg, include_mining_excludes=True):
                    raise SystemExit(f"{rec['sampleId']} is a locked test piece")
                sid = rec["sampleId"]
                shutil.copy2(os.path.join(extra_gold_dir, rec["imageRelPath"]), os.path.join(real_png_dir, f"{sid}.png"))
                shutil.copy2(os.path.join(extra_gold_dir, rec["musicxmlRelPath"]), os.path.join(real_xml_dir, f"{sid}.musicxml"))
                real_records.append({"sampleId": sid, "pieceId": rec["pieceId"], "source": "real_gold",
                                     "image": f"real_gold/images/{sid}.png", "musicxml": f"real_gold/musicxml/{sid}.musicxml"})
    print(f"[split] Held out {held_out_gold} gold staves of locked test pieces {sorted(test_piece_ids)}", flush=True)

    # 1b. Copy leak-free mined real Kazakh staves (Noisy-Student self-training) when provided
    ns_records = []
    if noisy_student_dir and os.path.isdir(noisy_student_dir):
        ns_manifest = os.path.join(noisy_student_dir, "manifest.jsonl")
        if os.path.isfile(ns_manifest):
            with open(ns_manifest, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    src_i = os.path.join(noisy_student_dir, rec["imageRelPath"])
                    src_x = os.path.join(noisy_student_dir, rec["musicxmlRelPath"])
                    if os.path.isfile(src_i) and os.path.isfile(src_x):
                        sid = rec["sampleId"]
                        shutil.copy2(src_i, os.path.join(ns_png_dir, f"{sid}.png"))
                        shutil.copy2(src_x, os.path.join(ns_xml_dir, f"{sid}.musicxml"))
                        ns_records.append({
                            "sampleId": sid,
                            "pieceId": f"ns_{rec.get('page', sid).split('-')[0]}",
                            "teacherAgreement": rec.get("teacherAgreement"),
                            "source": "noisy_student_real",
                            "image": f"noisy_student/images/{sid}.png",
                            "musicxml": f"noisy_student/musicxml/{sid}.musicxml",
                        })

    # 1c. Extra real staves used only for validation (kuis that are not in the training data)
    val_only_records = []
    if val_only_dir and val_only_count > 0:
        trained_kuis = {r["pieceId"] for r in ns_records}
        with open(os.path.join(val_only_dir, "manifest.jsonl"), "r", encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()]
        by_kui: dict[str, list[dict]] = {}
        for rec in recs:
            kui = f"ns_{rec['page'].split('-')[0]}"
            if kui not in trained_kuis and int(kui.split("k")[-1]) not in (val_only_exclude or set()):
                by_kui.setdefault(kui, []).append(rec)
        picker = random.Random(seed + 2)
        order = sorted(by_kui)
        picker.shuffle(order)
        for kui in order[:val_only_count]:  # one staff per kui, so many books are covered
            rec = picker.choice(by_kui[kui])
            sid = rec["sampleId"]
            shutil.copy2(os.path.join(val_only_dir, rec["imageRelPath"]), os.path.join(ns_png_dir, f"{sid}.png"))
            shutil.copy2(os.path.join(val_only_dir, rec["musicxmlRelPath"]), os.path.join(ns_xml_dir, f"{sid}.musicxml"))
            val_only_records.append({
                "sampleId": sid,
                "pieceId": kui,
                "source": "real_val_only",
                "image": f"noisy_student/images/{sid}.png",
                "musicxml": f"noisy_student/musicxml/{sid}.musicxml",
            })

    # 2. Generate synthetic Kazakh dombra MusicXMLs
    #    - 80% procedural tökpe + shertpe Kazakh dombra systems (incl. 4/4<->2/4 switches & dense 16th double-stops)
    #    - 20% re-rendered copies of real verified gold MusicXMLs with fresh fonts & dynamic PDF-twin scans
    #      (the pool only holds non-test gold: locked test pieces were never copied into real_xml_dir)
    #    - `recombine_ratio` new systems recombined from complete real measures (non-test gold plus
    #      noisy-student staves that passed the two-teacher agreement gate), so the model sees real
    #      melodic material in new contexts instead of only the hand-written motif templates
    synth_xmls = []
    real_xml_pool = sorted(glob.glob(os.path.join(real_xml_dir, "*.musicxml")))
    agreed_ns_xmls = [
        os.path.join(out_dir, r["musicxml"]) for r in ns_records if r.get("teacherAgreement") is not None
    ]
    measure_pool = (
        build_real_measure_pool(real_xml_pool + agreed_ns_xmls) if (recombine_ratio > 0 or curriculum or realistic or hard) else {}
    )
    levels: dict[int, int] = {}
    n_recombined = 0
    # Some hand-written motif templates were modelled on Qosalqa bars; redraw any generated system
    # that shares two consecutive measures with a locked test staff instead of failing the build.
    gen_guard = dataset_split.LeakDetector(test_gold_xmls) if test_gold_xmls else None
    n_redrawn = 0
    for i in range(1, num_synthetic + 1):
        p = os.path.join(synth_xml_dir, f"synth_{i:05d}.musicxml")
        r = rng.random()
        root = None
        if curriculum or realistic or hard:
            level = rng.choices([1, 2, 3], weights=[0.34, 0.33, 0.33], k=1)[0]
            for _attempt in range(20):
                root = (
                    generate_hard_system_xml(rng, measure_pool) if hard
                    else generate_realistic_system_xml(rng, measure_pool) if realistic
                    else generate_curriculum_system_xml(rng, measure_pool, level)
                )
                if gen_guard is None or gen_guard.check_root(root) is None:
                    break
                n_redrawn += 1
            levels[i] = level
            ET.ElementTree(root).write(p, encoding="utf-8", xml_declaration=True)
        elif real_xml_pool and r < 0.20:
            shutil.copy2(rng.choice(real_xml_pool), p)
        else:
            use_recombined = bool(measure_pool) and r < 0.20 + recombine_ratio
            from_real = False
            for _attempt in range(20):
                root = generate_recombined_system_xml(rng, measure_pool) if use_recombined else None
                from_real = root is not None
                if root is None:
                    root = generate_synthetic_system_xml(rng)
                if gen_guard is None or gen_guard.check_root(root) is None:
                    break
                n_redrawn += 1
            n_recombined += int(from_real)
            ET.ElementTree(root).write(p, encoding="utf-8", xml_declaration=True)
        synth_xmls.append(p)

    # 3. Render all synthetic MusicXMLs -> PNGs via Verovio
    if synth_xmls:
        if hard:
            engravers = render_book_like(synth_xmls, synth_png_dir, seed=seed)
            print("Engraved by", {k: sum(v == k for v in engravers.values()) for k in sorted(set(engravers.values()))}, flush=True)
        else:
            render_xml_batch_to_pngs(synth_xmls, synth_png_dir, seed=seed)
        for idx, p in enumerate(synth_xmls, 1):
            png_p = os.path.join(synth_png_dir, os.path.basename(p).replace(".musicxml", ".png"))
            with Image.open(png_p) as im:
                if dynamic_mode:
                    out_im = _draw_dombra_overlays(im.convert("L"), rng)
                else:
                    out_im = degrade_like_kazakh_pdf(im, rng)
            out_im.save(png_p, optimize=True)
            if idx % 500 == 0 or idx == len(synth_xmls):
                mode_lbl = "Overlay-prepped clean" if dynamic_mode else "Degraded"
                print(f"{mode_lbl} {idx}/{len(synth_xmls)} synthetic PNGs", flush=True)

    synth_records = [
        {
            "sampleId": f"synth_{i:05d}",
            "source": "synthetic",
            "image": f"synthetic/images/synth_{i:05d}.png",
            "musicxml": f"synthetic/musicxml/synth_{i:05d}.musicxml",
            **({"difficulty": levels[i]} if i in levels else {}),
        }
        for i in range(1, num_synthetic + 1)
    ]

    # 4. Content leak check: no training MusicXML may copy or share two consecutive measures with a
    #    locked test staff. Fails the build unless allow_leaks=True.
    leaks: list[dict] = []
    if test_gold_xmls:
        detector = dataset_split.LeakDetector(test_gold_xmls)
        for rec in real_records + ns_records + val_only_records + synth_records:
            hit = detector.check(os.path.join(out_dir, rec["musicxml"]))
            if hit:
                leaks.append({"sampleId": rec["sampleId"], "source": rec["source"], "matches": os.path.basename(hit)})
    if leaks:
        print(f"[split] LEAK CHECK FAILED: {len(leaks)} training samples overlap locked test pieces, e.g. {leaks[:3]}", flush=True)
        if not allow_leaks:
            raise SystemExit("Refusing to build a training pack that overlaps the locked test set (use --allow-leaks to override).")
    else:
        print(f"[split] Leak check passed against {len(test_gold_xmls)} locked test staves", flush=True)

    meta = {
        "seed": seed,
        "evalSplit": {
            "config": os.path.relpath(dataset_split.SPLIT_CONFIG_PATH, REPO_ROOT),
            "lockedTestPieces": sorted(test_piece_ids),
            "heldOutGoldStaves": held_out_gold,
            "leaksFound": len(leaks),
        },
        "generatorVersion": "v4_noisy_student_dynamic_pdf_twin" if ns_records else ("v3_dynamic_pdf_twin" if dynamic_mode else "v2_pdf_twin"),
        "dynamicDegrade": dynamic_mode,
        "textures": tex_rel_paths,
        "realGoldCount": len(real_records),
        "noisyStudentCount": len(ns_records),
        "syntheticCount": len(synth_records),
        "syntheticRecombinedFromRealMeasures": n_recombined,
        "syntheticRedrawnForTestOverlap": n_redrawn,
        "curriculum": (
            {str(lv): sum(1 for v in levels.values() if v == lv) for lv in (1, 2, 3)} if levels else None
        ),
        "realisticMix": realistic,
        "hardMix": hard,
        "realValOnlyCount": len(val_only_records),
        "realMeasurePoolSize": sum(len(v) for v in measure_pool.values()),
        "samples": real_records + ns_records + val_only_records + synth_records,
    }
    with open(os.path.join(out_dir, "pack_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    if zip_path:
        os.makedirs(os.path.dirname(os.path.abspath(zip_path)), exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root_d, _, files in os.walk(out_dir):
                for fn in sorted(files):
                    fp = os.path.join(root_d, fn)
                    zf.write(fp, os.path.relpath(fp, out_dir))

    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PDF-Twin Kazakh Dombra training pack for homr")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "omr_training", "build_pack"))
    parser.add_argument("--num-synthetic", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--zip", dest="zip_path", default=os.path.join(REPO_ROOT, "omr_training", "dombra_train_pack.zip"))
    parser.add_argument("--dynamic", action="store_true", help="Keep clean overlay PNGs for on-the-fly GPU-epoch degradation")
    parser.add_argument("--noisy-student-dir", default=None, help="Directory with mined leak-free Noisy-Student real Kazakh staves")
    parser.add_argument("--allow-leaks", action="store_true", help="Build even if training samples overlap the locked test set (not for releases)")
    parser.add_argument(
        "--curriculum", action="store_true",
        help="Generate synthetic systems at difficulty levels 1-3 (grace notes, irregular meters) for curriculum training",
    )
    parser.add_argument(
        "--realistic", action="store_true",
        help="Synthetic systems with the grace, tuplet and meter shares of real staves plus dynamics (v13); damage levels as in --curriculum",
    )
    parser.add_argument("--hard", action="store_true", help="Synthetic systems aimed at the errors on real pages (v14)")
    parser.add_argument("--extra-gold-dir", default=None, help="Human-checked real staves to add (manifest.jsonl, images, musicxml)")
    parser.add_argument("--val-only-dir", default=None, help="Mined real staves to use only for validation (kuis not in --noisy-student-dir)")
    parser.add_argument("--val-only-count", type=int, default=0)
    parser.add_argument("--val-only-exclude", default="", help="Comma-separated kui ids that must stay out of validation (real test pages)")
    parser.add_argument(
        "--recombine-ratio", type=float, default=0.25,
        help="Share of synthetic systems recombined from complete real measures (0 disables)",
    )
    args = parser.parse_args()

    meta = build_training_pack(
        args.out_dir,
        num_synthetic=args.num_synthetic,
        seed=args.seed,
        zip_path=args.zip_path,
        dynamic_mode=args.dynamic,
        noisy_student_dir=args.noisy_student_dir,
        allow_leaks=args.allow_leaks,
        recombine_ratio=args.recombine_ratio,
        curriculum=args.curriculum,
        realistic=args.realistic,
        hard=args.hard,
        extra_gold_dir=args.extra_gold_dir,
        val_only_dir=args.val_only_dir,
        val_only_count=args.val_only_count,
        val_only_exclude={int(x) for x in args.val_only_exclude.split(",") if x.strip()},
    )
    zsz = os.path.getsize(args.zip_path) // 1024 if args.zip_path and os.path.exists(args.zip_path) else 0
    print(f"Built training pack ({meta['generatorVersion']}): real_gold={meta['realGoldCount']}, noisy_student={meta['noisyStudentCount']}, synthetic={meta['syntheticCount']}, textures={len(meta['textures'])} -> {args.zip_path} ({zsz} KB)")


if __name__ == "__main__":
    main()
