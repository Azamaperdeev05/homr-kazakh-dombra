#!/usr/bin/env python3
"""
What the scan really says in the bars that model v13 misread, written down by Claude from enlarged scans (2026-12-22).

One line per bar: voices are separated by "|"; a note is PITCH[+PITCH]:LENGTH in quarters, `T` is an eighth and `t` a
16th of a triplet; `r` is a rest, `s` an empty place, `~` a grace note (`~E-5` if its pitch is legible); [ ] is a beam.
Bars that were read right are not listed: their truth is the reading in queue.json. UNREADABLE bars are left out.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction as F

T1 = "G4:1 A4:.5 r:.5 [B-4:.5 A4:.5] B-4:.5 r:.5 | G4:1 G4:.5 s:.5 G4:1 G4:.5 s:.5"
SEI = "[A4:.25 A4:.25 A4:.25 A4:.25] [A4+F4:.5 A4+E4:.5] [A4:.5 A4:.5] A4+{}:1 | [D4:.25 D4:.25 D4:.25 G4:.25] s:1 [D4:.5 E4:.25 F4:.25] s:1"
SWING = "D5:.5 ~ r:.5 D5:.5 r:.5 D5:.5 ~ r:.5 D5:.5 r:.5 | r:.5 D4:.5 r:.5 G3:.5 r:.5 D4:.5 r:.5 G3:.5"
TRUTH = {
    # exam
    "k0004_s06:4": "[E5+D4:.5 E5+D4:.5] [E5+D4:.5 F5+C5:.5] [G5+C5:.5 G5+C5:.5] C5+G4:1",
    "k0004_s10:1": "[G4+D4:.5 G4+D4:.5] [G4+D4:.5 G4+D4:.5] [D6+D4:.5 D6+D4:.5] D6+D4:1",
    "k0178_s06:1": "[E5+C5:.5 E5+C5:.25 D5+B4:.25] [E5+C5:.25 F#5+C5:.25 E5+C5:.5]",
    "k0178_s06:2": "[D5+B4:.5 D5+B4:.25 B4+G4:.25] [D5+B4:.25 E5+B4:.25 D5+B4:.5]",
    "k0282_s02:3": "[C5+G4:.25 A4+G4:.25] [B-4+G4:.25 C5+G4:.25] [D5+A4:.25 ~E-5 D5+A4:.75]",
    "k0282_s03:4": "[D5:.25 E5:.25 F5:.5] [F5:.5 F5:.25 F5:.25] [F5:.25 F5:.25 F5:.5] | [A4:.25 A4:.25 B-4:.5] [B-4:.5 B-4:.25 C5:.25] [B-4:.25 C5:.25 B-4:.5]",
    "k1464_s08:5": "[D5+A4:.5 C5:.5 B4:.5 D5+A4:.5]",
    "k1464_s12:2": "[G4+D4:.75 D5+G4:.25] [D5+G4:.5 D5+G4:.5]",
    "k1752_s07:1": "A4+D4:1 ~ A4+E4:1 ~ A4+D4:1 ~ A4+E4:1 ~",
    "k1752_s07:2": "A4+D4:1 ~ A4+E4:1 ~ A4+D4:1 ~ [A4+E4:.5 A4+E4:.5]",
    "k1752_s07:3": "A4+D4:1 ~ A4+E4:1 ~ A4+D4:1 ~ A4+E4:1 ~",
    "k1752_s07:5": "A4+D4:1 ~ A4+E4:1 ~ A4+D4:1 [A4+E4:.5 A4+E4:.5]",
    "k1752_s07:6": "A4+D4:1 ~ A4+E4:1 ~ A4+D4:1 [A4+E4:.5 A4+E4:.5]",
    "k1752_s09:3": "A4+D4:1 ~ [B-4+F4:.5 B-4+F4:.5] [C5+G4:.5 C5+G4:.5] [D5+A4:.5 E5+A4:.5]",
    "k2225_s01:1": "[G4:.5 G4:.5] [G4:.5 B4:.5] ~ | [G4:.5 G4:.5] [G4:.25 A4:.25] s:.5",
    "k2225_s01:2": "[B4:.5 ~ B4:.5] ~ [B4:.5 ~ B4:.5] ~ [B4:.5 ~ B4:.5] ~",
    "k2225_s01:3": "[B4:.25 A4:.25 B4:.25 C5:.25] [B4:.5 ~ B4:.5] ~",
    "k2225_s01:4": "[B4:.25 A4:.25 B4:.25 C5:.25] [B4:.5 ~ B4:.5] ~",
    "k2225_s08:3": "[B4:.5 ~ B4:.25 A4:.25] [D5+G4:.5 D5+G4:.5 D5+G4:.5 D5+G4:.5]",
    "k2225_s08:4": "[A4:.5 B4:.5] ~ [C5:.5 E5:.5] [E5:.25 D5:.25 B4:.25 A4:.25]",
    "k2276_s02:1": "G5:.5 r:.5 G5:.5 r:.5 | r:.5 D4:.5 r:.5 G3:.5",
    "k2276_s02:5": "D5:.5 r:.5 F#5:.5 r:.5 E5:.5 r:.5 | r:.5 G3:.5 r:.5 D4:.5 r:.5 G3:.5",
    "k2276_s02:7": SWING,
    "k2276_s07:1": "[G5+D4+G3:.25 A5+D4+G3:.5] [G5+D4+G3:.5 A5+D4+G3:.5 A5+D4+G3:.75]",
    "k2276_s07:2": "[B5+D4+G3:.5 B5+D4+G3:.25 A5+D4+G3:.25] [G5+D4+G3:.5 G5+D4+G3:.5] ~",
    "k2276_s07:4": SWING,
    "k2681_s01:4": "A4:TT A4:T [B4+D4:.5 B4+D4:.5] | [D4:T. G4:t D4:T] s:1",
    # train
    "k1801_s08:3": "[A5:.5 B5:.5] C6+C4:1 [A5:T B5:T C6:T] B5+C4:1",
    "k0229_s04:1": "r:1.5 C5:.5 [D5:.5 C5:.5 D5:.5] D5:1 D5:.5 | [D4:.5 G4:.5 B-4:.5 B-4:.5] [B-4:.5 B-4:.5 B-4:.5] B-4:1 B-4:.5",
    "k0229_s07:3": "r:1.5 r:1.5 | [D4:.5 F4:.5 G4:.5] A4:1.5",
    "k0229_s07:4": "r:1 r:1 r:1 | [A4:.5 G4:.5] [B-4:.5 A4:.5] [G4:.5 F#4:.5]",
    "k0309_s02:1": T1,
    "k0309_s02:3": T1,
    "k0309_s09:1": "C5:1 B-4:.5 r:.5 A4:1 A4:.5 r:.5 | A4:1 G4:.5 s:.5 G4:1 G4:.5 s:.5",
    "k0309_s09:2": T1,
    "k0309_s09:5": "E5+A4:1 E5+A4:.5 r:.5 D5+A4:1 ~E-5 D5+A4:.5 r:.5",
    "k1214_s02:2": "A4+D4:1 A4+D4:.5 B-4+F4:1 B-4+F4:.5",
    "k1580_s01:1": SEI.format("E4"),
    "k1580_s01:2": SEI.format("D4"),
    "k1580_s01:3": "[B4+G4:.25 B4+G4:.25 B4+G4:.5] [C5+A4:.5 D5+A4:.5] [C5+A4:.5 B4+G4:.5] A4+D4:1",
    "k2263_s07:3": "[E5:T F5:T G5:T] [A5:t A5:t A5:t A5:t A5:t A5:t] [A5:t A5:t A5:t A5:t A5:t A5:t] A5:1 | "
                   "[C5:T C5:T D5:T] [D5:t D5:t D5:t E5:t E5:t E5:t] [D5:t D5:t D5:t E5:t E5:t E5:t] D5:1",
    "k3259_s06:5": "[G4:.5 G4:.5 G4:.5] [G4:.5 G4:.5 G4:.5] | [D4:.5 C5:.5 C5:.5] [C5:.5 C5:.5 C5:.5]",
    "k3259_s06:6": "[G4:.5 G4:.5 G4:.5] [G4:.5 G4:.5 G4:.5] | [D4:.5 C5:.5 C5:.5] [C5:.5 C5:.5 C5:.5]",
    "k3259_s07:3": "[G4:.5 G4:.5 E5:.25 F5:.25] [G5:.5 G5:.5 G5:.5] | [C5:.5 D5:.5 C5:.5] [C5:.5 C5:.5 C5:.5]",
}
UNREADABLE = {"k0178_s07:1", "k1752_s07:4", "k1752_s09:1", "k1752_s09:2", "k2276_s02:2"}  # faded, or two bars in one
LENGTH = {"T": F(1, 3), "t": F(1, 6), "TT": F(2, 3), "T.": F(1, 2)}
SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _pitch(s: str) -> tuple[str, int, int]:
    return s[0], {"#": 1, "-": -1}.get(s[1], 0), int(s[-1])


def voices(text: str) -> list[list[dict]]:
    out = []
    for v in text.split("|"):
        seq, beam = [], 0
        for tok in v.replace("[", " [ ").replace("]", " ] ").split():
            if tok == "[":
                beam = 1
            elif tok == "]":
                last = [e for e in seq if e["kind"] == "note"][-1]
                last["beam"] = "end" if last.get("beam") == "continue" else None
                beam = 0
            elif tok[0] == "~":
                seq.append({"kind": "grace", "pitches": [_pitch(tok[1:])] if len(tok) > 1 else [], "dur": F(0)})
            else:
                what, length = tok.split(":")
                dur = LENGTH.get(length) or F(length)
                e = {"kind": {"r": "rest", "s": "space"}.get(what, "note"), "pitches": [] if what in "rs" else [_pitch(p) for p in what.split("+")],
                     "dur": dur, "len": length}
                if e["kind"] == "note" and beam:
                    e["beam"] = "begin" if beam == 1 else "continue"
                    beam = 2
                seq.append(e)
        out.append(seq)
    return out


def midi(p: tuple[str, int, int]) -> int:
    return SEMI[p[0]] + p[1] + 12 * (p[2] + 1)


def notes(text: str) -> tuple[Counter, int]:
    """Sounding notes as in score_kuis.read_bars (unisons counted once) and the number of grace notes."""
    found, graces = set(), 0
    for seq in voices(text):
        t = F(0)
        for e in seq:
            graces += e["kind"] == "grace"
            for p in e["pitches"] if e["kind"] == "note" else []:
                found.add((t, midi(p), e["dur"]))
            t += e["dur"]
    return Counter(found), graces


TYPES = {F(4): "whole", F(3): "half.", F(2): "half", F(3, 2): "quarter.", F(1): "quarter", F(3, 4): "eighth.", F(1, 2): "eighth", F(1, 4): "16th"}
TUPLET = {"T": "eighth", "t": "16th", "TT": "quarter", "T.": "eighth."}


def measure(text: str, divisions: int = 12) -> ET.Element:
    m = ET.Element("measure")
    all_voices = voices(text)
    for seq in all_voices:  # homr's label reader ignores a time-modification outside of a <tuplet>
        run, first = F(0), None
        for e in seq:
            if e.get("len") in TUPLET:
                first = first or e
                run += e["dur"]
                if (run * 2).denominator == 1 and run > F(1, 4) and (run.denominator == 1 or e["len"] == "t"):
                    first["tuplet"], e["tuplet"] = "start", "stop"
                    run, first = F(0), None
        assert first is None, text
    for n, seq in enumerate(all_voices, 1):
        for e in seq:
            d = e["dur"] * divisions
            assert d.denominator == 1, text
            if e["kind"] == "space":
                ET.SubElement(ET.SubElement(m, "forward"), "duration").text = str(d)
                continue
            for k, p in enumerate(e["pitches"] or [None]):
                x = ET.SubElement(m, "note")
                if e["kind"] == "grace":
                    ET.SubElement(x, "grace", {"slash": "yes"})
                if k:
                    ET.SubElement(x, "chord")
                if p:
                    q = ET.SubElement(x, "pitch")
                    ET.SubElement(q, "step").text = p[0]
                    if p[1]:
                        ET.SubElement(q, "alter").text = str(p[1])
                    ET.SubElement(q, "octave").text = str(p[2])
                else:
                    ET.SubElement(x, "rest")
                if e["kind"] != "grace":
                    ET.SubElement(x, "duration").text = str(d)
                ET.SubElement(x, "voice").text = str(n)
                kind = "eighth" if e["kind"] == "grace" else TUPLET.get(e["len"]) or TYPES[e["dur"]]
                ET.SubElement(x, "type").text = kind.rstrip(".")
                if kind.endswith("."):
                    ET.SubElement(x, "dot")
                if e.get("len") in TUPLET:
                    tm = ET.SubElement(x, "time-modification")
                    ET.SubElement(tm, "actual-notes").text = "3"
                    ET.SubElement(tm, "normal-notes").text = "2"
                if e["kind"] == "note":
                    ET.SubElement(x, "stem").text = "down" if n == 2 or (len(all_voices) == 1 and p[2] >= 5) else "up"
                if e.get("tuplet") and not k:
                    ET.SubElement(ET.SubElement(x, "notations"), "tuplet", {"type": e["tuplet"]})
                if e.get("beam") and not k:
                    ET.SubElement(x, "beam", {"number": "1"}).text = e["beam"]
        if n < len(all_voices):
            ET.SubElement(ET.SubElement(m, "backup"), "duration").text = str(int(sum(e["dur"] for e in seq) * divisions))
    return m


if __name__ == "__main__":
    for key, text in TRUTH.items():
        lengths = {sum((e["dur"] for e in seq), F(0)) for seq in voices(text)}
        assert len(lengths) == 1, (key, lengths)
        measure(text)
        print(key, "beats", lengths.pop(), "notes", sum(notes(text)[0].values()), "grace", notes(text)[1])
