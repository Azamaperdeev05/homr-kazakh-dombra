#!/usr/bin/env python3
"""
A corrected copy of 8 locked test staves: 27 printed grace notes (the gold has 4 of them, 2 at a wrong pitch) and the
three printed triplets of qosalqa_homr_sys_06. Read from enlarged scans by Claude on 2026-12-23, not yet confirmed by a
musician, so `dombra_dataset` itself is not changed and results are reported against both.

Run: python3 benchmarks/gold_corrections.py    (writes benchmarks/gold_corrected/*.musicxml)
"""

from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SRC, OUT = os.path.join(REPO, "dombra_dataset", "musicxml"), os.path.join(HERE, "gold_corrected")
A = "aman_bol_sheshem_aman_bol_kuy_sys_"
B_FLAT, C5 = ("B", -1, 4), ("C", 0, 5)
# staff -> bar -> onsets (counted from 1) with a grace note right before them, and its pitch
GRACES = {
    A + "01": {1: ((3, 8), B_FLAT), 2: ((3, 8), B_FLAT)},
    A + "02": {1: ((3, 8), B_FLAT), 4: ((3, 8), B_FLAT)},
    A + "03": {2: ((3,), C5), 3: ((3,), C5), 4: ((3,), C5)},
    A + "08": {2: ((3,), C5), 3: ((3,), C5), 4: ((3, 11), C5)},
    A + "09": {2: ((3, 8), B_FLAT), 3: ((3, 8), B_FLAT)},
    A + "10": {2: ((3, 8), B_FLAT), 3: ((3, 8), B_FLAT)},
    A + "25": {2: ((3, 8), B_FLAT), 3: ((3, 8), B_FLAT)},
}
SYS_06 = {
    3: "[B4+G4:t B4+G4:t B4+G4:t] [B4+G4:.25 D5+G4:.25] [C5+G4:t C5+G4:t C5+G4:t] [C5+G4:.25 D5+G4:.25]",
    4: "[B4+G4:t B4+G4:t B4+G4:t] [B4+G4:.25 B4+G4:.25] [G4+D4:.25 G4+D4:.75]",
}


def grace(pitch: tuple[str, int, int], voice: str) -> ET.Element:
    n = ET.Element("note")
    ET.SubElement(n, "grace", {"slash": "yes"})
    p = ET.SubElement(n, "pitch")
    ET.SubElement(p, "step").text = pitch[0]
    if pitch[1]:
        ET.SubElement(p, "alter").text = str(pitch[1])
    ET.SubElement(p, "octave").text = str(pitch[2])
    ET.SubElement(n, "voice").text = voice
    ET.SubElement(n, "type").text = "eighth"
    ET.SubElement(n, "stem").text = "up"
    return n


def main() -> None:
    sys.path.insert(0, os.path.join(REPO, "omr_review_app", "check"))
    import truth

    os.makedirs(OUT, exist_ok=True)
    total = 0
    for name, bars in GRACES.items():
        tree = ET.parse(os.path.join(SRC, name + ".musicxml"))
        for i, m in enumerate(tree.getroot().find("part").findall("measure"), 1):
            for n in [n for n in m.findall("note") if n.find("grace") is not None]:
                m.remove(n)
            if i not in bars:
                continue
            onsets, pitch = bars[i]
            mains = [n for n in m.findall("note") if n.find("chord") is None and (n.findtext("voice") or "1") == "1"]
            for k in onsets:
                m.insert(list(m).index(mains[k - 1]), grace(pitch, mains[k - 1].findtext("voice") or "1"))
                total += 1
        tree.write(os.path.join(OUT, name + ".musicxml"), encoding="utf-8", xml_declaration=True)
    name = "qosalqa_homr_sys_06"
    tree = ET.parse(os.path.join(SRC, name + ".musicxml"))
    divisions = 1
    for i, m in enumerate(tree.getroot().find("part").findall("measure"), 1):
        a = m.find("attributes")
        old = int(a.findtext("divisions")) if a is not None and a.find("divisions") is not None else None
        divisions = old or divisions
        if i in SYS_06:
            fixed = truth.measure(SYS_06[i], 24)
            at = min(k for k, e in enumerate(m) if e.tag == "note")
            for e in [e for e in m if e.tag in ("note", "backup", "forward")]:
                m.remove(e)
            for k, e in enumerate(fixed):
                m.insert(at + k, e)
        else:
            for d in m.iter("duration"):
                d.text = str(int(d.text) * 24 // divisions)
        if old:
            a.find("divisions").text = "24"
    tree.write(os.path.join(OUT, name + ".musicxml"), encoding="utf-8", xml_declaration=True)
    print("corrected", len(GRACES) + 1, "staves,", total, "grace notes")


if __name__ == "__main__":
    main()
