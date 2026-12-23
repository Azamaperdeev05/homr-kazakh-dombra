#!/usr/bin/env python3
"""
Experiment: repair missed triplets from the meter, without retraining (stdlib only, not in the pipeline).

A missed triplet makes its bar too long (three eighths take 1.5 beats instead of 1). When a voice is
longer than the meter, look for groups of three equal plain notes that start on a beat and make the
voice fit exactly when read as triplets. A bar is changed only if every too-long voice can be made to
fit and the choice of groups is unambiguous.

Run: python idea_meter_triplets.py in.musicxml out.musicxml
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from fractions import Fraction as F


def voices_of(measure: ET.Element, div: int) -> dict[str, list[dict]] | None:
    """Slots per voice, or None when the bar has gaps written as <forward>."""
    out: dict[str, list[dict]] = {}
    if measure.find("forward") is not None:
        return None
    for n in measure.findall("note"):
        if n.find("grace") is not None:
            continue
        v = n.findtext("voice") or "1"
        if n.find("chord") is not None and out.get(v):
            out[v][-1]["els"].append(n)
            continue
        out.setdefault(v, []).append({"els": [n], "dur": F(int(n.findtext("duration") or 0), div),
                                      "plain": n.find("time-modification") is None and n.find("dot") is None})
    return out


def solutions(slots: list[dict], target: F) -> list[tuple[int, ...]]:
    """All sets of triplet starts that make the voice last exactly `target`."""
    found: list[tuple[int, ...]] = []

    def walk(i: int, t: F, picked: tuple[int, ...], rest: F) -> None:
        if len(found) > 40 or t + rest * F(2, 3) > target or t + rest < target:
            return
        if i == len(slots):
            if t == target:
                found.append(picked)
            return
        d = slots[i]["dur"]
        g = slots[i:i + 3]
        if (len(g) == 3 and d in (F(1, 2), F(1, 4)) and all(s["dur"] == d and s["plain"] for s in g)
                and (t % (2 * d)) == 0):  # an eighth triplet starts on a beat, a 16th triplet on half a beat
            walk(i + 3, t + 2 * d, picked + (i,), rest - 3 * d)
        walk(i + 1, t + d, picked, rest - d)

    walk(0, F(0), (), sum((s["dur"] for s in slots), F(0)))
    return found


def choose(slots: list[dict], target: F) -> tuple[int, ...] | None:
    sols = solutions(slots, target)
    if not sols:
        return None

    def cost(sol: tuple[int, ...]) -> int:
        """Plain notes left off the beat."""
        t, off, i = F(0), 0, 0
        while i < len(slots):
            d = slots[i]["dur"]
            if i in sol:
                t, i = t + 2 * d, i + 3
                continue
            off += d >= F(1, 2) and t % d != 0
            t, i = t + d, i + 1
        return off

    ranked = sorted((cost(s), s) for s in sols)
    if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
        return None  # two readings are equally good (seen on a real page): leave the bar for a human
    return ranked[0][1]


def repair(root: ET.Element) -> tuple[int, int]:
    """Returns (bars repaired, bars too long but left alone)."""
    done = left = 0
    for part in root.findall("part"):
        div, meter = 1, None
        for m in part.findall("measure"):
            for a in m.findall("attributes"):
                div = int(a.findtext("divisions") or div)
                if a.findtext("time/beats"):
                    meter = F(4 * int(a.findtext("time/beats")), int(a.findtext("time/beat-type")))
            vs = voices_of(m, div)
            if not meter or not vs:
                continue
            long = {v: s for v, s in vs.items() if sum((x["dur"] for x in s), F(0)) > meter}
            if not long:
                continue
            picks = {v: choose(s, meter) for v, s in long.items()}
            if any(p is None for p in picks.values()) or div % 6:
                left += 1
                continue
            for v, sol in picks.items():
                for i in sol:
                    for k, s in enumerate(long[v][i:i + 3]):
                        for n in s["els"]:
                            n.find("duration").text = str(int(n.findtext("duration")) * 2 // 3)
                            tm = ET.Element("time-modification")
                            ET.SubElement(tm, "actual-notes").text = "3"
                            ET.SubElement(tm, "normal-notes").text = "2"
                            after = [c for c in n if c.tag in ("type", "dot", "accidental")][-1]
                            n.insert(list(n).index(after) + 1, tm)
            for b in m.findall("backup"):
                d = F(int(b.findtext("duration")), div)
                if d > meter:
                    b.find("duration").text = str(int(meter * div))
            done += 1
    return done, left


if __name__ == "__main__":
    tree = ET.parse(sys.argv[1])
    print("repaired %d, left %d" % repair(tree.getroot()))
    tree.write(sys.argv[2], encoding="utf-8", xml_declaration=True)
