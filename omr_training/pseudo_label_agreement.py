#!/usr/bin/env python3
"""
Teacher-agreement gate for noisy-student pseudo-labels (stdlib only).

A beat-exact transcription can still have wrong pitches, and a single teacher keeps teaching the
student its own mistakes. Two independently trained teachers rarely make the same mistake on the
same note, so a staff is accepted only when both transcriptions agree on (almost) every note.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

from dataset_split import _measure_events


def system_events(root: ET.Element) -> list[tuple]:
    """Flatten a single-system MusicXML tree into (measure_index, event) tuples, layout ignored."""
    part = root.find("part")
    if part is None:
        return []
    divisions = 1
    events: list[tuple] = []
    for idx, m in enumerate(part.findall("measure")):
        div_txt = m.findtext("attributes/divisions")
        if div_txt:
            divisions = int(div_txt)
        events.extend((idx, ev) for ev in _measure_events(m, divisions))
    return events


def _levenshtein(a: list, b: list) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def disagreement(root_a: ET.Element, root_b: ET.Element) -> float:
    """Normalized edit distance between two transcriptions of the same staff (0 = identical)."""
    ea, eb = system_events(root_a), system_events(root_b)
    if not ea and not eb:
        return 0.0
    return _levenshtein(ea, eb) / max(len(ea), len(eb))


def teachers_agree(root_a: ET.Element, root_b: ET.Element, max_disagreement: float = 0.0) -> bool:
    """True when the measure counts match and the note-level disagreement is within the threshold."""
    def _n_measures(root: ET.Element) -> int:
        part = root.find("part")
        return 0 if part is None else len(part.findall("measure"))

    if _n_measures(root_a) != _n_measures(root_b):
        return False
    return disagreement(root_a, root_b) <= max_disagreement
