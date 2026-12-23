#!/usr/bin/env python3
"""Dombra tablature: string/fret assignment on synthetic chords and on real gold staves."""

from __future__ import annotations

import glob
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

PIPE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(PIPE_DIR)
sys.path.insert(0, PIPE_DIR)

import dombra_tab as dt  # noqa: E402

GOLD = sorted(glob.glob(os.path.join(REPO_ROOT, "dombra_dataset", "musicxml", "*.musicxml")))

SCORE = """<score-partwise version="4.0"><part-list><score-part id="P1"><part-name/></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>2</divisions><time><beats>2</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note>
<note><chord/><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note>
<note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note>
<note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice></note>
<backup><duration>4</duration></backup>
<note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice></note>
</measure></part></score-partwise>"""


def _tabs(root: ET.Element) -> list[tuple[str, str | None, str | None]]:
    out = []
    for n in root.iter("note"):
        p = n.find("pitch")
        name = p.findtext("step") + (p.findtext("alter") or "") + p.findtext("octave")
        out.append((name, n.findtext("notations/technical/string"), n.findtext("notations/technical/fret")))
    return out


class TestDombraTab(unittest.TestCase):
    def test_tunings(self):
        self.assertEqual(dt.parse_tuning("quart"), (67, 62))
        self.assertEqual(dt.parse_tuning("quint"), (69, 62))
        self.assertEqual(dt.parse_tuning("D4,A4"), (69, 62))
        self.assertEqual(dt.name_to_midi("F#4"), 66)
        self.assertEqual(dt.name_to_midi("Bb3"), 58)

    def test_single_and_double_stops(self):
        self.assertEqual(dt.assign_strings([62], 67, 62, 24), [(2, 0)])  # open low string
        self.assertEqual(dt.assign_strings([69], 67, 62, 24), [(1, 2)])  # melody on high string
        self.assertEqual(dt.assign_strings([64], 67, 62, 24), [(2, 2)])  # below high string
        self.assertEqual(dt.assign_strings([69, 62], 67, 62, 24), [(1, 2), (2, 0)])
        self.assertEqual(dt.assign_strings([60], 67, 62, 24), [None])  # below the instrument

    def test_voices_at_same_onset_share_a_slot(self):
        root = ET.fromstring(SCORE)
        res = dt.add_tablature(root, tuning="quart")
        self.assertEqual(res.unplayable, [])
        tabs = _tabs(root)
        self.assertEqual(tabs[0], ("A4", "1", "2"))
        self.assertEqual(tabs[1], ("D4", "2", "0"))
        self.assertEqual(tabs[2], ("F14", "2", "4"))  # below the high string
        self.assertEqual(tabs[3], ("G4", "1", "0"))
        self.assertIn("1|-", res.text)

    def test_gold_staves_fully_playable_in_auto_tuning(self):
        total = unplayable = 0
        for p in GOLD:
            res = dt.add_tablature(ET.parse(p).getroot(), tuning="auto")
            total += res.notes
            unplayable += len(res.unplayable)
        self.assertGreater(total, 1000)
        self.assertEqual(unplayable, 0)

    def test_file_roundtrip_keeps_bowing(self):
        src = next(p for p in GOLD if "aman_bol" in p)
        with tempfile.TemporaryDirectory() as tmp:
            dst, txt = os.path.join(tmp, "t.musicxml"), os.path.join(tmp, "t.txt")
            res = dt.tab_musicxml_file(src, dst, text_out=txt)
            root = ET.parse(dst).getroot()
            self.assertTrue(root.findall(".//technical/down-bow"))
            self.assertEqual(len(root.findall(".//technical/fret")), res.tabbed)
            with open(txt, encoding="utf-8") as f:
                self.assertTrue(f.read().startswith("# Домбыра табулатурасы"))


if __name__ == "__main__":
    unittest.main()
