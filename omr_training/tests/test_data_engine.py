#!/usr/bin/env python3
"""Data engine: teacher-agreement gate, real-measure recombination and review error taxonomy."""

from __future__ import annotations

import copy
import glob
import json
import os
import random
import sys
import unittest
import xml.etree.ElementTree as ET

TRAIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(TRAIN_DIR)
sys.path.insert(0, TRAIN_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "omr_review_app"))

import dataset_split as ds  # noqa: E402
import generate_synthetic_dombra as gen  # noqa: E402
from pseudo_label_agreement import disagreement, teachers_agree  # noqa: E402

GOLD_XML = os.path.join(REPO_ROOT, "dombra_dataset", "musicxml")


def _train_gold_paths() -> list[str]:
    """Verified real transcriptions used as a stand-in training source for the mechanics tests.
    (Aman Bol is a locked test piece since split v2; these tests only exercise the code paths.)"""
    with open(os.path.join(REPO_ROOT, "dombra_dataset", "manifest.jsonl"), "r", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    return [
        os.path.join(REPO_ROOT, "dombra_dataset", r["musicxmlRelPath"])
        for r in recs
        if r["pieceId"] == "aman_bol_sheshem_aman_bol_kuy"
    ]


class TestTeacherAgreement(unittest.TestCase):
    def setUp(self):
        self.root = ET.parse(_train_gold_paths()[0]).getroot()

    def test_identical_transcriptions_agree(self):
        self.assertEqual(disagreement(self.root, copy.deepcopy(self.root)), 0.0)
        self.assertTrue(teachers_agree(self.root, copy.deepcopy(self.root)))

    def test_single_pitch_error_is_rejected(self):
        other = copy.deepcopy(self.root)
        step = next(other.iter("step"))
        step.text = "C" if step.text != "C" else "D"
        self.assertGreater(disagreement(self.root, other), 0.0)
        self.assertFalse(teachers_agree(self.root, other))
        self.assertTrue(teachers_agree(self.root, other, max_disagreement=0.2))

    def test_different_measure_count_is_rejected(self):
        other = copy.deepcopy(self.root)
        part = other.find("part")
        part.remove(part.findall("measure")[-1])
        self.assertFalse(teachers_agree(self.root, other, max_disagreement=1.0))


class TestRealMeasureRecombination(unittest.TestCase):
    def setUp(self):
        self.pool = gen.build_real_measure_pool(_train_gold_paths())

    def test_pool_has_no_qosalqa_bars(self):
        self.assertGreater(sum(len(v) for v in self.pool.values()), 30)
        test_det = ds.LeakDetector(
            [p for p in glob.glob(os.path.join(GOLD_XML, "*.musicxml")) if "qosalqa" in os.path.basename(p)]
        )
        test_bars = set()
        for fp in test_det.exact:
            test_bars.update(m for m in fp if len(m) >= 4)
        for bars in self.pool.values():
            for m in bars:
                self.assertNotIn(ds._measure_events(m, gen.RECOMBINE_DIVISIONS), test_bars)

    def test_recombined_bars_fill_their_time_signature(self):
        rng = random.Random(5)
        for _ in range(25):
            root = gen.generate_recombined_system_xml(rng, self.pool)
            self.assertIsNotNone(root)
            measures = root.find("part").findall("measure")
            self.assertTrue(3 <= len(measures) <= 5)
            beats = btype = None
            for m in measures:
                t = m.find("attributes/time")
                if t is not None:
                    beats, btype = int(t.findtext("beats")), int(t.findtext("beat-type"))
                self.assertIsNotNone(beats)
                self.assertEqual(gen._voice1_duration(m), gen.RECOMBINE_DIVISIONS * beats * 4 // btype)

    def test_recombined_system_parses_in_music21(self):
        import music21

        root = gen.generate_recombined_system_xml(random.Random(9), self.pool)
        xml = ET.tostring(root, encoding="unicode")
        score = music21.converter.parse(xml, format="musicxml")
        self.assertGreaterEqual(len(score.parts[0].getElementsByClass("Measure")), 3)

    def test_meter_audit_counts_mismatches(self):
        audit = gen.audit_declared_meters(_train_gold_paths())
        self.assertEqual(audit["bars"], 75)
        self.assertGreaterEqual(audit["mismatch"], 0)


class TestReviewErrorTaxonomy(unittest.TestCase):
    def test_engraving_only_is_not_a_recognition_error(self):
        import server

        payload = {
            "measures": {"1": "ok", "2": "error", "3": "check", "4": "error"},
            "errorTypes": {"2": "pitch", "3": "engraving"},
        }
        summary = server.summarize_error_types(payload, total_measures=5)
        self.assertEqual(summary["recognitionIssues"], 2)
        self.assertEqual(summary["engravingOnly"], 1)
        self.assertEqual(summary["untypedIssues"], 1)
        self.assertEqual(summary["unmarked"], 1)
        self.assertEqual(summary["byType"], {"pitch": 1, "engraving": 1})
        self.assertEqual(summary["notConfirmedPct"], 60.0)


class TestCurriculumSynthetic(unittest.TestCase):
    def setUp(self):
        self.pool = gen.build_real_measure_pool(_train_gold_paths())

    def test_grace_notes_are_inserted_before_their_main_note(self):
        root = gen.generate_recombined_system_xml(random.Random(4), self.pool)
        before = len(list(root.iter("note")))
        added = gen.add_grace_notes(root, random.Random(4), prob=1.0)
        self.assertGreater(added, 0)
        self.assertEqual(len(list(root.iter("note"))), before + added)
        for m in root.iter("measure"):
            notes = m.findall("note")
            for i, n in enumerate(notes):
                if n.find("grace") is not None:
                    self.assertIsNone(n.find("duration"))
                    nxt = notes[i + 1]
                    self.assertIsNone(nxt.find("grace"))
                    self.assertIsNone(nxt.find("chord"))
        # bar durations are untouched by grace notes
        for m in root.iter("measure"):
            beats = m.find("attributes/time")
            if beats is not None:
                b, bt = int(beats.findtext("beats")), int(beats.findtext("beat-type"))
            self.assertEqual(gen._voice1_duration(m), gen.RECOMBINE_DIVISIONS * b * 4 // bt)

    def test_levels_grow_in_difficulty(self):
        rng = random.Random(11)
        graces = {lv: 0 for lv in (1, 2, 3)}
        for lv in (1, 2, 3):
            for _ in range(30):
                root = gen.generate_curriculum_system_xml(rng, self.pool, lv)
                graces[lv] += sum(1 for _ in root.iter("grace"))
        self.assertLess(graces[1], graces[2])
        self.assertLess(graces[2], graces[3])

    def test_irregular_meter_systems(self):
        root = gen.generate_irregular_system_xml(random.Random(2), self.pool)
        self.assertIsNotNone(root)
        beats = {int(t.findtext("beats")) for t in root.iter("time")}
        self.assertTrue(beats <= set(gen.IRREGULAR_EIGHTH_BEATS))


if __name__ == "__main__":
    unittest.main()
