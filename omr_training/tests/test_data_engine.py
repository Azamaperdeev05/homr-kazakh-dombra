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
        # 74 bars after PR #7 gold audit removed stray measure 85 from aman_bol_sheshem_aman_bol_kuy_sys_23
        self.assertEqual(audit["bars"], 74)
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


class TestBarCheckMarks(unittest.TestCase):
    def test_marks_are_cleaned_and_saved(self):
        import tempfile

        import server

        old = server.CHECK_DIR
        with tempfile.TemporaryDirectory() as tmp:
            server.CHECK_DIR = tmp
            try:
                with open(os.path.join(tmp, "queue.json"), "w", encoding="utf-8") as f:
                    json.dump([{"id": "k1_s01", "bars": [{"alts": [{}, {}]}, {"alts": []}]}], f)
                self.assertFalse(server.save_check({"id": "nope"})["ok"])
                res = server.save_check({"id": "k1_s01", "done": True, "wrong": {
                    "0": {"alt": 1, "why": ["pitch", "hack"]}, "1": {"alt": 5}, "9": {"alt": 0}, "x": {}}})
                self.assertEqual(res, {"ok": True, "done": 1})
                wrong = server.load_check()["marks"]["k1_s01"]["wrong"]
                self.assertEqual(wrong, {"0": {"alt": 1, "why": ["pitch"]}, "1": {"alt": None, "why": []}})
            finally:
                server.CHECK_DIR = old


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

    def test_realistic_mix_has_real_feature_shares(self):
        rng = random.Random(5)
        n = 300
        roots = [gen.generate_realistic_system_xml(rng, self.pool) for _ in range(n)]
        grace = sum(r.find(".//grace") is not None for r in roots) / n
        tuplet = sum(gen.has_tuplet(r) for r in roots) / n
        dyn = sum(r.find(".//dynamics") is not None for r in roots) / n
        self.assertLess(grace, 0.35)  # the curriculum of v8 had 0.66
        self.assertAlmostEqual(tuplet, gen.REALISTIC_TUPLET, delta=0.08)
        self.assertGreater(dyn, 0.15)
        self.assertTrue(any(r.find(".//dynamics/ff") is not None for r in roots))

    def test_hard_mix_has_graces_and_rests_and_keeps_bar_lengths(self):
        rng, seen = random.Random(9), {"grace": 0, "rest": 0}
        for _ in range(150):
            root = gen.generate_hard_system_xml(rng, self.pool)
            seen["grace"] += root.find(".//grace") is not None
            seen["rest"] += root.find(".//rest") is not None
        self.assertGreater(seen["grace"], 25)
        self.assertGreater(seen["rest"], 25)
        root = gen.generate_recombined_system_xml(random.Random(4), self.pool)
        before = [gen._voice1_duration(m) for m in root.iter("measure")]
        gen.add_after_graces(root, random.Random(1), chain=True)
        gen.add_rests(root, random.Random(1))
        self.assertEqual(before, [gen._voice1_duration(m) for m in root.iter("measure")])

    def test_irregular_meter_systems(self):
        root = gen.generate_irregular_system_xml(random.Random(2), self.pool)
        self.assertIsNotNone(root)
        beats = {int(t.findtext("beats")) for t in root.iter("time")}
        self.assertTrue(beats <= set(gen.IRREGULAR_EIGHTH_BEATS))


class TestIncrementalMiningAndMerge(unittest.TestCase):
    def test_round_robin_selection_excludes_prior_ids_and_test_pieces(self):
        import tempfile
        import mine_noisy_student as mns

        catalog = {
            "items": [
                {"id": 1, "c": "BookA", "t": "Күй 1", "p": 1, "kb": 100},
                {"id": 2, "c": "BookA", "t": "Күй 2", "p": 1, "kb": 100},
                {"id": 3, "c": "BookA", "t": "Саржайлау", "p": 1, "kb": 100},
                {"id": 4, "c": "BookB", "t": "Күй 4", "p": 1, "kb": 100},
                {"id": 5, "c": "BookB", "t": "Күй 5", "p": 1, "kb": 100},
                {"id": 6, "c": "BookC", "t": "Күй 6", "p": 1, "kb": 100},
                {"id": 7, "c": "BookC", "t": "Күй 7", "p": 1, "kb": 100},
                {"id": 8, "c": "BookD", "t": "Күй 8", "p": 1, "kb": 100},
                {"id": 9, "c": "BookD", "t": "Күй 9", "p": 1, "kb": 100},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            cat_p = os.path.join(tmp, "data.json")
            with open(cat_p, "w", encoding="utf-8") as f:
                json.dump(catalog, f, ensure_ascii=False)
            picked = mns.select_diverse_leak_free_kui_ids(
                max_books=10,
                max_pages_total=6,
                exclude_ids={1},
                max_pages_per_kui=2,
                max_kb=500,
                data_json_path=cat_p,
            )
            picked_ids = [x["id"] for x in picked]
            self.assertNotIn(1, picked_ids)
            self.assertNotIn(3, picked_ids)  # test piece "Саржайлау"
            # First pass must draw one kui from every collection before any second kui
            first_four_cols = [x["c"] for x in picked[:4]]
            self.assertEqual(first_four_cols, ["BookA", "BookB", "BookC", "BookD"])
            self.assertEqual(picked_ids[0], 2)
            self.assertEqual(len(picked_ids), 6)

    def test_collect_mined_kui_ids(self):
        import tempfile
        import mine_noisy_student as mns

        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "manifest.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"sampleId": "ns_k0042-1_s02", "page": "k0042-1"}) + "\n")
                f.write(json.dumps({"sampleId": "ns_other", "page": "k0108-2"}) + "\n")
            with open(os.path.join(tmp, "attempted_kui_ids.json"), "w", encoding="utf-8") as f:
                json.dump([7, 42, 99], f)
            ids = mns.collect_mined_kui_ids([tmp])
            self.assertEqual(ids, {7, 42, 99, 108})

    def test_merge_mined_datasets_dedups_and_filters_leaks(self):
        import shutil
        import tempfile
        import mine_noisy_student as mns

        def _write_sample(base: str, sid: str, xml_src: str) -> None:
            os.makedirs(os.path.join(base, "images"), exist_ok=True)
            os.makedirs(os.path.join(base, "musicxml"), exist_ok=True)
            img_p = os.path.join(base, "images", f"{sid}.png")
            xml_p = os.path.join(base, "musicxml", f"{sid}.musicxml")
            with open(img_p, "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\n")
            shutil.copy2(xml_src, xml_p)

        clean_xml = _train_gold_paths()[0]
        locked_xml = os.path.join(GOLD_XML, "qosalqa_homr_sys_01.musicxml")
        with tempfile.TemporaryDirectory() as tmp:
            dir_a = os.path.join(tmp, "a")
            dir_b = os.path.join(tmp, "b")
            merged = os.path.join(tmp, "merged")

            _write_sample(dir_a, "ns_k0010-1_s01", clean_xml)
            _write_sample(dir_a, "ns_k0011-1_s01", clean_xml)
            with open(os.path.join(dir_a, "manifest.jsonl"), "w", encoding="utf-8") as f:
                for sid in ("ns_k0010-1_s01", "ns_k0011-1_s01"):
                    f.write(json.dumps({
                        "sampleId": sid, "page": sid.split("_")[1],
                        "imageRelPath": f"images/{sid}.png",
                        "musicxmlRelPath": f"musicxml/{sid}.musicxml",
                    }) + "\n")

            _write_sample(dir_b, "ns_k0011-1_s01", clean_xml)  # duplicate
            _write_sample(dir_b, "ns_k0012-1_s01", locked_xml)  # exact copy of locked test staff
            with open(os.path.join(dir_b, "manifest.jsonl"), "w", encoding="utf-8") as f:
                for sid in ("ns_k0011-1_s01", "ns_k0012-1_s01"):
                    f.write(json.dumps({
                        "sampleId": sid, "page": sid.split("_")[1],
                        "imageRelPath": f"images/{sid}.png",
                        "musicxmlRelPath": f"musicxml/{sid}.musicxml",
                    }) + "\n")

            stats = mns.merge_mined_datasets([dir_a, dir_b], merged, test_gold_xmls=[locked_xml])
            self.assertEqual(stats["systemsMergedTotal"], 2)
            self.assertEqual(stats["rejectedLeakCheck"], 1)
            with open(os.path.join(merged, "manifest.jsonl"), encoding="utf-8") as mf:
                merged_rows = [json.loads(line) for line in mf if line.strip()]
            self.assertEqual([r["sampleId"] for r in merged_rows], ["ns_k0010-1_s01", "ns_k0011-1_s01"])
            # Source dirs remain intact
            self.assertTrue(os.path.isfile(os.path.join(dir_b, "musicxml", "ns_k0012-1_s01.musicxml")))


if __name__ == "__main__":
    unittest.main()
