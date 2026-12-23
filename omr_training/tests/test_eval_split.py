#!/usr/bin/env python3
"""Leak-free evaluation split: locked test pieces never reach a training pack."""

from __future__ import annotations

import glob
import json
import os
import sys
import tempfile
import unittest

TRAIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(TRAIN_DIR)
sys.path.insert(0, TRAIN_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "benchmarks"))

import dataset_split as ds  # noqa: E402
from paired_bootstrap import paired_bootstrap  # noqa: E402

GOLD_DIR = os.path.join(REPO_ROOT, "dombra_dataset")


def _gold_records() -> list[dict]:
    with open(os.path.join(GOLD_DIR, "manifest.jsonl"), "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class TestTitleMatching(unittest.TestCase):
    def test_spelling_variants_of_test_pieces_match(self):
        for title in ["Қосалқа", "Qossalqa", "Адай", "Сары жайлау", "Саржайлау (Тәттімбет)", "Sarzhaylau"]:
            self.assertTrue(ds.title_matches_test_piece(title), title)

    def test_other_kuis_do_not_match(self):
        for title in ["Балбырауын", "Сарыарқа", "Көңіл толқыны", "Ерке сылқым"]:
            self.assertFalse(ds.title_matches_test_piece(title, include_mining_excludes=True), title)

    def test_aman_bol_is_a_test_piece(self):
        self.assertTrue(ds.title_matches_test_piece("Аман бол, шешем"))
        self.assertTrue(ds.title_matches_test_piece("Aman bol"))


class TestGroupSplit(unittest.TestCase):
    def test_no_piece_in_both_train_and_val(self):
        entries = [f"s{i}" for i in range(40)]
        groups = [f"piece{i % 5}" for i in range(40)]
        train, val, mode = ds.group_split(entries, groups, val_ratio=0.25, seed=1)
        self.assertTrue(mode.startswith("group"))
        g_of = dict(zip(entries, groups))
        self.assertFalse({g_of[e] for e in train} & {g_of[e] for e in val})
        self.assertEqual(len(train) + len(val), 40)
        self.assertTrue(train and val)

    def test_falls_back_to_stave_split_with_few_pieces(self):
        entries = [f"s{i}" for i in range(19)]
        train, val, mode = ds.group_split(entries, ["aman_bol"] * 19, seed=1)
        self.assertTrue(mode.startswith("stave"))
        self.assertEqual(sorted(train + val), sorted(entries))


class TestLeakDetector(unittest.TestCase):
    def setUp(self):
        recs = _gold_records()
        self.test_ids = ds.locked_test_piece_ids()
        self.test_xmls = [os.path.join(GOLD_DIR, r["musicxmlRelPath"]) for r in recs if r["pieceId"] in self.test_ids]
        self.qosalqa = [os.path.join(GOLD_DIR, r["musicxmlRelPath"]) for r in recs if r["pieceId"] == "qosalqa_homr"]
        self.other = [os.path.join(GOLD_DIR, r["musicxmlRelPath"]) for r in recs if r["pieceId"] != "qosalqa_homr"]

    def test_locked_pieces(self):
        self.assertTrue({"qosalqa_homr", "aman_bol_sheshem_aman_bol_kuy"} <= self.test_ids)
        self.assertEqual(len(self.test_xmls), 31)

    def test_detects_copies_and_ignores_other_pieces(self):
        det = ds.LeakDetector(self.qosalqa)
        for p in self.qosalqa:
            self.assertIsNotNone(det.check(p), p)
        hits = [p for p in self.other if det.check(p)]
        self.assertEqual(hits, [])


class TestTrainingPackExcludesTestPieces(unittest.TestCase):
    def test_pack_has_no_locked_test_staves(self):
        from generate_synthetic_dombra import build_training_pack

        with tempfile.TemporaryDirectory() as tmp:
            pack = os.path.join(tmp, "pack")
            meta = build_training_pack(pack, num_synthetic=0, seed=3, zip_path=None)
            pieces = {s.get("pieceId") for s in meta["samples"] if s["source"] == "real_gold"}
            self.assertFalse(pieces & ds.locked_test_piece_ids())
            self.assertEqual(meta["evalSplit"]["heldOutGoldStaves"], 31)
            self.assertEqual(meta["evalSplit"]["leaksFound"], 0)
            copied = glob.glob(os.path.join(pack, "real_gold", "musicxml", "*.musicxml"))
            self.assertEqual(copied, [])


class TestPairedBootstrap(unittest.TestCase):
    def test_identical_models_are_not_significant(self):
        a = [10.0, 12.0, 9.0, 15.0, 11.0]
        r = paired_bootstrap(a, list(a), n_boot=2000)
        self.assertEqual(r["meanDiff"], 0.0)
        self.assertFalse(r["significant"])

    def test_consistent_improvement_is_significant(self):
        a = [10.0 + i for i in range(20)]
        b = [x - 2.0 for x in a]
        r = paired_bootstrap(a, b, n_boot=2000)
        self.assertTrue(r["significant"])
        self.assertEqual(r["bBetter"], 20)


class TestGoldNormalization(unittest.TestCase):
    def setUp(self):
        import gold_normalize

        self.gn = gold_normalize
        self.rows = _gold_records()
        self.meters = gold_normalize.inherited_meters(self.rows, GOLD_DIR)

    def test_inherited_meters(self):
        self.assertEqual(self.meters["qosalqa_homr_sys_02"], "5/8")  # from the full-score gold
        self.assertEqual(self.meters["qosalqa_homr_sys_14"], "3/8")
        self.assertEqual(self.meters["aman_bol_sheshem_aman_bol_kuy_sys_03"], "8/8")  # chained through sys_02 from audited sys_01
        self.assertIsNone(self.meters["aman_bol_sheshem_aman_bol_kuy_sys_08"])  # previous systems missing

    def test_normalize_inserts_time_after_key(self):
        import xml.etree.ElementTree as ET

        src = os.path.join(GOLD_DIR, "musicxml", "qosalqa_homr_sys_02.musicxml")
        with tempfile.TemporaryDirectory() as tmp:
            dst = os.path.join(tmp, "n.musicxml")
            self.assertTrue(self.gn.normalize_staff(src, dst, "5/8"))
            attr = ET.parse(dst).getroot().find("part/measure/attributes")
            tags = [c.tag for c in attr]
            self.assertLess(tags.index("key"), tags.index("time"))
            self.assertEqual(self.gn.staff_first_meter(dst), "5/8")
            # A staff that already states its meter is left alone
            own = os.path.join(GOLD_DIR, "musicxml", "qosalqa_homr_sys_01.musicxml")
            self.assertFalse(self.gn.normalize_staff(own, dst, "3/8"))
            self.assertEqual(self.gn.staff_first_meter(dst), "5/8")

    def test_strip_initial_meter(self):
        src = os.path.join(GOLD_DIR, "musicxml", "qosalqa_homr_sys_01.musicxml")
        with tempfile.TemporaryDirectory() as tmp:
            dst = os.path.join(tmp, "s.musicxml")
            self.assertTrue(self.gn.strip_initial_meter(src, dst))
            self.assertIsNone(self.gn.staff_first_meter(dst))


class TestGoldAuditDiff(unittest.TestCase):
    def test_diff_bars_and_names(self):
        from fractions import Fraction

        import make_gold_audit as mga

        gold = os.path.join(GOLD_DIR, "musicxml", "qosalqa_homr_sys_01.musicxml")
        bars = mga.bar_events(gold)
        self.assertEqual(mga.diff_bars(bars, bars), [])
        altered = [dict(b, events=b["events"].copy()) for b in bars]
        ev = next(iter(altered[1]["events"]))
        altered[1]["events"][ev] -= 1
        altered[1]["events"] += __import__("collections").Counter()
        d = mga.diff_bars(bars, altered)
        self.assertEqual([x["bar"] for x in d], [2])
        self.assertEqual(mga.kz_note((Fraction(0), Fraction(1, 6), ("B", -1, 4))), "Си♭4 (16-лық триоль)")
        self.assertEqual(mga.kz_note((Fraction(0), Fraction(0), ("C", 0, 5))), "До5 (форшлаг)")


if __name__ == "__main__":
    unittest.main()
