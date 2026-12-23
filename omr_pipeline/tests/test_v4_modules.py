#!/usr/bin/env python3
"""Unit tests for v4 modules: Stage-0 scan_restorer, Stage-3 constrained decoding, Stage-4 dombra_bowing."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "omr_pipeline"))
sys.path.insert(0, os.path.join(REPO_ROOT, "omr_training"))

import dombra_bowing as db  # noqa: E402
import run_homr_custom as rhc  # noqa: E402
import scan_restorer as sr  # noqa: E402


class TestV4Modules(unittest.TestCase):
    def test_scan_restorer_selective_trigger(self):
        import cv2

        stress_dir = os.path.join(REPO_ROOT, "benchmarks", "pdf_twin_stress_30", "images")
        clean_p = os.path.join(stress_dir, "stress_027_clean_digital.png")
        broken_p = os.path.join(stress_dir, "stress_006_broken_toner_faded.png")
        wide_p = os.path.join(stress_dir, "stress_009_broken_toner_faded.png")
        if os.path.isfile(clean_p) and os.path.isfile(broken_p):
            _, st_clean = sr.restore_faded_scan(cv2.imread(clean_p))
            self.assertFalse(st_clean.triggered, "Crisp digital scan must remain untouched")
            out_b, st_broken = sr.restore_faded_scan(cv2.imread(broken_p))
            self.assertTrue(st_broken.triggered, "Faded broken-line scan must trigger restoration")
            self.assertEqual(st_broken.staves_healed, 1)
            self.assertEqual(out_b.shape, cv2.imread(broken_p).shape)
        if os.path.isfile(wide_p):
            # Regression test: wide-spacing staves (d > 26px) must never spawn phantom combs even under force=True
            _, st_wide = sr.restore_faded_scan(cv2.imread(wide_p), force=True)
            self.assertEqual(st_wide.staves_healed, 1)

    def test_constrained_decoding_grammar_rules(self):
        vocab = {
            "PAD": 0, "BOS": 1, "EOS": 2, "chord": 3, "barline": 4,
            "clef_G2": 5, "clef_F4": 6, "clef_G2_8vb": 7, "note_8": 8, "rest_4": 9,
        }
        mask_fn = rhc.build_grammar_mask_fn(vocab, dombra_mode=True)
        raw = np.zeros(len(vocab), dtype=np.float32)

        # At step 0 after BOS: PAD, BOS, chord, barline must be masked; non-G2 clefs softly penalized
        m0 = mask_fn(raw, prev_id=1, step=0)
        self.assertLess(m0[0], -1e5)
        self.assertLess(m0[1], -1e5)
        self.assertLess(m0[3], -1e5)
        self.assertLess(m0[4], -1e5)
        self.assertLess(m0[6], m0[5] - 3.0)
        self.assertLess(m0[7], m0[5] - 3.0)

        # Immediately after note_8, rest_4, or clef_G2 (grand-staff merge!): infix chord IS allowed
        m1 = mask_fn(raw, prev_id=8, step=5)
        self.assertAlmostEqual(float(m1[3]), 0.0)
        self.assertAlmostEqual(float(m1[4]), 0.0)
        m_rest = mask_fn(raw, prev_id=9, step=5)
        self.assertAlmostEqual(float(m_rest[3]), 0.0)
        m_clef = mask_fn(raw, prev_id=5, step=1)
        self.assertAlmostEqual(float(m_clef[3]), 0.0)

        # Immediately after chord: consecutive `chord chord` MUST be blocked
        m_ch = mask_fn(raw, prev_id=3, step=6)
        self.assertLess(m_ch[3], -1e5)

        # Immediately after barline: consecutive barline is blocked (grand-staff `barline chord barline` allowed)
        m2 = mask_fn(raw, prev_id=4, step=7)
        self.assertLess(m2[4], -1e5)
        self.assertAlmostEqual(float(m2[3]), 0.0)

    def test_bowing_detector_on_synthetic_marks(self):
        import cv2

        # Draw a crisp synthetic 5-line staff with 2 clear П marks and 2 clear V marks above it
        img = np.full((220, 900), 255, dtype=np.uint8)
        for k in range(5):
            y = 100 + k * 14
            cv2.line(img, (40, y), (860, y), 0, 2)
        # Draw 2 П marks (thick top bar + 2 legs)
        for x in (220, 440):
            cv2.rectangle(img, (x, 58), (x + 22, 65), 0, -1)
            cv2.rectangle(img, (x, 58), (x + 4, 80), 0, -1)
            cv2.rectangle(img, (x + 18, 58), (x + 22, 80), 0, -1)
        # Draw 2 V marks
        for x in (330, 560):
            cv2.line(img, (x, 58), (x + 10, 80), 0, 3)
            cv2.line(img, (x + 20, 58), (x + 10, 80), 0, 3)

        marks, _ = db.detect_bowing_marks(img)
        seq = "".join("П" if m.kind == "down-bow" else "V" for m in marks)
        self.assertEqual(seq, "ПVПV")

    @staticmethod
    def _render_synthetic_bowing_staff(xs_types: list[tuple[int, str]]) -> np.ndarray:
        import cv2

        img = np.full((220, 900), 255, dtype=np.uint8)
        for k in range(5):
            y = 100 + k * 14
            cv2.line(img, (40, y), (860, y), 0, 2)
        for x, kind in xs_types:
            if kind == "down":
                cv2.rectangle(img, (x, 58), (x + 22, 65), 0, -1)
                cv2.rectangle(img, (x, 58), (x + 4, 80), 0, -1)
                cv2.rectangle(img, (x + 18, 58), (x + 22, 80), 0, -1)
            else:
                cv2.line(img, (x, 58), (x + 10, 80), 0, 3)
                cv2.line(img, (x + 20, 58), (x + 10, 80), 0, 3)
        return img

    def test_inject_bowing_into_full_score_and_tab_roundtrip(self):
        import cv2
        import dombra_tab as dt

        score_xml = """<?xml version="1.0" encoding="utf-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Домбыра</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><key><fifths>0</fifths></key><time><beats>2</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <note><grace/><pitch><step>A</step><octave>4</octave></pitch><voice>1</voice><type>eighth</type></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>
    </measure>
    <measure number="3">
      <print new-system="yes"/>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>
    </measure>
    <measure number="4">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type></note>
    </measure>
  </part>
</score-partwise>"""

        with tempfile.TemporaryDirectory() as tmp:
            src_xml = os.path.join(tmp, "full.musicxml")
            out_xml = os.path.join(tmp, "full_bowing.musicxml")
            tab_xml = os.path.join(tmp, "full_tab.musicxml")
            img1 = os.path.join(tmp, "sys_01.png")
            img2 = os.path.join(tmp, "sys_02.png")
            with open(src_xml, "w", encoding="utf-8") as f:
                f.write(score_xml)
            cv2.imwrite(img1, self._render_synthetic_bowing_staff([(190, "down"), (590, "up")]))
            cv2.imwrite(img2, self._render_synthetic_bowing_staff([(210, "down"), (720, "up")]))

            res = db.inject_bowing_into_full_score(src_xml, out_xml, [(img1, [1, 2]), (img2, [3, 4])])
            self.assertEqual(res["systemsProcessed"], 2)
            self.assertGreaterEqual(res["injectedTotal"], 4)
            self.assertTrue(all(ps["injected"] >= 2 for ps in res["perSystem"]))

            out_root = ET.parse(out_xml).getroot()
            for n in out_root.iter("note"):
                if n.find("grace") is not None:
                    self.assertIsNone(n.find(".//down-bow"))
                    self.assertIsNone(n.find(".//up-bow"))
            down_before = len(out_root.findall(".//technical/down-bow"))
            up_before = len(out_root.findall(".//technical/up-bow"))
            self.assertGreaterEqual(down_before, 2)
            self.assertGreaterEqual(up_before, 2)

            tab_res = dt.tab_musicxml_file(out_xml, tab_xml, tuning="quart")
            tab_root = ET.parse(tab_xml).getroot()
            self.assertEqual(len(tab_root.findall(".//technical/down-bow")), down_before)
            self.assertEqual(len(tab_root.findall(".//technical/up-bow")), up_before)
            self.assertEqual(len(tab_root.findall(".//technical/fret")), tab_res.tabbed)

    def _options(self, **kw):
        import argparse

        return argparse.Namespace(**{"custom_weights": None, "stock": False, "no_fixes": False, "one_model": False, "backend": "local", **kw})

    def test_mula_is_the_model(self):
        import model_choice as mc

        with tempfile.TemporaryDirectory() as tmp:
            def choose(**kw):
                return mc.resolve_model(self._options(**kw), models_dir=tmp)

            with self.assertRaises(SystemExit):
                choose()  # weights are not there yet: say so instead of silently using other ones
            mula, other = os.path.join(tmp, "mula"), os.path.join(tmp, "other")
            for d in (mula, other):
                os.makedirs(d)
                open(os.path.join(d, "encoder_fp16.onnx"), "w").close()
            self.assertEqual(choose(), (mula, True))
            self.assertEqual(choose(custom_weights=other), (other, True))
            self.assertEqual(choose(stock=True), (None, False))
            with self.assertRaises(SystemExit):
                choose(stock=True, custom_weights=other)

    def test_fixes_go_with_every_model_but_stock(self):
        import model_choice as mc

        self.assertTrue(mc.uses_fixes(self._options()))
        self.assertTrue(mc.uses_fixes(self._options(custom_weights="models/other")))
        for off in ({"no_fixes": True}, {"stock": True}):
            self.assertFalse(mc.uses_fixes(self._options(**off)), off)

    def test_second_model_checks_the_first(self):
        import model_choice as mc

        with tempfile.TemporaryDirectory() as tmp:
            def second(**kw):
                return mc.second_weights(self._options(**kw), models_dir=tmp)

            self.assertEqual(second(), "stock")
            local = os.path.join(tmp, "homr_617")
            os.makedirs(local)
            open(os.path.join(local, "encoder.onnx"), "w").close()
            self.assertEqual(second(), local)
            self.assertEqual(second(backend="colab"), "stock")
            for off in ({"one_model": True}, {"no_fixes": True}, {"stock": True}):
                self.assertIsNone(second(**off), off)

    def test_fetch_from_repo_build_ingest_command(self):
        import fetch_from_repo as ffr

        item = {"id": 42, "t": "Әсемқоңыр", "a": "Дина Нұрпейісова"}
        cmd = ffr.build_ingest_command(
            item,
            "/tmp/test.pdf",
            backend="colab",
            custom_weights="models/other",
            tab="auto",
            detect_bowing=True,
        )
        self.assertIn("--detect-bowing", cmd)
        self.assertIn("--tab", cmd)
        self.assertEqual(cmd[cmd.index("--tab") + 1], "auto")
        self.assertIn("--custom-weights", cmd)
        self.assertEqual(cmd[cmd.index("--custom-weights") + 1], "models/other")
        self.assertEqual(cmd[cmd.index("--backend") + 1], "colab")
        self.assertEqual(cmd[cmd.index("--title") + 1], "Әсемқоңыр")
        self.assertEqual(cmd[cmd.index("--composer") + 1], "Дина Нұрпейісова")


if __name__ == "__main__":
    unittest.main()
