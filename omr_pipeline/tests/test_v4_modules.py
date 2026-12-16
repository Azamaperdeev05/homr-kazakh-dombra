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


if __name__ == "__main__":
    unittest.main()
