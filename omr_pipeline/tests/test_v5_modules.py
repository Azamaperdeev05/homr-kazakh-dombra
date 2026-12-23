#!/usr/bin/env python3
"""Unit tests for v5.0 modules: Beat-Aware Beam Search duration/coherence scoring & Active Learning."""

from __future__ import annotations

import os
import sys
import unittest
from fractions import Fraction

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "omr_training"))

import run_homr_custom as rhc  # noqa: E402


class TestV5Modules(unittest.TestCase):
    def test_token_duration_fraction(self):
        self.assertEqual(rhc.token_duration_fraction("note_4"), Fraction(1, 4))
        self.assertEqual(rhc.token_duration_fraction("note_8."), Fraction(3, 16))
        self.assertEqual(rhc.token_duration_fraction("note_8.."), Fraction(7, 32))
        self.assertEqual(rhc.token_duration_fraction("note_12"), Fraction(1, 12))
        self.assertEqual(rhc.token_duration_fraction("note_24"), Fraction(1, 24))
        self.assertEqual(rhc.token_duration_fraction("note_0"), Fraction(2, 1))
        self.assertEqual(rhc.token_duration_fraction("note_8G"), Fraction(0))
        self.assertEqual(rhc.token_duration_fraction("rest_4m"), Fraction(0))
        self.assertEqual(rhc.token_duration_fraction("rest_16"), Fraction(1, 16))
        self.assertEqual(rhc.token_duration_fraction("barline"), Fraction(0))

    def test_measure_beat_coherence_scoring(self):
        # Measure 0 (pickup/anacrusis) is never penalized
        self.assertEqual(rhc.score_measure_beat_coherence(Fraction(1, 8), 4, None, bar_index=0), 0.0)
        # Valid 5/8 bar in /8 meter receives positive coherence bonus
        s_58 = rhc.score_measure_beat_coherence(Fraction(5, 8), 8, None, bar_index=1)
        self.assertGreater(s_58, 0.2)
        # Consecutive matching 5/8 bars get extra meter-consistency bonus
        s_58_same = rhc.score_measure_beat_coherence(Fraction(5, 8), 8, Fraction(5, 8), bar_index=2)
        self.assertGreater(s_58_same, s_58)
        # Unexpected bar duration change WITHOUT an explicit time signature is penalized
        s_mismatch_no_ts = rhc.score_measure_beat_coherence(
            Fraction(3, 4), 4, Fraction(2, 4), bar_index=2, saw_time_sig=False
        )
        s_mismatch_with_ts = rhc.score_measure_beat_coherence(
            Fraction(3, 4), 4, Fraction(2, 4), bar_index=2, saw_time_sig=True
        )
        self.assertLess(s_mismatch_no_ts, 0.0)
        self.assertGreater(s_mismatch_with_ts, s_mismatch_no_ts)
        # Valid asymmetric 11/8 bar in /8 meter (e.g. Aman Bol) is rewarded
        self.assertGreater(rhc.score_measure_beat_coherence(Fraction(11, 8), 8, None, bar_index=1), 0.2)
        # Broken fractional bar (5.5/8 = 11/16) is strongly penalized
        self.assertLess(rhc.score_measure_beat_coherence(Fraction(11, 16), 8, Fraction(5, 8), bar_index=2), -0.5)
        # Broken tuplet overflow (1/12 left over) is strongly penalized
        self.assertLess(rhc.score_measure_beat_coherence(Fraction(7, 12), 4, Fraction(1, 2), bar_index=2), -0.5)


if __name__ == "__main__":
    unittest.main()
