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

    def test_parse_time_signature_token(self):
        self.assertEqual(rhc.parse_time_signature_token("timeSignature5/8"), (Fraction(5, 8), 8))
        self.assertEqual(rhc.parse_time_signature_token("timeSignature3/4"), (Fraction(3, 4), 4))
        self.assertEqual(rhc.parse_time_signature_token("timeSignature12/8"), (Fraction(12, 8), 8))
        self.assertEqual(rhc.parse_time_signature_token("timeSignature/4"), (None, 4))
        self.assertEqual(rhc.parse_time_signature_token("note_8"), (None, 0))

    def test_target_meter_and_bar0_overflow(self):
        # Bar 0 exact match rewarded, short pickup allowed, overflow penalized
        self.assertGreater(
            rhc.score_measure_beat_coherence(Fraction(5, 8), 8, None, bar_index=0, target_meter=Fraction(5, 8)), 0.5
        )
        self.assertEqual(
            rhc.score_measure_beat_coherence(Fraction(1, 8), 8, None, bar_index=0, target_meter=Fraction(5, 8)), 0.0
        )
        self.assertLess(
            rhc.score_measure_beat_coherence(Fraction(7, 8), 8, None, bar_index=0, target_meter=Fraction(5, 8)), -1.0
        )
        # Interior bar matching explicit target_meter strongly beats non-matching bar
        s_ok = rhc.score_measure_beat_coherence(Fraction(3, 4), 4, Fraction(3, 4), bar_index=2, target_meter=Fraction(3, 4))
        s_bad = rhc.score_measure_beat_coherence(Fraction(5, 8), 4, Fraction(3, 4), bar_index=2, target_meter=Fraction(3, 4))
        self.assertGreater(s_ok, 1.5)
        self.assertLess(s_bad, -1.5)

    def test_analyze_staff_meter_health(self):
        class _Sym:
            def __init__(self, rhythm, position="upper"):
                self.rhythm = rhythm
                self.position = position

        # Clean 5/8 staff (3 bars, including trailing bar without barline)
        clean = [
            _Sym("clef_G2"), _Sym("timeSignature5/8"),
            _Sym("note_4"), _Sym("note_8"), _Sym("note_4"), _Sym("barline"),
            _Sym("note_8"), _Sym("note_8"), _Sym("note_8"), _Sym("note_4"), _Sym("barline"),
            _Sym("note_4"), _Sym("note_4"), _Sym("note_8"),
        ]
        h_clean = rhc.analyze_staff_meter_health(clean)
        self.assertEqual(h_clean.total_bars, 3)
        self.assertEqual(h_clean.broken_frac_bars, 0)
        self.assertEqual(h_clean.drift_bars, 0)
        self.assertTrue(h_clean.is_clean)

        # Broken trailing bar with orphan triplet (note_24 x 2 = 1/12)
        broken = clean[:-1] + [_Sym("note_24"), _Sym("note_24")]
        h_broken = rhc.analyze_staff_meter_health(broken)
        self.assertGreater(h_broken.broken_frac_bars, 0)
        self.assertFalse(h_broken.is_clean)

        # Valid mid-staff meter change (5/8 -> 3/8) must remain clean!
        changed = [
            _Sym("timeSignature5/8"), _Sym("note_4"), _Sym("note_4"), _Sym("note_8"), _Sym("barline"),
            _Sym("timeSignature3/8"), _Sym("note_8"), _Sym("note_8"), _Sym("note_8"), _Sym("barline"),
        ]
        self.assertTrue(rhc.analyze_staff_meter_health(changed).is_clean)

    def test_select_best_beam_candidate_safety_gate(self):
        # Meter-clean candidate with slightly lower log-prob beats meter-broken greedy
        greedy = rhc.BeamCandidateEval(idx=0, mean_lp=-0.12, total_bars=4, valid_bars=2, broken_frac_bars=1, drift_bars=1)
        clean_alt = rhc.BeamCandidateEval(idx=1, mean_lp=-0.18, total_bars=4, valid_bars=4, broken_frac_bars=0, drift_bars=0)
        halluc = rhc.BeamCandidateEval(idx=2, mean_lp=-0.70, total_bars=4, valid_bars=4, broken_frac_bars=0, drift_bars=0)
        self.assertEqual(rhc.select_best_beam_candidate(greedy, [clean_alt, halluc]), 1)
        # If only alternative collapsed in log-prob, keep greedy!
        self.assertEqual(rhc.select_best_beam_candidate(greedy, [halluc]), 0)


if __name__ == "__main__":
    unittest.main()
