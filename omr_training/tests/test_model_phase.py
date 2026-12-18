#!/usr/bin/env python3
"""Model phase: WiSE-FT interpolation/selection and the local staff evaluation CLI parsing."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

TRAIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(TRAIN_DIR)
sys.path.insert(0, TRAIN_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "benchmarks"))

from wise_ft import choose_alpha, interpolate_state_dicts, parse_alphas  # noqa: E402


class TestWiseFt(unittest.TestCase):
    def setUp(self):
        self.pre = {"w": np.zeros((2, 2), np.float32), "b": np.ones(3, np.float32), "step": np.array([7])}
        self.ft = {"w": np.full((2, 2), 4.0, np.float32), "b": np.full(3, 3.0, np.float32), "step": np.array([9])}

    def test_endpoints(self):
        self.assertTrue(np.allclose(interpolate_state_dicts(self.pre, self.ft, 0.0)["w"], 0.0))
        self.assertTrue(np.allclose(interpolate_state_dicts(self.pre, self.ft, 1.0)["w"], 4.0))

    def test_midpoint_and_non_float_kept(self):
        out = interpolate_state_dicts(self.pre, self.ft, 0.25)
        self.assertTrue(np.allclose(out["w"], 1.0))
        self.assertTrue(np.allclose(out["b"], 1.5))
        self.assertEqual(int(out["step"][0]), 9)

    def test_shape_mismatch_keeps_finetuned(self):
        pre = dict(self.pre, w=np.zeros((3, 3), np.float32))
        self.assertTrue(np.allclose(interpolate_state_dicts(pre, self.ft, 0.5)["w"], 4.0))

    def test_choose_alpha_prefers_smaller_within_tolerance(self):
        scores = {0.5: 0.9990, 0.7: 0.9995, 1.0: 0.9996}
        self.assertEqual(choose_alpha(scores), 1.0)
        self.assertEqual(choose_alpha(scores, tolerance=0.0002), 0.7)
        self.assertEqual(choose_alpha({0.5: 2.0, 1.0: 1.0}, higher_is_better=False), 1.0)

    def test_parse_alphas(self):
        self.assertEqual(parse_alphas("1.0, 0.5,0.7"), [0.5, 0.7, 1.0])
        self.assertEqual(parse_alphas(""), [])
        with self.assertRaises(ValueError):
            parse_alphas("1.5")


class TestEvalStavesCli(unittest.TestCase):
    def test_parse_variant(self):
        from eval_staves import parse_variant

        self.assertEqual(parse_variant("stock=stock"), ("stock", "stock", []))
        self.assertEqual(
            parse_variant("v5b=models/homr_dombra_v5:--dombra-mode,--beam-size,4"),
            ("v5b", "models/homr_dombra_v5", ["--dombra-mode", "--beam-size", "4"]),
        )
        with self.assertRaises(ValueError):
            parse_variant("nonsense")


if __name__ == "__main__":
    unittest.main()
