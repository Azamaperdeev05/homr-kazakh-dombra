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


class TestPhase1TrainHelpers(unittest.TestCase):
    def test_freeze_encoder_stages_protects_stem_and_early_stages_only(self):
        from train_helpers import freeze_encoder_stages

        class _FakeParam:
            def __init__(self, n: int):
                self._n = n
                self.requires_grad = True

            def numel(self) -> int:
                return self._n

        class _FakeModel:
            def __init__(self):
                self._params = {
                    "encoder.model.stem.0.weight": _FakeParam(100),
                    "encoder.model.stages.0.blocks.0.conv_dw.bias": _FakeParam(96),
                    "encoder.model.stages.1.blocks.0.conv_dw.weight": _FakeParam(192),
                    "encoder.model.stages.2.blocks.0.conv_dw.weight": _FakeParam(384),
                    "encoder.proj.weight": _FakeParam(512),
                    "decoder.net.to_logits_pitch.weight": _FakeParam(1000),
                }

            def named_parameters(self):
                return self._params.items()

        m = _FakeModel()
        frozen, trainable = freeze_encoder_stages(m, 2)
        self.assertEqual(frozen, 100 + 96 + 192)
        self.assertEqual(trainable, 384 + 512 + 1000)
        self.assertFalse(m._params["encoder.model.stem.0.weight"].requires_grad)
        self.assertFalse(m._params["encoder.model.stages.0.blocks.0.conv_dw.bias"].requires_grad)
        self.assertFalse(m._params["encoder.model.stages.1.blocks.0.conv_dw.weight"].requires_grad)
        self.assertTrue(m._params["encoder.model.stages.2.blocks.0.conv_dw.weight"].requires_grad)
        self.assertTrue(m._params["encoder.proj.weight"].requires_grad)
        self.assertTrue(m._params["decoder.net.to_logits_pitch.weight"].requires_grad)

    def test_normalized_symbol_edit_distance_and_summary(self):
        from train_helpers import normalized_symbol_edit_distance, summarize_autoreg_eval

        gt = [("BOS", ".", "."), ("clef_G2", "_", "_"), ("note_8", "D4", "_"), ("note_8", "A4", "_"), ("EOS", ".", ".")]
        pred_exact = [("clef_G2", "_", "_"), ("note_8", "D4", "_"), ("note_8", "A4", "_")]
        pred_one_err = [("clef_G2", "_", "_"), ("note_8", "D4", "_"), ("note_8", "G4", "_")]
        self.assertEqual(normalized_symbol_edit_distance(pred_exact, gt), 0.0)
        self.assertAlmostEqual(normalized_symbol_edit_distance(pred_one_err, gt), 1 / 3, places=5)

        summ = summarize_autoreg_eval([0.0, 0.02, 0.98], [False, False, False], severe_threshold=0.35)
        self.assertEqual(summ["numSamples"], 3)
        self.assertEqual(summ["severeCount"], 1)
        self.assertEqual(summ["truncatedCount"], 0)

    def test_candidate_that_breaks_a_staff_the_baseline_reads_is_dropped(self):
        from train_helpers import choose_autoreg_candidate, count_new_collapses, summarize_autoreg_eval

        no = [False] * 4
        base = summarize_autoreg_eval([0.0, 0.1, 0.0, 0.9], no)  # the last staff is synthetic
        breaks = summarize_autoreg_eval([0.0, 0.0, 0.42, 0.0], no)  # like v11/v12: better mean, one new collapse
        safe = summarize_autoreg_eval([0.0, 0.1, 0.1, 0.5], no)
        for m in (breaks, safe):
            m["newCollapses"] = count_new_collapses(base, m, num_real=3)
        self.assertEqual((breaks["newCollapses"], safe["newCollapses"]), (1, 0))
        self.assertEqual(count_new_collapses(None, breaks, num_real=3), 0)
        self.assertLess(breaks["meanNed"], safe["meanNed"])
        self.assertEqual(choose_autoreg_candidate({"breaks": breaks, "safe": safe}), "safe")

    def test_choose_autoreg_candidate_avoids_severe_collapses_and_respects_tolerance(self):
        from train_helpers import choose_autoreg_candidate

        cands = {
            "0.7": {"meanNed": 0.0242, "severeCount": 0},
            "0.85": {"meanNed": 0.0240, "severeCount": 0},
            "1.0": {"meanNed": 0.0210, "severeCount": 1},  # lower meanNed but has a catastrophic collapse!
        }
        # Must reject 1.0 despite lower meanNed because severeCount=1 > 0; within 0.0005 tolerance prefers 0.7
        self.assertEqual(choose_autoreg_candidate(cands, prefer_order=["0.7", "0.85", "1.0"], tolerance=0.0005), "0.7")
        # With zero tolerance picks strict lowest meanNed among severeCount==0 (0.85)
        self.assertEqual(choose_autoreg_candidate(cands, prefer_order=["0.7", "0.85", "1.0"], tolerance=0.0), "0.85")

    def test_worker_uses_strip_naturals(self):
        with open(os.path.join(TRAIN_DIR, "colab_finetune_worker.py"), encoding="utf-8") as fh:
            worker_src = fh.read()
        with open(os.path.join(TRAIN_DIR, "colab_mine_worker.py"), encoding="utf-8") as fh:
            mine_src = fh.read()
        self.assertIn("strip_naturals(normalize_barlines_and_repeats(", worker_src)
        self.assertIn("strip_naturals(normalize_barlines_and_repeats(", mine_src)

    def test_boost_dynamic_entries_oversamples_only_dynamic_staves(self):
        import tempfile
        from train_helpers import boost_dynamic_entries

        with tempfile.TemporaryDirectory() as tmp:
            t_dyn = os.path.join(tmp, "a.tokens")
            t_plain = os.path.join(tmp, "b.tokens")
            with open(t_dyn, "w", encoding="utf-8") as f:
                f.write("clef_G2 _ _ _ _ upper\ndynamic_ff . . . . upper\nnote_8 D6 _ _ _ upper\n")
            with open(t_plain, "w", encoding="utf-8") as f:
                f.write("clef_G2 _ _ _ _ upper\nnote_8 D4 _ _ _ upper\n")
            entries = [f"{tmp}/a.png,{t_dyn}", f"{tmp}/b.png,{t_plain}"]
            extra, cnt = boost_dynamic_entries(entries, factor=3)
            self.assertEqual(cnt, 1)
            self.assertEqual(len(extra), 2)
            self.assertTrue(all(e == entries[0] for e in extra))
            self.assertEqual(boost_dynamic_entries(entries, factor=1), ([], 0))


if __name__ == "__main__":
    unittest.main()
