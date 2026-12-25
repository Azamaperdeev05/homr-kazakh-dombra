#!/usr/bin/env python3
"""TDD unit tests for omr_training/grpo_tromr.py (musical reward, anti-hacking, GRPO math, TrOMR KV-cache parity)."""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch = None

try:
    import x_transformers
except ImportError:
    x_transformers = None

TRAIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOMR_SRC = os.path.join(TRAIN_DIR, "_homr_src")
for p in (TRAIN_DIR, HOMR_SRC):
    if p not in sys.path:
        sys.path.insert(0, p)

import grpo_tromr as grpo  # noqa: E402


def _sym(rhythm: str, pitch: str = "nonote", lift: str = "nonote") -> SimpleNamespace:
    return SimpleNamespace(
        rhythm=rhythm,
        pitch=pitch,
        lift=lift,
        articulation="nonote",
        slur="nonote",
        position="nonote",
    )


class TestGrpoMusicalReward(unittest.TestCase):
    def test_meter_reward_prefers_exact_triplet_bar_over_broken_rhythm(self):
        # 2/4 bar with six 8th-triplets (note_12 = 1/12 each -> 6/12 = 2/4) fills 2/4 exactly;
        # misread as straight 8th notes (note_8 = 1/8 each -> 6/8 = 3/4) overflows!
        exact = [
            _sym("clef_G2"), _sym("timeSignature2/4"),
            _sym("note_12", "G4"), _sym("note_12", "A4"), _sym("note_12", "B4"),
            _sym("note_12", "A4"), _sym("note_12", "G4"), _sym("note_12", "F4"),
            _sym("barline"),
        ]
        broken = [
            _sym("clef_G2"), _sym("timeSignature2/4"),
            _sym("note_8", "G4"), _sym("note_8", "A4"), _sym("note_8", "B4"),
            _sym("note_8", "A4"), _sym("note_8", "G4"), _sym("note_8", "F4"),
            _sym("barline"),
        ]
        # Unlabeled mode (using broken greedy as ref)
        r_exact = grpo.compute_musical_reward(exact, ref_syms=broken, visual_noteheads=6)
        r_broken = grpo.compute_musical_reward(broken, ref_syms=broken, visual_noteheads=6)
        self.assertGreater(r_exact, r_broken + 0.20)

        # Labeled mode (with exact as GT)
        r_lab_exact = grpo.compute_musical_reward(exact, gt_syms=exact)
        r_lab_broken = grpo.compute_musical_reward(broken, gt_syms=exact)
        self.assertGreater(r_lab_exact, r_lab_broken + 0.30)

    def test_anti_reward_hacking_rejects_dropped_melody(self):
        # Reference has 8 notes in 2/4 (broken as 8th notes -> 4/4 instead of 2/4)
        ref = [
            _sym("clef_G2"), _sym("timeSignature2/4"),
            _sym("note_8", "G4"), _sym("note_8", "A4"), _sym("note_8", "B4"), _sym("note_8", "C5"),
            _sym("note_8", "B4"), _sym("note_8", "A4"), _sym("note_8", "G4"), _sym("note_8", "D4"),
            _sym("barline"),
        ]
        # Genuine fix: same 8 pitches as 16th notes -> exact 2/4!
        genuine_fix = [
            _sym("clef_G2"), _sym("timeSignature2/4"),
            _sym("note_16", "G4"), _sym("note_16", "A4"), _sym("note_16", "B4"), _sym("note_16", "C5"),
            _sym("note_16", "B4"), _sym("note_16", "A4"), _sym("note_16", "G4"), _sym("note_16", "D4"),
            _sym("barline"),
        ]
        # Hacking rollout: drops 6 notes and writes two quarter notes to fake a 2/4 bar!
        hacked = [
            _sym("clef_G2"), _sym("timeSignature2/4"),
            _sym("note_4", "G4"), _sym("note_4", "D4"),
            _sym("barline"),
        ]
        r_gen = grpo.compute_musical_reward(genuine_fix, ref_syms=ref, visual_noteheads=8)
        r_ref = grpo.compute_musical_reward(ref, ref_syms=ref, visual_noteheads=8)
        r_hack = grpo.compute_musical_reward(hacked, ref_syms=ref, visual_noteheads=8)
        self.assertGreater(r_gen, r_ref)
        self.assertLess(r_hack, r_ref)

    def test_anti_collapse_penalizes_loops_truncation_and_bad_grammar(self):
        good = [
            _sym("clef_G2"), _sym("timeSignature2/4"),
            _sym("note_4", "G4"), _sym("note_4", "A4"),
            _sym("barline"),
        ]
        looped = [_sym("clef_G2"), _sym("timeSignature2/4")] + [_sym("note_16", "G4")] * 16 + [_sym("barline")]
        bad_grammar = [
            _sym("clef_G2"), _sym("timeSignature2/4"),
            _sym("note_4", "G4"), _sym("chord"), _sym("chord"), _sym("note_4", "A4"),
            _sym("barline"), _sym("barline"),
        ]
        r_good = grpo.compute_musical_reward(good, ref_syms=good)
        r_loop = grpo.compute_musical_reward(looped, ref_syms=good)
        r_bad = grpo.compute_musical_reward(bad_grammar, ref_syms=good)
        r_trunc = grpo.compute_musical_reward(good, ref_syms=good, max_seq_len=len(good) + 1)
        self.assertGreater(r_good, r_loop + 0.3)
        self.assertGreater(r_good, r_bad + 0.1)
        self.assertGreater(r_good, r_trunc + 0.4)


class TestGrpoMathAndDecoderParity(unittest.TestCase):
    def test_group_advantages_normalized_and_flat_skipped(self):
        adv = grpo.compute_group_advantages([1.0, 0.6, 0.4, 0.0])
        self.assertIsNotNone(adv)
        assert adv is not None
        self.assertAlmostEqual(sum(adv) / len(adv), 0.0, places=5)
        self.assertGreater(adv[0], 0.0)
        self.assertLess(adv[-1], 0.0)
        self.assertIsNone(grpo.compute_group_advantages([0.5, 0.5, 0.5, 0.5]))

    @unittest.skipIf(torch is None, "torch not installed in this python")
    def test_clipped_grpo_loss_and_schulman_kl(self):
        lp_old = torch.tensor([[-1.0, -0.5], [-1.0, -0.5]])
        lp_ref = lp_old.clone()
        lp_new = lp_old.clone().requires_grad_(True)
        mask = torch.ones_like(lp_old, dtype=torch.bool)
        adv = torch.tensor([1.0, -1.0])

        loss, stats = grpo.compute_grpo_loss(lp_new, lp_old, lp_ref, adv, mask, clip_eps=0.2, beta_kl=0.04)
        self.assertAlmostEqual(stats["kl"], 0.0, places=5)
        loss.backward()
        # Positive advantage on row 0 -> gradient w.r.t. lp_new is negative (pushes lp_new UP)
        self.assertTrue((lp_new.grad[0] < 0).all())
        # Negative advantage on row 1 -> gradient w.r.t. lp_new is positive (pushes lp_new DOWN)
        self.assertTrue((lp_new.grad[1] > 0).all())

        # KL is strictly positive when lp_new shifts away from lp_ref
        lp_shifted = lp_old + 0.3
        _, stats_s = grpo.compute_grpo_loss(lp_shifted, lp_old, lp_ref, adv, mask, clip_eps=0.2, beta_kl=0.04)
        self.assertGreater(stats_s["kl"], 0.01)

    @unittest.skipIf(torch is None or x_transformers is None, "torch + x_transformers required")
    def test_batched_sampling_matches_parallel_logprobs_and_backward_on_tiny_tromr(self):
        """Verify KV-cache batched rollout log-probs match parallel log-probs and produce finite GRPO gradients."""
        from homr.transformer.configs import Config
        from training.architecture.transformer.decoder import get_decoder

        torch.manual_seed(7)
        cfg = Config()
        cfg.decoder_dim = 64
        cfg.decoder_depth = 8
        cfg.decoder_heads = 4
        cfg.max_seq_len = 24
        dec = get_decoder(cfg)
        dec.eval()
        dec.device = torch.device("cpu")

        # Dummy encoder context (1, 16, 64)
        ctx = torch.randn(1, 16, 64)
        rollout = grpo.sample_tromr_group(dec, ctx, group_size=4, max_steps=12, temperature=0.8, top_p=0.95)
        self.assertEqual(len(rollout.symbols), 4)
        self.assertEqual(rollout.r_seq.shape[0], 4)

        # Verify parallel non-cached log-probs match cached sampling log-probs!
        lp_parallel = grpo.compute_rollout_logprobs(dec, ctx.expand(4, -1, -1), rollout)
        diff = (lp_parallel - rollout.old_logprobs).abs() * rollout.valid_mask.float()
        max_diff = float(diff.max().item())
        self.assertLess(max_diff, 1e-3, f"KV-cache vs parallel log-prob mismatch: max_diff={max_diff}")

        # Verify full GRPO backward step produces finite non-zero gradients on decoder weights
        adv = torch.tensor([1.0, 0.3, -0.3, -1.0])
        loss, _ = grpo.compute_grpo_loss(lp_parallel, rollout.old_logprobs, rollout.old_logprobs, adv, rollout.valid_mask)
        loss.backward()
        r_grad = dec.net.to_logits_rhythm.weight.grad
        self.assertIsNotNone(r_grad)
        self.assertTrue(torch.isfinite(r_grad).all())
        self.assertGreater(float(r_grad.abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
