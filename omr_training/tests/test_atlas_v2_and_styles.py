#!/usr/bin/env python3
"""Unit tests for Note Atlas v2 (`atlas_v2.py`) and the 18-style Kazakh real-book engine (`book_styles.py`)."""

from __future__ import annotations

import os
import random
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.dirname(HERE)
HOMR_SRC = os.path.join(TRAIN_DIR, "_homr_src")
for p in (TRAIN_DIR, HOMR_SRC):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import cv2
    import numpy as np
    import atlas_v2
    import book_styles as bs
except ImportError:
    cv2 = np = atlas_v2 = bs = None

try:
    import homr.transformer.vocabulary as voc
    import homr_fixes as hf
    from homr.circle_of_fifths import strip_naturals
    from homr.transformer.configs import default_config
    from training.omr_datasets.music_xml_parser import (
        music_xml_file_to_tokens,
        normalize_barlines_and_repeats,
    )
    from training.transformer.data_loader import MAX_ALLOWED_LEDGER_LINES
    from training.transformer.training_vocabulary import max_ledger_lines, read_tokens, to_decoder_branches, token_lines_to_str
    HAS_HOMR = True
except ImportError:
    HAS_HOMR = False


def _make_synthetic_staff_image(w: int = 1400, h: int = 200) -> "np.ndarray":
    """Draw a clean deterministic 5-line staff with noteheads and beams for fast unit testing."""
    img = np.full((h, w), 255, dtype=np.uint8)
    top_y, unit = 64, 14
    for k in range(5):
        y = top_y + k * unit
        cv2.line(img, (40, y), (w - 40, y), 0, 2)
    # Draw beams + stems + noteheads
    for x in range(180, w - 100, 75):
        cv2.ellipse(img, (x, top_y + 2 * unit), (8, 6), -20, 0, 360, 0, -1)
        cv2.line(img, (x + 7, top_y + 2 * unit), (x + 7, top_y - 24), 0, 2)
    cv2.rectangle(img, (187, top_y - 28), (w - 168, top_y - 21), 0, -1)
    cv2.rectangle(img, (187, top_y - 16), (w - 168, top_y - 10), 0, -1)
    return img


@unittest.skipIf(atlas_v2 is None, "numpy/opencv/pillow missing")
class TestAtlasV2(unittest.TestCase):
    def test_all_four_modes_generate_valid_xml_with_balanced_symbols(self):
        atlas = atlas_v2.AtlasV2(random.Random(101))
        modes_seen = set()
        clefs_seen = set()
        types_seen = set()
        tuplets_seen = set()
        arts_seen = set()
        accs_seen = set()
        for mode in ("dombra_atlas", "kui_idioms", "symbol_atlas", "clefs_atlas", "dense_complex"):
            for _ in range(25):
                root, actual = atlas.system(forced_mode=mode)
                self.assertEqual(actual, mode)
                modes_seen.add(actual)
                for c in root.findall(".//clef"):
                    sign = c.findtext("sign")
                    line = c.findtext("line")
                    octv = c.findtext("clef-octave-change") or ""
                    clefs_seen.add(f"{sign}{line}_{octv}")
                for t in root.findall(".//note/type"):
                    types_seen.add(t.text)
                for tm in root.findall(".//time-modification"):
                    tuplets_seen.add((int(tm.findtext("actual-notes")), int(tm.findtext("normal-notes"))))
                for tag in ("staccato", "accent", "fermata", "trill-mark", "mordent", "tremolo"):
                    if root.find(f".//{tag}") is not None:
                        arts_seen.add(tag)
                for ac in root.findall(".//accidental"):
                    accs_seen.add(ac.text)
        self.assertEqual(modes_seen, {"dombra_atlas", "kui_idioms", "symbol_atlas", "clefs_atlas", "dense_complex"})
        self.assertIn("64th", types_seen)
        self.assertIn("whole", types_seen)
        self.assertTrue({(3, 2), (5, 4), (7, 4)}.issubset(tuplets_seen))
        self.assertTrue({"F4_", "C3_", "C4_", "G2_"}.issubset(clefs_seen))
        self.assertTrue({"staccato", "accent", "trill-mark", "mordent"}.issubset(arts_seen))
        self.assertTrue({"sharp", "flat", "natural", "double-sharp", "flat-flat"}.issubset(accs_seen))

    @unittest.skipIf(not HAS_HOMR, "homr training parser not available in this Python")
    def test_homr_token_and_bar_length_exactness(self):
        atlas = atlas_v2.AtlasV2(random.Random(202))
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(60):
                root, _ = atlas.system()
                xp = os.path.join(tmp, f"a_{i}.musicxml")
                tp = os.path.join(tmp, f"a_{i}.tokens")
                ET.ElementTree(root).write(xp, encoding="utf-8", xml_declaration=True)
                parts = music_xml_file_to_tokens(xp)
                raw_syms = normalize_barlines_and_repeats(parts[0])
                syms = strip_naturals(raw_syms)
                with open(tp, "w", encoding="utf-8") as f:
                    f.write(token_lines_to_str(syms))
                parsed = read_tokens(tp)
                to_decoder_branches(parsed)
                self.assertLessEqual(len(parsed), default_config.max_seq_len - 2)
                self.assertLessEqual(max_ledger_lines(parsed), MAX_ALLOWED_LEDGER_LINES)
                xml_tuplets = sum(1 for _ in root.iter("time-modification"))
                tok_tuplets = sum(x.is_tuplet() for x in raw_syms if x.rhythm.startswith(("note", "rest")))
                self.assertEqual(xml_tuplets, tok_tuplets)
                meters, meter = [], None
                for m in root.iter("measure"):
                    if m.findtext("attributes/time/beats"):
                        meter = Fraction(int(m.findtext("attributes/time/beats")), int(m.findtext("attributes/time/beat-type")))
                    meters.append(meter)
                bars = hf._bars(raw_syms, {"key": None, "meter": None}, voc)
                self.assertEqual(len(bars), len(meters))
                for bar, mtr in zip(bars, meters):
                    if bar["music"] and mtr is not None:
                        self.assertEqual(bar["length"], mtr)


@unittest.skipIf(bs is None, "numpy/opencv/pillow missing")
class TestBookStyles(unittest.TestCase):
    def test_all_24_styles_produce_valid_distinct_bgr_images(self):
        self.assertEqual(len(bs.BOOK_STYLES), 24)
        self.assertEqual(set(bs.BOOK_STYLES), set(bs.STYLE_WEIGHTS_DEFAULT.keys()))
        self.assertAlmostEqual(sum(bs.STYLE_WEIGHTS_DEFAULT.values()), 1.0, places=5)

        clean = _make_synthetic_staff_image()
        ghosts = [clean]
        means = {}
        for idx, style in enumerate(bs.BOOK_STYLES):
            rng = random.Random(500 + idx)
            rng_np = np.random.default_rng(500 + idx)
            out = bs.apply_book_style(clean, style, rng, rng_np, textures=[], ghost_bank=ghosts)
            self.assertEqual(out.ndim, 3, style)
            self.assertEqual(out.shape[2], 3, style)
            self.assertEqual(out.dtype, np.uint8, style)
            self.assertGreater(out.shape[1], 1000, style)
            self.assertGreater(out.shape[0], 100, style)
            # Must still have both paper and dark ink pixels (never blank or solid black)
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            self.assertGreater(float(gray.max() - gray.min()), 60.0, style)
            means[style] = float(gray.mean())

        # Aged dark paper should be noticeably darker on average than overexposed/clean
        self.assertLess(means["underexposed_dark_paper"], means["clean_modern_engraved"] - 15.0)
        self.assertLess(means["aged_yellow_paper"], means["clean_modern_engraved"] - 5.0)

    def test_overlays_and_real_scan_aug(self):
        clean = _make_synthetic_staff_image()
        rng = random.Random(77)
        rng_np = np.random.default_rng(77)
        with_ov = bs.apply_kazakh_book_overlays(clean, rng, mode="dombra_atlas", force_pencil=True)
        self.assertEqual(with_ov.ndim, 2)
        self.assertEqual(with_ov.shape[1], clean.shape[1])
        # Overlays added real ink pixels
        self.assertGreater(int((with_ov < 180).sum()), int((clean < 180).sum()))

        bgr = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
        for seed in range(10):
            aug = bs.apply_real_scan_style_aug(bgr, random.Random(seed), np.random.default_rng(seed))
            self.assertEqual(aug.ndim, 3)
            self.assertEqual(aug.shape[2], 3)

    def test_pick_style_curriculum_levels(self):
        rng = random.Random(42)
        l1 = [bs.pick_style(rng, level=1) for _ in range(300)]
        l3 = [bs.pick_style(rng, level=3) for _ in range(300)]
        self.assertIn("clean_modern_engraved", l1)
        self.assertNotIn("clean_modern_engraved", l3)

    def test_hard_mining_weight_and_sample_selection(self):
        import mine_hard_synthetic_colab as mh

        neds = {
            "clean_modern_engraved": [0.01, 0.01],
            "handwritten_fountain_ink": [0.30, 0.35],
            "phone_photo_shadow_lamp": [0.22, 0.25],
        }
        w = mh.compute_targeted_weights(neds)
        self.assertAlmostEqual(sum(w.values()), 1.0, places=3)
        # Hardest styles must get boosted above clean_modern_engraved relative to their base weights
        self.assertGreater(
            w["handwritten_fountain_ink"] / bs.STYLE_WEIGHTS_DEFAULT["handwritten_fountain_ink"],
            w["clean_modern_engraved"] / bs.STYLE_WEIGHTS_DEFAULT["clean_modern_engraved"],
        )
        per = [{"sampleId": f"s{i}", "ned": i * 0.03} for i in range(10)]
        hard = mh.select_hard_samples(per, top_fraction=0.3, min_ned=0.05)
        self.assertEqual(hard, ["s9", "s8", "s7"])


if __name__ == "__main__":
    unittest.main()
