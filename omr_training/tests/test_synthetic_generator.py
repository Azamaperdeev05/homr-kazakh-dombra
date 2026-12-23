#!/usr/bin/env python3
import os
import sys
import tempfile
import unittest
import music21
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from generate_synthetic_dombra import build_training_pack  # noqa: E402


class TestSyntheticDombraGenerator(unittest.TestCase):
    def test_generates_valid_musicxml_and_degraded_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = os.path.join(tmp, "pack")
            zip_out = os.path.join(tmp, "pack.zip")
            meta = build_training_pack(pack_dir, num_synthetic=12, seed=7, zip_path=zip_out)
            self.assertEqual(meta["syntheticCount"], 12)
            self.assertTrue(os.path.isfile(zip_out))

            # Verify every generated MusicXML parses cleanly in music21 and its PNG is valid
            for i in range(1, 13):
                xp = os.path.join(pack_dir, "synthetic", "musicxml", f"synth_{i:05d}.musicxml")
                ip = os.path.join(pack_dir, "synthetic", "images", f"synth_{i:05d}.png")
                self.assertTrue(os.path.isfile(xp))
                self.assertTrue(os.path.isfile(ip))
                score = music21.converter.parse(xp)
                self.assertGreaterEqual(len(score.parts[0].getElementsByClass("Measure")), 3)
                with Image.open(ip) as im:
                    self.assertEqual(im.width, 1400)
                    self.assertGreater(im.height, 80)


if __name__ == "__main__":
    unittest.main()
