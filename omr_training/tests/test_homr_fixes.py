import os
import sys
import unittest
from fractions import Fraction as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import homr_fixes as hf  # noqa: E402

E, Q, S = F(1, 8), F(1, 4), F(1, 16)


class TestMeterTuplets(unittest.TestCase):
    def test_short_bar_keeps_its_triplets(self):
        # 2/4 bar (quarter + eighth triplet) on a page of 3/4 bars: homr removed the triplet
        self.assertTrue(hf.keep_tuplets(F(2, 4), F(5, 8), F(2, 4), typical=F(3, 4)))

    def test_invented_tuplets_are_still_removed(self):
        self.assertFalse(hf.keep_tuplets(F(5, 12), F(5, 8), F(5, 8), typical=F(5, 8)))

    def test_without_a_time_signature_homrs_rule_stays(self):
        self.assertFalse(hf.keep_tuplets(F(2, 4), F(5, 8), None, typical=F(3, 4)))
        self.assertTrue(hf.keep_tuplets(F(3, 4), F(9, 8), None, typical=F(3, 4)))

    def test_missed_triplets_are_found_from_the_meter(self):
        plain = lambda *d: [(x, x in (E, S)) for x in d]
        self.assertEqual(hf.missed_triplets(plain(E, E, E, E, E, E, Q), F(3, 4)), (0, 3))
        self.assertEqual(hf.missed_triplets(plain(Q, E, E, E), F(2, 4)), (1,))
        self.assertIsNone(hf.missed_triplets(plain(Q, Q, Q, Q), F(3, 4)))  # nothing fits


class TestMeterAndSystems(unittest.TestCase):
    def test_smudged_meter_is_corrected_from_the_bars(self):
        two = [F(2, 4)] * 20 + [F(7, 16)] * 3
        self.assertEqual(hf.corrected_meter((3, 4), 4, two, {F(3, 4): 1}), (2, 4))
        self.assertEqual(hf.corrected_meter(None, 4, [F(3, 4)] * 2, {}), (3, 4))  # upper digit missing
        self.assertEqual(hf.corrected_meter((3, 8), 8, [F(5, 8)], {F(5, 8): 3, F(3, 8): 1}), (5, 8))

    def test_meter_stays_when_bars_fit_or_disagree(self):
        self.assertIsNone(hf.corrected_meter((3, 4), 4, [F(3, 4), F(2, 4), F(2, 4), F(2, 4)], {}))
        self.assertIsNone(hf.corrected_meter((3, 4), 4, [F(2, 4), F(5, 8), F(7, 8), F(1, 4)], {}))
        self.assertIsNone(hf.corrected_meter((3, 4), 4, [F(2, 4)], {F(3, 4): 1}))  # one odd bar proves nothing
        self.assertIsNone(hf.corrected_meter((10, 8), 8, [F(9, 8)], {F(9, 8): 4}))  # a lost note, not a 9/8 bar

    def test_only_stray_systems_are_taken_apart(self):
        self.assertTrue(hf.separate_systems([2, 1, 1, 1, 1, 2]))
        self.assertFalse(hf.separate_systems([2, 2, 2, 2]))


class _Symbol:
    """The part of homr's EncodedSymbol that merging needs."""

    def __init__(self, rhythm, pitch="_"):
        self.rhythm, self.pitch, self.position = rhythm, pitch, "upper"

    def get_duration(self):
        return type("D", (), {"fraction": F(1, int(self.rhythm.split("_")[1]))})


class _Vocabulary:
    EncodedSymbol = _Symbol

    @staticmethod
    def _group_into_chords(symbols):
        return [[s] for s in symbols]

    @staticmethod
    def _flatten_chords(chords):
        return [s for c in chords for s in c]

    @staticmethod
    def _group_into_measures(chords):
        out = [[]]
        for c in chords:
            out[-1].append(c)
            if "barline" in c[0].rhythm:
                out.append([])
        return [m for m in out if m]


def _line(text):
    return [_Symbol(*t.split(":")) for t in text.split()] + [_Symbol("newline")]


class TestSecondReader(unittest.TestCase):
    HEAD = "clef_G2 keySignature_1 timeSignature2/4 "

    def merged(self, main, second):
        out, n = hf.merge_voice(main, second, _Vocabulary)
        return " ".join(s.rhythm + (":" + s.pitch if s.pitch != "_" else "") for s in out), n

    def test_bar_that_fits_replaces_one_that_does_not(self):
        main = _line(self.HEAD + "note_4:A4 note_4:B4 barline note_4:C5 note_8:D5 barline note_4:E5 note_4:E5 doublebarline")
        second = _line(self.HEAD + "note_2:A4 barline note_4:C5 note_4:D5 barline note_4:E5 note_8:E5 barline")
        text, n = self.merged(main, second)
        self.assertEqual(n, 1)
        self.assertEqual(text, self.HEAD + "note_4:A4 note_4:B4 barline note_4:C5 note_4:D5 barline note_4:E5 note_4:E5 doublebarline newline")

    def test_lost_bar_does_not_shift_the_others(self):
        main = _line(self.HEAD + "note_4:A4 note_4:A4 barline note_4:C5 note_8:D5 barline note_4:G5 note_4:G5 barline")
        second = _line(self.HEAD + "note_4:C5 note_4:D5 barline note_4:G5 note_4:G5 barline")
        text, n = self.merged(main, second)
        self.assertEqual(n, 1)
        self.assertIn("note_4:A4 note_4:A4 barline note_4:C5 note_4:D5 barline", text)

    def test_nothing_is_taken_when_key_or_meter_differ(self):
        main = _line(self.HEAD + "note_4:C5 note_8:D5 barline")
        for head in ("clef_G2 keySignature_2 timeSignature2/4 ", "clef_G2 keySignature_1 timeSignature3/8 "):
            second = _line(head + ("note_4:C5 note_4:D5 barline" if "2/4" in head else "note_4:C5 note_8:F5 barline"))
            self.assertEqual(self.merged(main, second)[1], 0)
        self.assertEqual(hf.merge_voice(main, main + main, _Vocabulary), (main, 0))  # other number of lines

    def test_meter_is_carried_to_the_next_line(self):
        main = _line(self.HEAD + "note_4:A4 note_4:A4 barline") + _line("clef_G2 keySignature_1 note_4:C5 note_8:D5 barline")
        second = _line(self.HEAD + "note_4:A4 note_4:A4 barline") + _line("clef_G2 keySignature_1 note_4:C5 note_4:D5 barline")
        self.assertEqual(self.merged(main, second)[1], 1)

    def test_bar_length_with_two_voices(self):
        two = [[("u", Q), ("l", E)], [("l", E)], [("u", E), ("l", Q)], [("u", E)]]
        self.assertEqual(hf.bar_length(two), F(1, 2))
        self.assertEqual(hf.bar_length([]), 0)


class TestStaffFinder(unittest.TestCase):
    def page(self, broken: bool):
        try:
            import cv2  # noqa: F401
            import numpy as np
        except ImportError:
            self.skipTest("needs numpy and OpenCV")
        import staff_finder as sf

        rng = np.random.default_rng(0)
        g = np.full((1200, 1900), 255, np.uint8)
        tops = [150, 400, 650, 900]
        for i, top in enumerate(tops):
            for k in range(5):
                keep = rng.random(1600 // 8) > (0.45 if broken and i == 2 else 0.0)
                row = np.repeat(keep, 8)
                g[top + 15 * k:top + 15 * k + 2, 150:1750][:, row] = 0
        return sf, g, tops

    def test_broken_staff_is_found(self):
        sf, g, tops = self.page(broken=True)
        found = sf.find_staves(g)
        self.assertEqual(len(found), 4)
        for s, top in zip(found, tops):
            self.assertLess(abs(s.top(950) - top), 3)
            self.assertAlmostEqual(s.unit, 15, delta=0.6)

    def test_good_homr_staves_are_kept_and_pieces_replaced(self):
        sf, g, tops = self.page(broken=True)
        homr = [(150, 1750, 150, 15.0), (150, 1750, 400, 15.0), (150, 500, 650, 15.0), (900, 1100, 650, 15.0), (150, 1750, 900, 15.0)]
        plan = sf.repair_staves(g, homr)
        self.assertEqual([p if isinstance(p, int) else "ours" for p in plan], [0, 1, "ours", 4])

    def test_page_without_staves_stays_empty(self):
        sf, g, tops = self.page(broken=False)
        import numpy as np

        rng, text = np.random.default_rng(1), np.full_like(g, 255)
        for top in range(100, 1100, 44):  # rows of letters: dark spots in a band, no unbroken lines
            band = rng.random((22 // 2, 1600 // 6)) < 0.35
            text[top:top + 22, 150:150 + 6 * band.shape[1]][np.kron(band, np.ones((2, 6))).astype(bool)] = 0
        self.assertEqual(sf.repair_staves(text, []), [])
        self.assertEqual(len(sf.repair_staves(g, [])), 4)

    def test_added_staff_must_look_like_the_others(self):
        sf, g, tops = self.page(broken=False)
        for k in range(1, 4):  # a page head with one rule and two faint ones is not a staff
            g[400 + 15 * k:402 + 15 * k, 150:1750] = 255
        homr = [(150, 1750, t, 15.0) for t in (150, 650, 900)]
        self.assertEqual(sf.repair_staves(g, homr), [0, 1, 2])

    def test_only_broken_lines_are_redrawn(self):
        import importlib.util

        if not importlib.util.find_spec("numpy"):
            self.skipTest("needs numpy")
        import numpy as np

        sf, g, tops = self.page(broken=True)
        xs = np.arange(150, 1750, 10.0)
        for i, top in enumerate(tops):
            ys = np.stack([np.full(len(xs), top + 15.0 * k) for k in range(5)], 1)
            before = g.copy()
            printed = sf.heal_lines(g, xs, ys, 15.0)
            self.assertEqual(printed < 0.85, i == 2)
            self.assertEqual(bool((before != g).any()), i == 2)
        self.assertGreater(float((g[650:652, 160:1740].min(0) < 128).mean()), 0.99)

    def test_staff_tta_views_and_pitch_overlap(self):
        import importlib.util

        self.assertAlmostEqual(hf._pitch_overlap({"D4": 2, "A4": 2}, {"D4": 2, "A4": 2}), 1.0)
        self.assertAlmostEqual(hf._pitch_overlap({"D4": 2, "A4": 2}, {"G5": 4}), 0.0)
        self.assertGreaterEqual(hf._pitch_overlap({"D4": 2, "A4": 2}, {"D4": 2, "A4": 1, "B4": 1}), 0.7)

        if not (importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy")):
            self.skipTest("needs cv2 and numpy")
        import numpy as np

        img = np.full((120, 600, 3), 255, dtype=np.uint8)
        img[40:80, 100:500] = 40
        for mode in ("faded_heal", "crisp_debold"):
            out = hf.make_staff_tta_view(img, mode)
            self.assertEqual(out.shape, img.shape)
            self.assertEqual(out.dtype, img.dtype)


if __name__ == "__main__":
    unittest.main()
