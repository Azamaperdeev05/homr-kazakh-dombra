import os
import random
import sys
import unittest
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(os.path.dirname(os.path.dirname(HERE)), "omr_review_app", "check")]

import truth  # noqa: E402

try:
    import synthetic_v15
except ImportError:  # needs numpy and opencv
    synthetic_v15 = None


def open_triplets(notes):
    """Triplet notes outside of a <tuplet>: homr's label reader would take them for plain notes."""
    inside, bad = False, 0
    for n in notes:
        if n.tag != "note" or n.find("chord") is not None:
            continue
        marks = [t.get("type") for t in n.findall("notations/tuplet")]
        inside |= "start" in marks
        bad += n.find("time-modification") is not None and not inside
        inside &= "stop" not in marks
    return bad + inside


class TestTripletLabels(unittest.TestCase):
    def test_checked_bars_mark_triplets(self):
        m = truth.measure("[B4+G4:t B4+G4:t B4+G4:t] [B4+G4:.25 D5+G4:.25]", 24)
        self.assertEqual(sum(n.find("time-modification") is not None and n.find("chord") is None for n in m.iter("note")), 3)
        self.assertEqual(open_triplets(m), 0)

    @unittest.skipIf(synthetic_v15 is None, "numpy or opencv is missing")
    def test_atlas_marks_triplets(self):
        atlas, seen = synthetic_v15.Atlas(random.Random(1)), 0
        for _ in range(60):
            notes = atlas._fill(F(4), 1, "up", 0, {}, True, F(1, 8))
            seen += sum(n.find("time-modification") is not None for n in notes)
            self.assertEqual(open_triplets(notes), 0)
        self.assertGreater(seen, 0)


if __name__ == "__main__":
    unittest.main()
