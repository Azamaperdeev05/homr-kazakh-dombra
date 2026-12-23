import os
import random
import sys
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import numpy as np
    import real_bars as rb
    import staff_finder as sf
except ImportError:  # needs numpy and opencv
    rb = None

U = 14


def staff_picture(widths, stems=()):
    """A drawn staff with bar lines after each width, a clef-like blot and stems with heads."""
    w = 20 + sum(widths) + 10
    g = np.full((200, w), 250, np.uint8)
    top = 70
    for k in range(5):
        g[top + k * U:top + k * U + 2, 10:20 + sum(widths) + 2] = 0
    g[top - 10:top + 4 * U + 12, 24:44] = 0
    x = 20
    for q in widths:
        x += q
        g[top:top + 4 * U + 2, x:x + 3] = 0
    for s in stems:
        g[top - 30:top + 3 * U, s:s + 2] = 0
        g[top + 3 * U - 7:top + 3 * U + 7, s - 14:s + 2] = 0
    return g, sf.FoundStaff(10, w - 8, np.array([0.0, float(top)]), float(U), 1.0)


def bar(notes, attributes="", extra=""):
    one = "<note><pitch><step>C</step><octave>5</octave></pitch><duration>12</duration><voice>1</voice><type>quarter</type>%s</note>"
    return ET.fromstring(f"<measure>{attributes}{(one % extra) * notes}</measure>")


HEAD = "<attributes><divisions>12</divisions><key><fifths>0</fifths></key><clef><sign>G</sign><line>2</line></clef></attributes>"


@unittest.skipIf(rb is None, "numpy or opencv is missing")
class TestRealBars(unittest.TestCase):
    def setUp(self):
        self.gray, self.staff = staff_picture([200, 130, 130], stems=(90, 130, 170, 250, 290, 380, 420))
        self.bars = [bar(3, HEAD), bar(2), bar(2)]

    def test_cuts_at_bar_lines(self):
        cut = rb.cut_staff(self.gray, self.staff, self.bars, "ns_k0001-1_s01", 7)
        self.assertEqual([b["index"] for b in cut], [0, 1, 2])
        self.assertTrue(cut[0]["first"] and cut[2]["last"] and not cut[1]["last"])
        self.assertAlmostEqual(cut[1]["picture"].shape[1] / 16, 130 / U, delta=0.6)

    def test_refuses_a_wrong_number_of_bars(self):
        self.assertEqual(rb.cut_staff(self.gray, self.staff, self.bars[:2], "ns_k0001-1_s01", 7), [])

    def test_drops_untrusted_and_open_bars(self):
        self.bars[1] = bar(2, extra='<notations><slur type="start" number="1"/></notations>')
        cut = rb.cut_staff(self.gray, self.staff, self.bars, "ns_k0001-1_s01", 7, good=[True, True, False])
        self.assertEqual([b["index"] for b in cut], [0])

    def test_joined_label_has_the_same_bars(self):
        cut = rb.cut_staff(self.gray, self.staff, self.bars, "ns_k0001-1_s01", 7)
        picture, root = rb.join([cut[0], cut[1], cut[1]], random.Random(1))
        measures = root.find("part").findall("measure")
        self.assertEqual([len(m.findall("note")) for m in measures], [3, 2, 2])
        self.assertEqual(measures[0].findtext("attributes/divisions"), "48")
        self.assertEqual({d.text for d in root.iter("duration")}, {"48"})
        self.assertGreater(picture.shape[1], 400)


if __name__ == "__main__":
    unittest.main()
