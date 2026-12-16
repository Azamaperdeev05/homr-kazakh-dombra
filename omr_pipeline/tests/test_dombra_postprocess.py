#!/usr/bin/env python3
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dombra_postprocess import postprocess_musicxml  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_QOSALQA = os.path.join(REPO_ROOT, "omr_output", "qosalqa_homr", "qosalqa_homr_raw.musicxml")


class TestDombraPostProcess(unittest.TestCase):
    def test_repairs_qosalqa_raw(self):
        self.assertTrue(os.path.isfile(RAW_QOSALQA), "Raw homr MusicXML must exist for regression test")
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "repaired.musicxml")
            log = postprocess_musicxml(RAW_QOSALQA, out, title="Қосалқа", composer="Дина Нұрпейісова")

            # 1. All spurious non-initial clefs removed
            self.assertEqual(log.removed_clefs, 4)
            self.assertGreaterEqual(log.restored_clef_notes, 80)

            tree = ET.parse(out)
            root = tree.getroot()
            clefs = [(int(m.attrib["number"]), c.findtext("sign"), c.findtext("line"))
                     for m in root.findall(".//measure") for c in m.findall(".//clef")]
            self.assertEqual(clefs, [(1, "G", "2")])

            # 2. Bogus E#5 in m.72 reconciled to natural E5 (no alter element)
            m72 = root.find(".//measure[@number='72']")
            alters_m72 = [(n.findtext("pitch/step"), n.findtext("pitch/alter")) for n in m72.findall("note")]
            self.assertNotIn(("E", "1"), alters_m72)

            # 3. Stray v2 rest in m.45 removed
            m45 = root.find(".//measure[@number='45']")
            self.assertEqual(len(m45.findall(".//rest")), 0)

            # 4. Overflowing 3/8 bars (m.59, m.63) fixed to exact 18 divisions
            for mnum in (59, 63):
                m = root.find(f".//measure[@number='{mnum}']")
                v1_durs = [int(n.findtext("duration")) for n in m.findall("note")
                           if n.find("chord") is None and (n.findtext("voice") or "1") == "1"]
                self.assertEqual(sum(v1_durs), 18, f"m.{mnum} should sum to 18 (3/8)")

            # 5. Missing tuplets restored (m.22 triplet, m.33 & m.56 sextuplets, m.78 merged sextuplet)
            self.assertGreaterEqual(log.fixed_tuplets, 4)
            m33 = root.find(".//measure[@number='33']")
            v1_33 = [int(n.findtext("duration")) for n in m33.findall("note") if n.find("chord") is None]
            self.assertEqual(sum(v1_33), 24, "m.33 should sum to exact 2/4 (24)")

            m78 = root.find(".//measure[@number='78']")
            sext_notes = [n for n in m78.findall("note")
                          if n.find("chord") is None and n.findtext("time-modification/actual-notes") == "6"]
            self.assertEqual(len(sext_notes), 6)

            # 6. Metadata applied cleanly
            self.assertEqual(root.findtext(".//part-list/score-part/part-name"), "Домбыра")
            self.assertEqual(root.findtext(".//identification/creator[@type='composer']"), "Дина Нұрпейісова")


if __name__ == "__main__":
    unittest.main()
