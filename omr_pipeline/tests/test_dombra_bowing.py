#!/usr/bin/env python3
"""TDD unit & real-book tests for Kazakh dombra П/V bowing detection and exact notehead alignment."""

from __future__ import annotations

import glob
import os
import sys
import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

PIPE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(PIPE_DIR)
sys.path.insert(0, PIPE_DIR)

import dombra_bowing as db  # noqa: E402

DATASET_IMG_DIR = os.path.join(REPO_ROOT, "dombra_dataset", "images")
DATASET_XML_DIR = os.path.join(REPO_ROOT, "dombra_dataset", "musicxml")

REAL_BOOK_GT = [
    (
        "aman_bol_sheshem_aman_bol_kuy_sys_01",
        {(0, 0): "П", (0, 1): "V", (0, 2): "П", (0, 3): "П", (0, 4): "V", (0, 5): "П", (0, 6): "V", (0, 7): "П"},
    ),
    (
        "qosalqa_homr_sys_01",
        {(0, 0): "П", (0, 1): "V", (0, 2): "П", (0, 3): "П", (0, 4): "V", (1, 0): "П", (1, 1): "V", (1, 2): "П", (1, 3): "V"},
    ),
    (
        "qosalqa_homr_sys_06",
        {(0, 0): "П", (0, 1): "П", (0, 2): "П", (0, 3): "V", (1, 0): "П", (1, 1): "П", (1, 2): "П"},
    ),
    (
        "qosalqa_homr_sys_20",
        {(3, 0): "П", (3, 2): "П", (3, 3): "П", (3, 4): "V"},
    ),
    (
        "qosalqa_homr_sys_22",
        {(2, 0): "П", (2, 1): "V", (2, 2): "П", (2, 3): "П", (2, 4): "V"},
    ),
]


def _draw_p_mark(img: np.ndarray, cx: int, y_top: int, w: int = 22, h: int = 18) -> None:
    x0 = cx - w // 2
    cv2.rectangle(img, (x0, y_top), (x0 + w, y_top + max(4, h // 3)), 0, -1)
    cv2.rectangle(img, (x0, y_top), (x0 + max(3, w // 6), y_top + h), 0, -1)
    cv2.rectangle(img, (x0 + w - max(3, w // 6), y_top), (x0 + w, y_top + h), 0, -1)


def _draw_v_mark(img: np.ndarray, cx: int, y_top: int, w: int = 16, h: int = 22) -> None:
    x0 = cx - w // 2
    cv2.line(img, (x0, y_top), (cx, y_top + h), 0, 3)
    cv2.line(img, (x0 + w, y_top), (cx, y_top + h), 0, 3)


def _extract_v1_bowing_map(root: ET.Element) -> dict[tuple[int, int], str]:
    out: dict[tuple[int, int], str] = {}
    for mi, m in enumerate(root.findall(".//measure")):
        ni = 0
        for el in m:
            if el.tag == "note":
                if el.find("chord") is not None or el.find("rest") is not None or el.find("grace") is not None:
                    continue
                if (el.findtext("voice") or "1") != "1":
                    continue
                if el.find(".//technical/down-bow") is not None:
                    out[(mi, ni)] = "П"
                elif el.find(".//technical/up-bow") is not None:
                    out[(mi, ni)] = "V"
                ni += 1
    return out


class TestDombraBowing(unittest.TestCase):
    def test_detects_narrow_soviet_v_and_wide_p_marks(self):
        img = np.full((220, 900), 255, dtype=np.uint8)
        for k in range(5):
            cv2.line(img, (40, 100 + k * 14), (860, 100 + k * 14), 0, 2)
        # Wide flat П (aspect ~ 1.65) and tall narrow Soviet V (aspect ~ 0.38)
        _draw_p_mark(img, 240, 56, w=26, h=16)
        _draw_v_mark(img, 360, 48, w=12, h=30)
        _draw_p_mark(img, 480, 56, w=25, h=15)
        _draw_v_mark(img, 600, 48, w=11, h=29)

        marks, _ = db.detect_bowing_marks(img)
        seq = "".join("П" if m.kind == "down-bow" else "V" for m in marks)
        self.assertEqual(seq, "ПVПV")

    def test_rejects_fermata_and_beam_connected_to_staff(self):
        img = np.full((220, 900), 255, dtype=np.uint8)
        for k in range(5):
            cv2.line(img, (40, 100 + k * 14), (860, 100 + k * 14), 0, 2)
        # Draw a rounded fermata arch + dot above the staff
        cv2.ellipse(img, (300, 74), (16, 14), 0, 180, 360, 0, 3)
        cv2.circle(img, (300, 72), 3, 0, -1)
        # Draw a short 8th-note beam + two stems touching the top staff line
        cv2.rectangle(img, (500, 66), (542, 72), 0, -1)
        cv2.rectangle(img, (500, 66), (503, 102), 0, -1)
        cv2.rectangle(img, (539, 66), (542, 102), 0, -1)

        marks, _ = db.detect_bowing_marks(img)
        self.assertEqual(marks, [])

    def test_rejects_p_embedded_inside_text_word(self):
        img = np.full((220, 900), 255, dtype=np.uint8)
        for k in range(5):
            cv2.line(img, (40, 110 + k * 14), (860, 110 + k * 14), 0, 2)
        # Draw a tight 5-letter word where the 3rd glyph looks exactly like П
        # Letters spaced only 5px apart horizontally at y=36..54
        cv2.rectangle(img, (200, 36), (216, 54), 0, 3)  # 'O'
        cv2.rectangle(img, (222, 36), (236, 54), 0, -1)  # solid block letter
        _draw_p_mark(img, 252, 36, w=18, h=18)           # 'П' inside word
        cv2.rectangle(img, (268, 36), (282, 54), 0, 3)  # 'O'
        cv2.rectangle(img, (288, 36), (304, 54), 0, -1)  # block letter

        marks, _ = db.detect_bowing_marks(img)
        self.assertEqual(marks, [])

    def test_exact_notehead_alignment_on_uneven_measure_widths(self):
        """Measure 1 takes 65% of staff width (2 notes); Measure 2 takes 35% (4 notes).
        Rhythmic interpolation drifts badly here; exact barline+notehead alignment lands 100% exact."""
        img = np.full((240, 1000), 255, dtype=np.uint8)
        top_y, d = 100, 14
        for k in range(5):
            cv2.line(img, (40, top_y + k * d), (960, top_y + k * d), 0, 2)
        # Internal barline at x=640 (Measure 1 is super wide, Measure 2 is compressed!)
        cv2.line(img, (640, top_y), (640, top_y + 4 * d), 0, 2)

        # Draw 2 noteheads in Measure 1 at x=220, 480 and 4 noteheads in Measure 2 at x=700, 770, 840, 910
        note_xs = [220, 480, 700, 770, 840, 910]
        for nx in note_xs:
            cv2.ellipse(img, (nx, top_y + 2 * d), (9, 7), -15, 0, 360, 0, -1)
            cv2.line(img, (nx + 8, top_y + 2 * d), (nx + 8, top_y - 20), 0, 2)

        # Place П above m1#2 (x=480), V above m2#1 (x=700), and П above m2#4 (x=910)
        _draw_p_mark(img, 480, 42, w=20, h=18)
        _draw_v_mark(img, 700, 40, w=16, h=20)
        _draw_p_mark(img, 910, 42, w=20, h=18)

        score_xml = """<score-partwise version="4.0"><part-list><score-part id="P1"><part-name/></score-part></part-list>
<part id="P1">
  <measure number="1"><attributes><divisions>4</divisions><time><beats>2</beats><beat-type>4</beat-type></time></attributes>
    <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
    <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
  </measure>
  <measure number="2">
    <note><pitch><step>B</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type></note>
    <note><pitch><step>A</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type></note>
    <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type></note>
    <note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type></note>
  </measure>
</part></score-partwise>"""
        root = ET.fromstring(score_xml)
        res = db.inject_bowing_into_measures(img, root.findall(".//measure"))
        self.assertEqual(res["detectedTotal"], 3)
        self.assertEqual(res["injectedIntoMusicXML"], 3)
        got = _extract_v1_bowing_map(root)
        self.assertEqual(got, {(0, 1): "П", (1, 0): "V", (1, 3): "П"})

    def test_real_kazakh_books_exact_note_alignment_and_zero_false_positives(self):
        """Benchmark on 5 real Kazakh book staves (33 printed П/V marks) + 26 clean negative staves."""
        tot_tp = tot_fp = tot_fn = 0
        for stem, gt_map in REAL_BOOK_GT:
            img_p = os.path.join(DATASET_IMG_DIR, f"{stem}.png")
            xml_p = os.path.join(DATASET_XML_DIR, f"{stem}.musicxml")
            if not (os.path.isfile(img_p) and os.path.isfile(xml_p)):
                self.skipTest(f"Missing dataset fixture {stem}")
            root = ET.parse(xml_p).getroot()
            for tech in root.findall(".//technical"):
                for tag in ("down-bow", "up-bow"):
                    for el in list(tech.findall(tag)):
                        tech.remove(el)
            db.inject_bowing_into_measures(img_p, root.findall(".//measure"))
            pred_map = _extract_v1_bowing_map(root)
            tot_tp += sum(1 for k, v in gt_map.items() if pred_map.get(k) == v)
            tot_fp += sum(1 for k, v in pred_map.items() if gt_map.get(k) != v)
            tot_fn += sum(1 for k, v in gt_map.items() if pred_map.get(k) != v)

        prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
        rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        self.assertGreaterEqual(f1, 0.94, f"Expected F1 >= 0.94, got P={prec:.3f} R={rec:.3f} F1={f1:.3f} (TP={tot_tp} FP={tot_fp} FN={tot_fn})")

        # Zero false positives on all 26 negative gold staves (which include tempo text & fermatas!)
        pos_stems = {s for s, _ in REAL_BOOK_GT}
        false_pos_staves = []
        for img_p in sorted(glob.glob(os.path.join(DATASET_IMG_DIR, "*.png"))):
            stem = os.path.splitext(os.path.basename(img_p))[0]
            if stem in pos_stems:
                continue
            marks, _ = db.detect_bowing_marks(img_p)
            if marks:
                false_pos_staves.append((stem, len(marks)))
        self.assertEqual(false_pos_staves, [], f"False positives on clean gold staves: {false_pos_staves}")


if __name__ == "__main__":
    unittest.main()
