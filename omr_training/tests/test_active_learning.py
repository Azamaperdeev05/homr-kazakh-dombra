"""Unit tests for Phase-2 Active Learning triage, per-bar merge, and leak-safe gold export."""

import json
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN_DIR = os.path.join(REPO_ROOT, "omr_training")
if TRAIN_DIR not in sys.path:
    sys.path.insert(0, TRAIN_DIR)

import active_learning as al


def _make_staff_xml(
    bars: list[dict],
    divisions: int = 4,
    fifths: int = 0,
) -> ET.Element:
    root = ET.Element("score-partwise", {"version": "4.0"})
    pl = ET.SubElement(root, "part-list")
    sp = ET.SubElement(pl, "score-part", {"id": "P1"})
    ET.SubElement(sp, "part-name").text = ""
    part = ET.SubElement(root, "part", {"id": "P1"})
    for idx, bar in enumerate(bars, 1):
        m = ET.SubElement(part, "measure", {"number": str(idx)})
        if idx == 1 or bar.get("time"):
            attr = ET.SubElement(m, "attributes")
            if idx == 1:
                ET.SubElement(attr, "divisions").text = str(divisions)
                k = ET.SubElement(attr, "key")
                ET.SubElement(k, "fifths").text = str(fifths)
            if bar.get("time"):
                beats, bt = bar["time"].split("/")
                t = ET.SubElement(attr, "time")
                ET.SubElement(t, "beats").text = beats
                ET.SubElement(t, "beat-type").text = bt
            if idx == 1:
                cl = ET.SubElement(attr, "clef")
                ET.SubElement(cl, "sign").text = "G"
                ET.SubElement(cl, "line").text = "2"
        for dyn in bar.get("dynamics", []):
            d_el = ET.SubElement(m, "direction")
            dt = ET.SubElement(d_el, "direction-type")
            dy = ET.SubElement(dt, "dynamics")
            ET.SubElement(dy, dyn)
        for nspec in bar.get("notes", []):
            n = ET.SubElement(m, "note")
            if nspec.get("grace"):
                ET.SubElement(n, "grace")
            if nspec.get("chord"):
                ET.SubElement(n, "chord")
            if nspec.get("rest"):
                ET.SubElement(n, "rest")
            else:
                p = ET.SubElement(n, "pitch")
                ET.SubElement(p, "step").text = nspec.get("step", "D")
                if nspec.get("alter"):
                    ET.SubElement(p, "alter").text = str(nspec["alter"])
                ET.SubElement(p, "octave").text = str(nspec.get("octave", 4))
            if not nspec.get("grace"):
                ET.SubElement(n, "duration").text = str(nspec.get("dur", divisions))
            ET.SubElement(n, "voice").text = "1"
            if nspec.get("tuplet"):
                tm = ET.SubElement(n, "time-modification")
                ET.SubElement(tm, "actual-notes").text = "3"
                ET.SubElement(tm, "normal-notes").text = "2"
    return root


class TestActiveLearning(unittest.TestCase):
    def test_classify_prioritizes_dynamics_and_formats_kz_diff(self):
        bar_base = {"time": "2/4", "notes": [{"step": "D", "octave": 4, "dur": 4}, {"step": "A", "octave": 4, "dur": 4}]}
        v7_root = _make_staff_xml([bar_base, {"notes": [{"step": "G", "octave": 4, "dur": 8}]}])
        st_bar1 = dict(bar_base, dynamics=["ff"])
        st_root = _make_staff_xml([st_bar1, {"notes": [{"step": "G", "octave": 4, "dur": 8}]}])

        info = al.classify_disagreement(v7_root, st_root, teacher_dist=0.05)
        self.assertIn("dynamics", info["categories"])
        self.assertGreaterEqual(info["priorityScore"], 90.0)
        self.assertEqual(len(info["barDiffs"]), 1)
        self.assertIn("Динамика: ff", info["barDiffs"][0]["stockOnly"])

    def test_classify_detects_grace_and_tuplet_categories(self):
        v7_root = _make_staff_xml([
            {"time": "5/8", "notes": [{"step": "D", "octave": 4, "dur": 4}, {"step": "E", "octave": 4, "dur": 6}]},
            {"notes": [{"step": "G", "octave": 4, "dur": 4, "tuplet": True}, {"step": "A", "octave": 4, "dur": 6}]},
        ])
        st_root = _make_staff_xml([
            {"time": "5/8", "notes": [{"step": "C", "octave": 4, "grace": True}, {"step": "D", "octave": 4, "dur": 4}, {"step": "E", "octave": 4, "dur": 6}]},
            {"notes": [{"step": "G", "octave": 4, "dur": 4}, {"step": "A", "octave": 4, "dur": 6}]},
        ])
        info = al.classify_disagreement(v7_root, st_root, teacher_dist=0.18)
        self.assertIn("grace", info["categories"])
        self.assertIn("tuplet", info["categories"])

    def test_diff_handles_rest_and_pitched_note_at_same_onset_and_duration(self):
        # Regression: sorting 'R' (str) against (step, alter, octave) (tuple) must not raise TypeError
        v7_root = _make_staff_xml([
            {
                "time": "2/4",
                "notes": [
                    {"rest": True, "dur": 4},
                    {"chord": True, "step": "D", "octave": 4, "dur": 4},
                    {"step": "A", "octave": 4, "dur": 4},
                ],
            },
            {"notes": [{"step": "G", "octave": 4, "dur": 8}]},
        ])
        st_root = _make_staff_xml([
            {"time": "2/4", "notes": [{"step": "E", "octave": 4, "dur": 4}, {"step": "A", "octave": 4, "dur": 4}]},
            {"notes": [{"step": "G", "octave": 4, "dur": 8}]},
        ])
        diffs = al.diff_teacher_bars(v7_root, st_root)
        self.assertEqual(len(diffs), 1)
        self.assertTrue(any("үзіліс" in t for t in diffs[0]["v7Only"]))
        self.assertTrue(any("Ре4" in t for t in diffs[0]["v7Only"]))

    def test_select_diverse_al_batch_enforces_quotas_and_per_kui_cap(self):
        cands = []
        # 10 high-score general staves from one kui
        for i in range(10):
            cands.append({
                "sampleId": f"al_k0001-1_s{i:02d}",
                "page": "k0001-1",
                "categories": ["general"],
                "priorityScore": 50.0 - i,
                "teacherDisagreement": 0.1,
            })
        # 4 dynamics staves across distinct kuis
        for i in range(4):
            cands.append({
                "sampleId": f"al_k010{i}-1_s01",
                "page": f"k010{i}-1",
                "categories": ["dynamics"],
                "priorityScore": 80.0 - i,
                "teacherDisagreement": 0.1,
            })
        # 3 tuplet staves across distinct kuis
        for i in range(3):
            cands.append({
                "sampleId": f"al_k020{i}-1_s01",
                "page": f"k020{i}-1",
                "categories": ["tuplet"],
                "priorityScore": 70.0 - i,
                "teacherDisagreement": 0.1,
            })

        picked = al.select_diverse_al_batch(cands, limit=8, max_per_kui=2)
        self.assertEqual(len(picked), 8)
        k1_picked = [c for c in picked if c["page"].startswith("k0001")]
        self.assertLessEqual(len(k1_picked), 2)
        dyn_picked = [c for c in picked if "dynamics" in c["categories"]]
        self.assertGreaterEqual(len(dyn_picked), 2)

    def test_merge_bar_choices_normalizes_different_divisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            v7_p = os.path.join(tmp, "v7.musicxml")
            st_p = os.path.join(tmp, "st.musicxml")
            out_p = os.path.join(tmp, "merged.musicxml")
            # v7 uses divisions=4 (2/4 = 8), stock uses divisions=6 (2/4 = 12)
            v7_root = _make_staff_xml(
                [
                    {"time": "2/4", "notes": [{"step": "D", "octave": 4, "dur": 4}, {"step": "A", "octave": 4, "dur": 4}]},
                    {"notes": [{"step": "F", "octave": 4, "dur": 8}]},
                ],
                divisions=4,
            )
            st_root = _make_staff_xml(
                [
                    {"time": "2/4", "notes": [{"step": "C", "octave": 4, "dur": 6}, {"step": "G", "octave": 4, "dur": 6}]},
                    {"dynamics": ["ff"], "notes": [{"step": "E", "octave": 4, "dur": 12}]},
                ],
                divisions=6,
            )
            ET.ElementTree(v7_root).write(v7_p, encoding="utf-8", xml_declaration=True)
            ET.ElementTree(st_root).write(st_p, encoding="utf-8", xml_declaration=True)

            feat = al.merge_bar_choices(v7_p, st_p, {1: "v7", 2: "stock"}, out_p)
            self.assertEqual(feat["measureCount"], 2)
            self.assertEqual(feat["exactBars"], 2)
            self.assertEqual(feat["dynamics"], ["ff"])
            merged_root = ET.parse(out_p).getroot()
            self.assertEqual(merged_root.findtext(".//attributes/divisions"), "12")
            pitches = [n.findtext("pitch/step") for n in merged_root.findall(".//note")]
            self.assertEqual(pitches, ["D", "A", "E"])

    def test_export_al_verdicts_preserves_existing_and_blocks_locked_titles(self):
        with tempfile.TemporaryDirectory() as tmp:
            al_dir = os.path.join(tmp, "al")
            ds_dir = os.path.join(tmp, "ds")
            os.makedirs(os.path.join(al_dir, "img"))
            os.makedirs(os.path.join(al_dir, "xml"))
            os.makedirs(os.path.join(ds_dir, "images"))
            os.makedirs(os.path.join(ds_dir, "musicxml"))

            # Pre-existing locked test entry in dataset manifest
            with open(os.path.join(ds_dir, "manifest.jsonl"), "w", encoding="utf-8") as mf:
                mf.write(json.dumps({"sampleId": "qosalqa_homr_sys_01", "pieceId": "qosalqa_homr", "title": "Қосалқа"}) + "\n")

            # Dummy PNG and XMLs
            for sid in ("al_k0002-1_s01", "al_k9999-1_s01"):
                with open(os.path.join(al_dir, "img", f"{sid}_scan.png"), "wb") as f:
                    f.write(b"\x89PNG\r\n\x1a\n")
                r = _make_staff_xml([
                    {"time": "2/4", "notes": [{"step": "D", "octave": 4, "dur": 4}, {"step": "A", "octave": 4, "dur": 4}]},
                    {"notes": [{"step": "G", "octave": 4, "dur": 8}]},
                ])
                ET.ElementTree(r).write(os.path.join(al_dir, "xml", f"{sid}_v7.musicxml"), encoding="utf-8", xml_declaration=True)
                ET.ElementTree(r).write(os.path.join(al_dir, "xml", f"{sid}_stock.musicxml"), encoding="utf-8", xml_declaration=True)

            queue = {
                "items": [
                    {
                        "sampleId": "al_k0002-1_s01",
                        "page": "k0002-1",
                        "system": 1,
                        "title": "Балбырауын",
                        "composer": "Құрманғазы",
                        "categories": ["dynamics"],
                        "verdict": "stock",
                        "scanRelPath": "img/al_k0002-1_s01_scan.png",
                        "v7XmlRelPath": "xml/al_k0002-1_s01_v7.musicxml",
                        "stockXmlRelPath": "xml/al_k0002-1_s01_stock.musicxml",
                    },
                    {
                        "sampleId": "al_k9999-1_s01",
                        "page": "k9999-1",
                        "system": 1,
                        "title": "Сары жайлау",  # locked test piece variant -> must be blocked!
                        "composer": "Тәттімбет",
                        "categories": ["grace"],
                        "verdict": "v7",
                        "scanRelPath": "img/al_k9999-1_s01_scan.png",
                        "v7XmlRelPath": "xml/al_k9999-1_s01_v7.musicxml",
                        "stockXmlRelPath": "xml/al_k9999-1_s01_stock.musicxml",
                    },
                ]
            }
            with open(os.path.join(al_dir, "queue.json"), "w", encoding="utf-8") as qf:
                json.dump(queue, qf, ensure_ascii=False)

            res = al.export_al_verdicts_to_dataset(al_dir, ds_dir)
            self.assertTrue(res["ok"])
            self.assertEqual(res["exportedActiveLearning"], 1)
            self.assertEqual(res["skippedLeak"], 1)
            self.assertEqual(res["totalDatasetSamples"], 2)
            self.assertTrue(os.path.isfile(os.path.join(ds_dir, "musicxml", "al_k0002-1_s01.musicxml")))
            self.assertFalse(os.path.isfile(os.path.join(ds_dir, "musicxml", "al_k9999-1_s01.musicxml")))

    def test_review_server_save_al_verdicts_validates_and_persists(self):
        app_dir = os.path.join(REPO_ROOT, "omr_review_app")
        if app_dir not in sys.path:
            sys.path.insert(0, app_dir)
        import server as review_server

        with tempfile.TemporaryDirectory() as tmp:
            q_path = os.path.join(tmp, "queue.json")
            with open(q_path, "w", encoding="utf-8") as qf:
                json.dump(
                    {"items": [{"sampleId": "al_k0002-1_s01", "verdict": "", "barChoices": {}, "comment": ""}]},
                    qf,
                )
            old_q = review_server.AL_QUEUE_PATH
            try:
                review_server.AL_QUEUE_PATH = q_path
                res = review_server.save_al_verdicts([
                    {
                        "sampleId": "al_k0002-1_s01",
                        "verdict": "mixed",
                        "barChoices": {"1": "v7", "2": "stock", "bad": "hack"},
                        "comment": "2-такт Stock дұрыс",
                    },
                    {"sampleId": "al_k0002-1_s01", "verdict": "invalid_verdict"},
                ])
                self.assertTrue(res["ok"])
                self.assertEqual(res["changed"], 1)
                with open(q_path, encoding="utf-8") as sf:
                    saved = json.load(sf)
                it = saved["items"][0]
                self.assertEqual(it["verdict"], "mixed")
                self.assertEqual(it["barChoices"], {"1": "v7", "2": "stock"})
                self.assertEqual(it["comment"], "2-такт Stock дұрыс")
            finally:
                review_server.AL_QUEUE_PATH = old_q


if __name__ == "__main__":
    unittest.main()
