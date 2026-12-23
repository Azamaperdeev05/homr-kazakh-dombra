#!/usr/bin/env python3
"""
Build the `v18` training pack (`omr_training/dombra_train_pack_v18.zip`):
  - 3,000 fresh upgraded Note Atlas v2 staves (with v18 rapid grace-note chains, dense 16th
    double-beams, two-voice 6/8 shertpe, close П/V/б/с bowing/fingering overlays, and
    dotted/broken mimeograph degradations)
  - All real Kazakh book staves, grace-note grafts, and spliced real bars from `build_pack_v16`
  - Clean user-verified `train`-split real staves from `omr_review_app/check_v18/` (strictly
    excluding all `exam`-split kuis so the 19-staff v18 exam remains 100% leak-free!)
"""

from __future__ import annotations

import collections
import copy
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import build_v17


def _merge_bar_xmls_to_staff(bar_xmls: list[str]) -> str:
    """Merge standalone single-measure MusicXML strings into a clean single-staff MusicXML."""
    root = ET.Element("score-partwise", {"version": "4.0"})
    pl = ET.SubElement(root, "part-list")
    sp = ET.SubElement(pl, "score-part", {"id": "P1"})
    ET.SubElement(sp, "part-name").text = ""
    part = ET.SubElement(root, "part", {"id": "P1"})

    prev_div = prev_key = prev_time = prev_clef = None
    for idx, xstr in enumerate(bar_xmls, start=1):
        m_src = ET.fromstring(xstr).find(".//measure")
        if m_src is None:
            raise ValueError(f"Bar {idx} has no <measure>")
        m = copy.deepcopy(m_src)
        m.set("number", str(idx))
        # Deduplicate repeated attributes across measures while keeping changes
        attr = m.find("attributes")
        if attr is not None:
            for tag, prev_val_name in (("divisions", "div"), ("key", "key"), ("time", "time"), ("clef", "clef")):
                el = attr.find(tag)
                if el is not None:
                    sig = ET.tostring(el, encoding="unicode")
                    if idx > 1 and (
                        (prev_val_name == "div" and sig == prev_div)
                        or (prev_val_name == "key" and sig == prev_key)
                        or (prev_val_name == "time" and sig == prev_time)
                        or (prev_val_name == "clef" and sig == prev_clef)
                    ):
                        attr.remove(el)
                    else:
                        if prev_val_name == "div":
                            prev_div = sig
                        elif prev_val_name == "key":
                            prev_key = sig
                        elif prev_val_name == "time":
                            prev_time = sig
                        elif prev_val_name == "clef":
                            prev_clef = sig
            if len(attr) == 0:
                m.remove(attr)
        part.append(m)
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def extract_verified_check_v18_train(out_dir: str) -> list[tuple[dict, str, str]]:
    """
    Extract clean `train`-split staves from `omr_review_app/check_v18/` where every bar is either:
      - user-confirmed OK (`not wrong`), OR
      - user-selected alternative model (`alt >= 0`), OR
      - unanimous across all 3 models & meter-valid (Group B visual-only stem/slash flag).
    Strictly excludes all `exam`-split kuis.
    """
    cdir = os.path.join(REPO, "omr_review_app", "check_v18")
    q_path = os.path.join(cdir, "queue.json")
    m_path = os.path.join(cdir, "marks.json")
    if not (os.path.isfile(q_path) and os.path.isfile(m_path)):
        return []

    with open(q_path, encoding="utf-8") as f:
        queue = json.load(f)
    with open(m_path, encoding="utf-8") as f:
        marks = json.load(f)

    dst_img = os.path.join(out_dir, "real_check_v18", "images")
    dst_xml = os.path.join(out_dir, "real_check_v18", "musicxml")
    os.makedirs(dst_img, exist_ok=True)
    os.makedirs(dst_xml, exist_ok=True)

    added: list[tuple[dict, str, str]] = []
    for it in queue:
        if it.get("role") != "train":
            continue
        mk = marks.get(it["id"])
        if not mk or not mk.get("done") or mk.get("skipped"):
            continue
        wrong = mk.get("wrong") or {}
        bar_xmls: list[str] = []
        ok_staff = True
        for bidx, bar in enumerate(it["bars"]):
            w = wrong.get(str(bidx))
            if w is None:
                bar_xmls.append(bar["xml"])
            elif isinstance(w.get("alt"), int) and 0 <= w["alt"] < len(bar["alts"]):
                bar_xmls.append(bar["alts"][w["alt"]]["xml"])
            elif bar["doubt"] == 0 and not bar["alts"] and not w.get("why") and w.get("alt") is None:
                # Group B: all 3 models 100% agreed & meter fits (visual-only stem/slash mark)
                bar_xmls.append(bar["xml"])
            else:
                ok_staff = False
                break
        if not ok_staff or not bar_xmls:
            continue

        src_img = os.path.join(cdir, "img", it["img"])
        if not os.path.isfile(src_img):
            continue
        sid = f"chk18_{it['id']}"
        xml_str = _merge_bar_xmls_to_staff(bar_xmls)
        img_out = os.path.join(dst_img, f"{sid}.png")
        xml_out = os.path.join(dst_xml, f"{sid}.musicxml")
        shutil.copy2(src_img, img_out)
        with open(xml_out, "w", encoding="utf-8") as f:
            f.write(xml_str)
        sample = {
            "sampleId": sid,
            "pieceId": f"check_v18_{it['id'].split('_')[0]}",
            "source": "real_gold",
            "image": f"real_check_v18/images/{sid}.png",
            "musicxml": f"real_check_v18/musicxml/{sid}.musicxml",
        }
        added.append((sample, img_out, xml_out))
    return added


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--append-only", action="store_true", help="Append verified check_v18 staves to existing v18 zip")
    args = ap.parse_args()

    out_dir = os.path.join(HERE, "build_pack_v18")
    zip_path = os.path.join(HERE, "dombra_train_pack_v18.zip")

    if not args.append_only:
        build_v17.build_v17(
            out_dir=out_dir,
            zip_path=zip_path,
            num_atlas=3000,
            seed=1818,
            atlas_only=False,
            base_pack=os.path.join(HERE, "build_pack_v16"),
            curriculum=False,
            mscore_share=0.60,
        )

    extra = extract_verified_check_v18_train(out_dir)
    if extra:
        # Append verified check_v18 train staves to pack_manifest.json and zip
        with open(os.path.join(out_dir, "pack_manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        # Normalize any prior bad entries and deduplicate by sampleId
        manifest["samples"] = [s for s in manifest["samples"] if not str(s.get("id", "")).startswith("chk18_") and not str(s.get("sampleId", "")).startswith("chk18_")]
        existing_ids = {s["sampleId"] for s in manifest["samples"]}
        added_now = []
        for sample, img_p, xml_p in extra:
            if sample["sampleId"] not in existing_ids:
                manifest["samples"].append(sample)
                added_now.append((sample, img_p, xml_p))
        for s in manifest["samples"]:
            assert "sampleId" in s and "image" in s and "musicxml" in s and "source" in s, f"Bad entry: {s}"
        manifest["total"] = len(manifest["samples"])
        manifest["sources"] = dict(collections.Counter(s["source"] for s in manifest["samples"]))
        manifest["version"] = "v18"
        manifest["checkV18TrainAdded"] = len(extra)

        m_path = os.path.join(out_dir, "pack_manifest.json")
        with open(m_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

        # Update zip with new real_check_v18 files + updated manifest
        tmp_zip = zip_path + ".tmp"
        with zipfile.ZipFile(zip_path, "r") as zin, zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename == "pack_manifest.json" or item.filename.startswith("real_check_v18/"):
                    continue
                zout.writestr(item, zin.read(item.filename))
            for sample, img_p, xml_p in added_now:
                zout.write(img_p, sample["image"])
                zout.write(xml_p, sample["musicxml"])
            zout.write(m_path, "pack_manifest.json")
        os.replace(tmp_zip, zip_path)
        print(
            f"[v18] Added {len(added_now)} verified real_check_v18 train staves -> "
            f"total={manifest['total']} sources={manifest['sources']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
