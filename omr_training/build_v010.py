#!/usr/bin/env python3
"""
Build the `mula v0.1.0` training pack (`omr_training/dombra_train_pack_v010.zip`):
  - Reuses all verified samples from `build_pack_v18` (27 real_gold, 2,306 real/spliced/grafts,
    22 real_val_only, 3,000 upgraded Note Atlas v2 staves, authentic paper textures)
  - Adds all brand-new dual-teacher-verified real Kazakh book staves from `noisy_student_real_r5`
    (deduplicated against existing samples, strictly leak-checked against locked test staves,
    old exam pages, check_v18 exam pages, and synthetic test kuis!)
"""

from __future__ import annotations

import collections
import glob
import json
import os
import re
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import dataset_split  # noqa: E402
from synthetic_v15 import exam_page_ids  # noqa: E402


def _kui_num(text: str) -> int | None:
    m = re.search(r"k(\d+)", text or "")
    return int(m.group(1)) if m else None


def main() -> None:
    base_dir = os.path.join(HERE, "build_pack_v18")
    base_zip = os.path.join(HERE, "dombra_train_pack_v18.zip")
    r5_dir = os.path.join(HERE, "noisy_student_real_r5")
    out_zip = os.path.join(HERE, "dombra_train_pack_v010.zip")

    if not os.path.isfile(base_zip):
        raise SystemExit(f"Missing base pack zip: {base_zip}")
    if not os.path.isfile(os.path.join(r5_dir, "manifest.jsonl")):
        raise SystemExit(f"Missing r5 manifest: {r5_dir}/manifest.jsonl")

    # Build strict LeakDetector + excluded exam kui IDs
    exam_xmls = [
        os.path.join(REPO, "benchmarks", "synthetic_kuis", "pred", "real_v13_heal", f"real_{p}.musicxml")
        for p in exam_page_ids()
    ]
    with open(os.path.join(REPO, "dombra_dataset", "manifest.jsonl"), encoding="utf-8") as f:
        locked_xmls = [
            os.path.join(REPO, "dombra_dataset", json.loads(l)["musicxmlRelPath"])
            for l in f
            if l.strip()
        ]
    synth_test_gold = sorted(glob.glob(os.path.join(REPO, "benchmarks", "synthetic_kuis", "gold", "*.musicxml")))
    guard = dataset_split.LeakDetector([p for p in (locked_xmls + exam_xmls + synth_test_gold) if os.path.isfile(p)])

    excluded_kui_ids: set[int] = set()
    for pid in exam_page_ids():
        kn = _kui_num(str(pid))
        if kn is not None:
            excluded_kui_ids.add(kn)
    q18 = os.path.join(REPO, "omr_review_app", "check_v18", "queue.json")
    if os.path.isfile(q18):
        with open(q18, encoding="utf-8") as f:
            for it in json.load(f):
                if it.get("role") == "exam":
                    kn = _kui_num(it.get("id", ""))
                    if kn is not None:
                        excluded_kui_ids.add(kn)

    with zipfile.ZipFile(base_zip, "r") as zin:
        manifest = json.loads(zin.read("pack_manifest.json").decode("utf-8"))

    # Collect existing sample stems so we never duplicate an r4 staff already in v18
    existing_ids: set[str] = set()
    existing_stems: set[str] = set()
    for s in manifest["samples"]:
        sid = s["sampleId"]
        existing_ids.add(sid)
        existing_stems.add(sid)
        if sid.endswith("_r0"):
            existing_stems.add(sid[:-3])
        xml_stem = os.path.splitext(os.path.basename(s["musicxml"]))[0]
        existing_stems.add(xml_stem)

    new_entries: list[tuple[dict, str, str]] = []
    skipped_dup = skipped_exam = skipped_leak = 0

    with open(os.path.join(r5_dir, "manifest.jsonl"), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = rec["sampleId"]
            if sid in existing_ids or sid in existing_stems:
                skipped_dup += 1
                continue
            kn = _kui_num(sid) or _kui_num(rec.get("page", ""))
            if kn is not None and kn in excluded_kui_ids:
                skipped_exam += 1
                continue
            img_p = os.path.join(r5_dir, rec["imageRelPath"])
            xml_p = os.path.join(r5_dir, rec["musicxmlRelPath"])
            if not (os.path.isfile(img_p) and os.path.isfile(xml_p)):
                continue
            if guard.check(xml_p) is not None:
                skipped_leak += 1
                continue
            sample = {
                "sampleId": f"{sid}_r5",
                "pieceId": f"ns_r5_k{kn:04d}" if kn is not None else f"ns_r5_{sid}",
                "source": "noisy_student_real",
                "image": f"r5/images/{sid}.png",
                "musicxml": f"r5/musicxml/{sid}.musicxml",
            }
            new_entries.append((sample, img_p, xml_p))

    for sample, _, _ in new_entries:
        manifest["samples"].append(sample)
    manifest["total"] = len(manifest["samples"])
    manifest["sources"] = dict(collections.Counter(s["source"] for s in manifest["samples"]))
    manifest["version"] = "v0.1.0"
    manifest["r5NewRealAdded"] = len(new_entries)

    for s in manifest["samples"]:
        assert "sampleId" in s and "image" in s and "musicxml" in s and "source" in s, f"Bad entry: {s}"

    tmp_zip = out_zip + ".tmp"
    with zipfile.ZipFile(base_zip, "r") as zin, zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename == "pack_manifest.json":
                continue
            zout.writestr(item, zin.read(item.filename))
        for sample, img_p, xml_p in new_entries:
            zout.write(img_p, sample["image"])
            zout.write(xml_p, sample["musicxml"])
        zout.writestr("pack_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    os.replace(tmp_zip, out_zip)

    mb = os.path.getsize(out_zip) / (1024 * 1024)
    print(
        f"[v0.1.0] Built {out_zip} ({mb:.1f} MB) | +{len(new_entries)} new r5 real staves "
        f"(skipped dup={skipped_dup}, exam={skipped_exam}, leak={skipped_leak}) | "
        f"total={manifest['total']} | sources={manifest['sources']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
