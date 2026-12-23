#!/usr/bin/env python3
"""
Build the `v17` training pack for `mula` on Colab T4:
  - Note Atlas v2 (complete homr symbol encyclopedia + melodic Kazakh dombra + multi-clef + dense lines)
    with authentic Kazakh book overlays (beat-aligned bold П/V, Cyrillic tempo/performer text,
    italic bar numbers, fingerings, clipped neighbor slivers) baked before dynamic 18-style rendering.
  - By default (hybrid mode), combines the real Kazakh book staves, real grace-note grafts, and
    spliced real bars from `build_pack_v16` with the new Note Atlas v2 synthetic staves (`bookStyles=True`).
  - Pass `--atlas-only` to build a 100%-exact-label pure-synthetic pack for controlled ablation.

Usage:
  uvx --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless \
      python omr_training/build_v17.py --atlas 2400 --out-dir omr_training/build_pack_v17 \
      --zip omr_training/dombra_train_pack_v17.zip
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import atlas_v2
import book_styles as bs
import dataset_split
from synthetic_v15 import exam_page_ids


def build_v17(
    out_dir: str,
    zip_path: str,
    num_atlas: int = 2400,
    seed: int = 1717,
    atlas_only: bool = False,
    base_pack: str = os.path.join(HERE, "build_pack_v16"),
    curriculum: bool = False,
    mscore_share: float = 0.60,
) -> dict:
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    synth_xml_dir = os.path.join(out_dir, "synthetic", "musicxml")
    synth_png_dir = os.path.join(out_dir, "synthetic", "images")
    for d in (synth_xml_dir, synth_png_dir):
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    # Leak guard against locked test staves, hard exam pages, and synthetic test kuis
    exam = [
        os.path.join(REPO, "benchmarks", "synthetic_kuis", "pred", "real_v13_heal", f"real_{p}.musicxml")
        for p in exam_page_ids()
    ]
    with open(os.path.join(REPO, "dombra_dataset", "manifest.jsonl"), encoding="utf-8") as f:
        locked = [
            os.path.join(REPO, "dombra_dataset", json.loads(line)["musicxmlRelPath"])
            for line in f
            if line.strip()
        ]
    synth_test_gold = sorted(glob.glob(os.path.join(REPO, "benchmarks", "synthetic_kuis", "gold", "*.musicxml")))
    guard = dataset_split.LeakDetector(locked + exam + synth_test_gold)

    keep_samples: list[dict] = []
    file_map: dict[str, str] = {}
    meta: dict = {}

    if not atlas_only and os.path.isfile(os.path.join(base_pack, "pack_manifest.json")):
        with open(os.path.join(base_pack, "pack_manifest.json"), encoding="utf-8") as f:
            old_meta = json.load(f)
        meta = dict(old_meta)
        for s in old_meta["samples"]:
            # Replace old v15/v16 synthetic staves with brand-new Note Atlas v2 staves
            if s["source"] == "synthetic":
                continue
            img_src = os.path.join(base_pack, s["image"])
            xml_src = os.path.join(base_pack, s["musicxml"])
            if os.path.isfile(img_src) and os.path.isfile(xml_src):
                keep_samples.append(s)
                file_map[s["image"]] = img_src
                file_map[s["musicxml"]] = xml_src
    else:
        split_cfg = dataset_split.load_split_config()
        meta = {
            "seed": seed,
            "evalSplit": {
                "config": "benchmarks/eval_split.json",
                "lockedTestPieces": sorted(dataset_split.locked_test_piece_ids(split_cfg)),
                "leaksFound": 0,
            },
        }

    # Bundle authentic Kazakh book paper textures
    tex_src_dir = os.path.join(HERE, "real_book_textures")
    tex_dst_dir = os.path.join(out_dir, "textures")
    os.makedirs(tex_dst_dir, exist_ok=True)
    tex_rels: list[str] = []
    if os.path.isdir(tex_src_dir):
        for tp in sorted(glob.glob(os.path.join(tex_src_dir, "*.png"))):
            rel = f"textures/{os.path.basename(tp)}"
            dst = os.path.join(out_dir, rel)
            shutil.copy2(tp, dst)
            tex_rels.append(rel)
            file_map[rel] = dst

    # Generate Note Atlas v2 MusicXML systems
    atlas = atlas_v2.AtlasV2(random.Random(seed + 1))
    xml_paths: list[str] = []
    mode_by_stem: dict[str, str] = {}
    mode_counts: collections.Counter[str] = collections.Counter()
    leaks_avoided = 0

    for i in range(1, num_atlas + 1):
        root, mode = None, ""
        for _ in range(30):
            cand, m = atlas.system()
            if guard.check_root(cand) is None:
                root, mode = cand, m
                break
            leaks_avoided += 1
        if root is None:
            continue
        stem = f"atlas2_{i:05d}"
        xp = os.path.join(synth_xml_dir, f"{stem}.musicxml")
        ET.ElementTree(root).write(xp, encoding="utf-8", xml_declaration=True)
        xml_paths.append(xp)
        mode_by_stem[stem] = mode
        mode_counts[mode] += 1

    print(f"[build_v17] Generated {len(xml_paths)} AtlasV2 XMLs {dict(mode_counts)} (leaks avoided: {leaks_avoided})", flush=True)
    engraved = atlas_v2.render_atlas_v2(
        xml_paths,
        synth_png_dir,
        seed=seed,
        mscore_share=mscore_share,
        style_count=max(12, len(xml_paths) // 50),
    )

    # Apply authentic Kazakh book overlays onto each rendered clean PNG before packing
    synth_added = 0
    for xp in xml_paths:
        stem = os.path.basename(xp)[:-9]
        png_p = os.path.join(synth_png_dir, f"{stem}.png")
        if not os.path.isfile(png_p):
            continue
        gray = cv2.imread(png_p, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        ov_rng = random.Random(seed + synth_added * 31)
        marked = bs.apply_kazakh_book_overlays(gray, ov_rng, mode=mode_by_stem[stem], force_pencil=False)
        cv2.imwrite(png_p, marked)
        rec = {
            "sampleId": stem,
            "source": "synthetic",
            "mode": mode_by_stem[stem],
            "image": f"synthetic/images/{stem}.png",
            "musicxml": f"synthetic/musicxml/{stem}.musicxml",
        }
        if curriculum:
            rec["difficulty"] = rng.choice([1, 2, 2, 3])
        keep_samples.append(rec)
        file_map[rec["image"]] = png_p
        file_map[rec["musicxml"]] = xp
        synth_added += 1

    # Final leak check across the entire manifest
    final_samples = []
    dropped_leaks = 0
    for s in keep_samples:
        xml_abs = file_map[s["musicxml"]]
        if guard.check(xml_abs):
            dropped_leaks += 1
            continue
        final_samples.append(s)

    meta.update(
        samples=final_samples,
        textures=tex_rels,
        generatorVersion="v17",
        dynamicDegrade=True,
        bookStyles=True,
        bookStyleCount=len(bs.BOOK_STYLES),
        hardMix=True,
        bends=True,
        atlasOnly=atlas_only,
        syntheticCount=synth_added,
        atlasModes=dict(mode_counts),
        engravedBy=dict(collections.Counter(v.split()[0] for v in engraved.values())),
        droppedLeaks=dropped_leaks,
    )

    manifest_path = os.path.join(out_dir, "pack_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    # Link/copy external base_pack files into out_dir so check_labels.py works directly on out_dir
    for rel, src in file_map.items():
        dst = os.path.join(out_dir, rel)
        if os.path.abspath(dst) != os.path.abspath(src) and not os.path.lexists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)

    if zip_path:
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for rel, src in sorted(file_map.items()):
                if os.path.isfile(src):
                    zf.write(src, rel)
            zf.write(manifest_path, "pack_manifest.json")
        print(
            f"[build_v17] Pack ready: {zip_path} ({os.path.getsize(zip_path)//(1024*1024)} MB) | "
            f"sources={dict(collections.Counter(s['source'] for s in final_samples))} | dropped_leaks={dropped_leaks}",
            flush=True,
        )
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--atlas", type=int, default=2400, help="Number of Note Atlas v2 synthetic staves")
    p.add_argument("--seed", type=int, default=1717)
    p.add_argument("--atlas-only", action="store_true", help="Build pure-synthetic Atlas v2 pack without real staves")
    p.add_argument("--base-pack", default=os.path.join(HERE, "build_pack_v16"))
    p.add_argument("--curriculum", action="store_true")
    p.add_argument("--mscore-share", type=float, default=0.60)
    p.add_argument("--out-dir", default=os.path.join(HERE, "build_pack_v17"))
    p.add_argument("--zip", default=os.path.join(HERE, "dombra_train_pack_v17.zip"))
    a = p.parse_args()
    build_v17(
        out_dir=a.out_dir,
        zip_path=a.zip,
        num_atlas=a.atlas,
        seed=a.seed,
        atlas_only=a.atlas_only,
        base_pack=a.base_pack,
        curriculum=a.curriculum,
        mscore_share=a.mscore_share,
    )
