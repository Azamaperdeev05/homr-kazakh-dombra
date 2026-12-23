#!/usr/bin/env python3
"""
Training pack v16: v15's real staves, fewer synthetic ones, and new staves joined from bars of real scans (real_bars.py).

  uvx --offline --python 3.12 --with numpy --with opencv-python-headless python omr_training/build_v16.py --bars omr_training/real_symbols/bars_v16.pkl --val omr_training/real_symbols/val_v16.json
The bars come from real_bars.cut_staff and were saved with real_bars.save_bars; only bars with a trusted label. Needs the folder build_pack_v15.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import xml.etree.ElementTree as ET
import zipfile

import cv2

import dataset_split
import real_bars as rb
from synthetic_v15 import exam_page_ids

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OLD = os.path.join(HERE, "build_pack_v15")


def held_back(samples: list[dict], seed: int) -> list[str]:
    """The kuis that the v15 training held back for validation, so that v16 may go on from v15."""
    ns = [s for s in samples if s["source"] == "noisy_student_real"]
    ids, groups = [s["sampleId"] for s in ns], [s.get("pieceId", s["sampleId"]) for s in ns]
    _, val, _ = dataset_split.group_split(ids, groups, val_ratio=min(0.10, 120 / max(1, len(ids))), seed=seed + 1)
    return sorted({g for i, g in zip(ids, groups) if i in set(val)})


def kui(source: str) -> str:
    """ns_k1215-2_s04 or k2235-2_l3 -> 1215 / 2235"""
    return source[source.index("k") + 1:][:4]


def draw_staff(group: list[dict], used: collections.Counter, rng: random.Random, limit: int) -> list[dict] | None:
    """Bars for one staff: a real beginning, then mostly bars with a triplet or a rest, seldom used ones first."""
    first = [b for b in group if b["first"] and used[id(b)] < limit]
    inner = [b for b in group if not b["first"] and not b["last"]]
    if not first or len(inner) < 3:
        return None
    row = [rng.choice(first)]
    goal, width, notes = rng.uniform(80, 112) * 16, row[0]["picture"].shape[1], row[0]["onsets"]
    while width < goal and len(row) < 10 and notes < 60:
        # a bar without a time signature of its own must be as long as the one before it
        left = [b for b in inner if used[id(b)] < limit and b is not row[-1] and (b["meter"] or b["length"] == row[-1]["length"])]
        if not left:
            break
        weight = [(4.0 if b["triplet"] or b["rest"] or b.get("hand") else 1.0) / (1 + used[id(b)]) for b in left]
        b = rng.choices(left, weight)[0]
        row.append(b)
        width, notes = width + b["picture"].shape[1], notes + b["onsets"]
    ends = [b for b in group if b["last"] and not b["first"] and used[id(b)] < limit and (b["meter"] or b["length"] == row[-1]["length"])]
    if ends and rng.random() < 0.15:
        row.append(rng.choice(ends))
    if len(row) < 2:
        return None
    for b in row:
        used[id(b)] += 1
    return row


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--bars", required=True)
    a.add_argument("--val", required=True, help='{"val": [kui, ...], "released": [kui, ...]} of the v15 validation staves')
    a.add_argument("--staves", type=int, default=1100)
    a.add_argument("--synthetic", type=int, default=1600)
    a.add_argument("--limit", type=int, default=14, help="how often one bar may be used")
    a.add_argument("--train-seed", type=int, default=42, help="seed of the v15 training")
    a.add_argument("--out-dir", default=os.path.join(HERE, "build_pack_v16"))
    a.add_argument("--zip", default=os.path.join(HERE, "dombra_train_pack_v16.zip"))
    o = a.parse_args()
    rng = random.Random(1616)
    with open(os.path.join(OLD, "pack_manifest.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(o.val, encoding="utf-8") as f:
        val = json.load(f)
    held = held_back(meta["samples"], o.train_seed)
    never = {kui(h) for h in held} | set(val["val"]) | {p[1:] for p in exam_page_ids()}
    bars = [b for b in rb.load_bars(o.bars) if kui(b["source"]) not in never]
    folder = os.path.join(o.out_dir, "spliced")
    for d in ("images", "musicxml"):
        os.makedirs(os.path.join(folder, d), exist_ok=True)
        for p in glob.glob(os.path.join(folder, d, "splice_*")):
            os.remove(p)

    keep, synth = [], []
    for s in meta["samples"]:
        if s["source"] == "synthetic":
            synth.append(s)
        elif s["source"] == "real_val_only" and s["sampleId"].split("_")[1][1:5] in val["released"]:
            continue
        else:
            keep.append(s)
    keep += rng.sample(synth, min(o.synthetic, len(synth)))
    files = {s[k]: os.path.join(OLD, s[k]) for s in keep for k in ("image", "musicxml")}
    r4 = os.path.join(HERE, "noisy_student_real_r4")
    for p in sorted(glob.glob(os.path.join(r4, "musicxml", "*.musicxml"))):
        name = os.path.basename(p)[:-9]
        root = ET.parse(p).getroot()
        if kui(name) in val["released"] and (root.find(".//time-modification") is not None or root.find(".//rest") is not None):
            s = {"sampleId": name + "_r0", "pieceId": "ns_k" + kui(name), "source": "real_variant", "image": f"r4/images/{name}.png", "musicxml": f"r4/musicxml/{name}.musicxml"}
            files[s["image"]], files[s["musicxml"]] = os.path.join(r4, "images", name + ".png"), p
            keep.append(s)

    exam = [os.path.join(REPO, "benchmarks", "synthetic_kuis", "pred", "real_v13_heal", f"real_{p}.musicxml") for p in exam_page_ids()]
    with open(os.path.join(REPO, "dombra_dataset", "manifest.jsonl"), encoding="utf-8") as f:
        locked = [os.path.join(REPO, "dombra_dataset", json.loads(line)["musicxmlRelPath"]) for line in f if line.strip()]
    guard = dataset_split.LeakDetector(locked + exam + sorted(glob.glob(os.path.join(REPO, "benchmarks", "synthetic_kuis", "gold", "*.musicxml"))))
    groups = collections.defaultdict(list)
    for b in bars:
        groups[b["book"], b["fifths"]].append(b)
    # a book counts by its triplets, rests and handwriting
    weight = {k: sum(1 + 3 * b["triplet"] + 3 * b["rest"] + 6 * bool(b.get("hand")) for b in v) ** 0.7 for k, v in groups.items()}
    used, made, leaks, content = collections.Counter(), 0, 0, collections.Counter()
    keys = sorted(groups)
    for _ in range(o.staves * 6):
        if made == o.staves:
            break
        k = rng.choices(keys, [weight[q] for q in keys])[0]
        row = draw_staff(groups[k], used, rng, o.limit)
        if row is None:
            weight[k] = 0 if not any(weight[q] for q in keys if q != k) else weight[k] * 0.5
            continue
        picture, root = rb.join(row, rng)
        if guard.check_root(root):
            leaks += 1
            continue
        made += 1
        name = f"splice_{made:05d}"
        cv2.imwrite(os.path.join(folder, "images", name + ".png"), picture)
        ET.ElementTree(root).write(os.path.join(folder, "musicxml", name + ".musicxml"), encoding="utf-8", xml_declaration=True)
        s = {"sampleId": name, "pieceId": f"splice_{k[0]}", "source": "real_variant", "image": f"spliced/images/{name}.png", "musicxml": f"spliced/musicxml/{name}.musicxml"}
        files[s["image"]], files[s["musicxml"]] = os.path.join(o.out_dir, s["image"]), os.path.join(o.out_dir, s["musicxml"])
        keep.append(s)
        content.update(triplet=any(b["triplet"] for b in row), rest=any(b["rest"] for b in row), hand=any(b.get("hand") for b in row))
    meta.update(samples=keep, heldBackPieces=held, generatorVersion="v16", syntheticCount=min(o.synthetic, len(synth)), splicedCount=made,
                realVariantCount=sum(s["source"] == "real_variant" for s in keep))
    with open(os.path.join(o.out_dir, "pack_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    with zipfile.ZipFile(o.zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel, path in sorted(files.items()):
            zf.write(path, rel)
            target = os.path.join(o.out_dir, rel)
            if os.path.abspath(target) != os.path.abspath(path) and not os.path.lexists(target):
                os.makedirs(os.path.dirname(target), exist_ok=True)
                os.link(path, target)
        for folder_, _, names in os.walk(OLD):
            for n in names:
                rel = os.path.relpath(os.path.join(folder_, n), OLD)
                if not rel.startswith(("synthetic/", "noisy_student/", "real_gold/", "pack_manifest")):
                    zf.write(os.path.join(folder_, n), rel)
        zf.write(os.path.join(o.out_dir, "pack_manifest.json"), "pack_manifest.json")
    print("bars", len(bars), "used", len(used), "| spliced staves", made, dict(content), "| dropped for overlap", leaks, "| held back", len(held), "kuis")
    print(dict(collections.Counter(s["source"] for s in keep)), "| zip", os.path.getsize(o.zip) // 2**20, "MB")


if __name__ == "__main__":
    main()
