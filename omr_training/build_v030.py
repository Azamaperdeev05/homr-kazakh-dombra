#!/usr/bin/env python3
"""
Build the `mula v0.3.0` training pack (`omr_training/dombra_train_pack_v030.zip`) and
the leak-free hard real Kazakh PDF bundle for GRPO RL (`omr_training/grpo_hard_pdfs_v030.zip`):

  1. Keeps 100% of `dombra_train_pack_v010.zip` (6,601 leak-checked staves across 75+ real books + Atlas v2).
  2. Adds +1,200 targeted Note Atlas v3 exact-label staves attacking v0.1.0's measured weaknesses:
       - 500 `rare_rhythm_atlas`: double dots (4.., 8.., 2..), 32nd/64th notes & rests,
         5:4 / 6:4 / 7:4 tuplets, quarter-triplets, 5/16 & 7/16 meters, sfz/fp, trills/mordents/turns
       - 450 `soviet_dense_kui`: dense Kazakh dombra 16th double-beams, 8th vs 16th triplets,
         gallop rhythms, grace chains, two-voice 6/8 shertpe
       - 250 `clefs_atlas`: F4, C3, C4, G2_8vb, G2_8va clefs
  3. Embeds data-driven `styleWeights` in `pack_manifest.json` boosting heavy Soviet scan
     styles (17.04% error in v0.1.0) and mobile phone photo styles (11.09% error in v0.1.0).
  4. Extracts top leak-free hard real Kazakh PDFs from `consensus_pdfs_95books.zip` ranked by
     `noisy_student_real_r5/active_learning_queue.json` (broken-meter real pages!) into
     `grpo_hard_pdfs_v030.zip` for Stage-2 GRPO musical-reward RL on Colab T4.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (HERE, os.path.join(HERE, "_homr_src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import atlas_v2 as a2  # noqa: E402
import book_styles as bs  # noqa: E402
import dataset_split  # noqa: E402
from synthetic_v15 import exam_page_ids  # noqa: E402

# Calibrated from `unseen_24styles_v010.json`: boosts heavy Soviet scan & phone photo styles
# where v0.1.0 had 17.04% and 11.09% error while keeping all 24 styles active (sums to 1.00).
V030_STYLE_WEIGHTS: dict[str, float] = {
    "soviet_1bit_bold": 0.095,
    "soviet_zincography_cracks": 0.085,
    "soviet_thin_delicate": 0.040,
    "dense_filled_ink": 0.105,
    "faded_broken_lines": 0.085,
    "broken_then_healed": 0.045,
    "aged_yellow_paper": 0.035,
    "aged_bleedthrough_ghost": 0.035,
    "aged_stains_foxing": 0.035,
    "book_gutter_bend": 0.035,
    "xerox_gen2": 0.040,
    "xerox_gen3_streaks": 0.055,
    "low_dpi_fax": 0.050,
    "soft_gray_flatbed": 0.020,
    "overexposed_washed": 0.020,
    "underexposed_dark_paper": 0.020,
    "pencil_annotated_book": 0.015,
    "clean_modern_engraved": 0.015,
    "handwritten_ballpoint_notebook": 0.030,
    "handwritten_pencil_sketch": 0.025,
    "handwritten_fountain_ink": 0.020,
    "phone_photo_angled": 0.035,
    "phone_photo_shadow_lamp": 0.035,
    "phone_camscanner_filter": 0.025,
}


def _kui_num(text: str) -> int | None:
    m = re.search(r"k?(\d{4})", text or "")
    return int(m.group(1)) if m else None


class AtlasV3(a2.AtlasV2):
    """Targeted Note Atlas v3 extending AtlasV2 with `rare_rhythm_atlas` & `soviet_dense_kui`."""

    def __init__(self, rng: random.Random):
        super().__init__(rng)
        self.rare_values = a2._Even(
            [
                (F(2), 2), (F(1), 2), (F(1), 2), (F(1, 2), 2), (F(1, 2), 2),
                (F(1, 4), 1), (F(1, 8), 0), (F(1, 8), 1), (F(1, 16), 0),
                (F(1), 1), (F(1, 2), 1), (F(1, 4), 0),
            ],
            rng,
        )
        self.rare_tuplets = a2._Even(
            [
                (F(1), 3, 2),      # quarter triplet (note_6)
                (F(1, 2), 3, 2),   # eighth triplet (note_12)
                (F(1, 4), 3, 2),   # 16th triplet (note_24)
                (F(1, 4), 6, 4),   # 16th sextuplet (note_24)
                (F(1, 4), 5, 4),   # 16th quintuplet (note_20)
                (F(1, 4), 7, 4),   # 16th septuplet (note_28)
                (F(1, 2), 5, 4),   # eighth quintuplet (note_10)
                (F(1, 8), 3, 2),   # 32nd triplet (note_48)
                (F(1, 8), 5, 4),   # 32nd quintuplet (note_40)
                (F(1, 8), 7, 4),   # 32nd septuplet (note_56)
            ],
            rng,
        )
        self.rare_meters = a2._Even(
            [(2, 4), (3, 4), (4, 4), (5, 8), (6, 8), (7, 8), (5, 16), (7, 16), (3, 8), (2, 2)],
            rng,
        )

    def _fill_rare_rhythm_measure(
        self,
        total: F,
        fifths: int,
        clef_spec: tuple[str, int, int, int, int, int],
        used: dict[int, int],
    ) -> list[ET.Element]:
        """Fill a bar with exact-meter rare durations: double-dots, 32nds/64ths, 5:4/7:4/3:2 tuplets."""
        rng = self.rng
        out: list[ET.Element] = []
        left = total
        guard = 0
        while left > 0:
            guard += 1
            # 1) Explicit double-dotted rhythm pairs that fill exact beats cleanly:
            #    - quarter.. (7/4) + 16th (1/4) = 2 quarters
            #    - eighth.. (7/8) + 32nd (1/8) = 1 quarter
            #    - half.. (7/2) + eighth (1/2) = 4 quarters
            if rng.random() < 0.36:
                pair_choices = []
                if left >= F(1):
                    pair_choices.append(((F(1, 2), 2), (F(1, 8), 0), F(1)))
                if left >= F(2):
                    pair_choices.append(((F(1), 2), (F(1, 4), 0), F(2)))
                if left >= F(4):
                    pair_choices.append(((F(2), 2), (F(1, 2), 0), F(4)))
                if pair_choices:
                    (b1, d1), (b2, d2), span = rng.choice(pair_choices)
                    out.extend(self._event(b1, d1, 1, "up", fifths, clef_spec, used, "symbol_atlas", rest_prob=0.22))
                    out.extend(self._event(b2, d2, 1, "up", fifths, clef_spec, used, "symbol_atlas", rest_prob=0.14))
                    left -= span
                    continue

            # 2) Rare tuplets (3:2, 5:4, 6:4, 7:4 across quarter/8th/16th/32nd)
            if rng.random() < 0.42:
                base, actual, normal = self.rare_tuplets.draw()
                group_len = base * normal
                if group_len <= left and (base * F(normal, actual) * a2.DIV).denominator == 1:
                    for i in range(actual):
                        ev = self._event(
                            base, 0, 1, "up", fifths, clef_spec, used, "symbol_atlas",
                            tuplet=(actual, normal), rest_prob=0.06, allow_chord=rng.random() < 0.35,
                            allow_art=True, allow_double_acc=True,
                        )
                        if i == 0 or i == actual - 1:
                            nt = a2._ensure_notations(ev[0])
                            ET.SubElement(nt, "tuplet", {"type": "start" if i == 0 else "stop"})
                        out.extend(ev)
                    left -= group_len
                    continue

            # 3) Clean 64th quads (4 x 1/16 = 1/4) or 32nd pairs/quads (4 x 1/8 = 1/2)
            if rng.random() < 0.35 and left >= F(1, 4):
                if rng.random() < 0.50:
                    for _ in range(4):
                        out.extend(self._event(
                            F(1, 16), 0, 1, "up", fifths, clef_spec, used, "symbol_atlas",
                            rest_prob=0.08, allow_chord=False, allow_art=False, allow_double_acc=False,
                        ))
                    left -= F(1, 4)
                    continue
                elif left >= F(1, 2):
                    for _ in range(4):
                        out.extend(self._event(
                            F(1, 8), 0, 1, "up", fifths, clef_spec, used, "symbol_atlas",
                            rest_prob=0.10, allow_chord=False, allow_art=False, allow_double_acc=False,
                        ))
                    left -= F(1, 2)
                    continue

            # 4) Dotted 32nd + 64th pair (3/16 + 1/16 = 1/4)
            if rng.random() < 0.28 and left >= F(1, 4):
                out.extend(self._event(F(1, 8), 1, 1, "up", fifths, clef_spec, used, "symbol_atlas", rest_prob=0.20, allow_chord=False))
                out.extend(self._event(F(1, 16), 0, 1, "up", fifths, clef_spec, used, "symbol_atlas", rest_prob=0.05, allow_chord=False))
                left -= F(1, 4)
                continue

            base, dots = self.rare_values.draw()
            length = base * (2 - F(1, 2 ** dots))
            if length > left or (length * a2.DIV).denominator != 1:
                if guard < 50:
                    continue
                base = max(b for b in a2.TYPES if b <= left)
                dots, length = 0, base
            out.extend(self._event(base, dots, 1, "up", fifths, clef_spec, used, "symbol_atlas", rest_prob=0.16))
            left -= length

        return out

    def system_v3(self, target_mode: str) -> tuple[ET.Element, str]:
        if target_mode == "clefs_atlas":
            return self.system(forced_mode="clefs_atlas")

        if target_mode == "soviet_dense_kui":
            # Mix dense kui_idioms (70%) and dense_complex (30%) targeting heavy ink / double-beam triplets
            sub = "kui_idioms" if self.rng.random() < 0.72 else "dense_complex"
            root, _ = self.system(forced_mode=sub)
            return root, "soviet_dense_kui"

        # target_mode == "rare_rhythm_atlas"
        rng = self.rng
        root = ET.Element("score-partwise", {"version": "4.0"})
        part_list = ET.SubElement(root, "part-list")
        sp = ET.SubElement(part_list, "score-part", {"id": "P1"})
        ET.SubElement(sp, "part-name").text = ""
        part = ET.SubElement(root, "part", {"id": "P1"})

        clef_key = rng.choice(["G2", "G2", "G2", "F4", "C3"])
        clef_spec = a2.CLEF_SPECS[clef_key]
        clef_sign, clef_line, clef_oct, _, _, _ = clef_spec
        fifths = rng.choice([-3, -2, -1, 0, 0, 1, 2, 3])
        n_bars = rng.choice([3, 3, 4])
        meter: tuple[int, int] | None = None
        notes_total = 0

        for i in range(1, n_bars + 1):
            m = ET.Element("measure", {"number": str(i)})
            new_meter = meter
            if meter is None or rng.random() < 0.35:
                cand = self.rare_meters.draw()
                if cand != meter:
                    new_meter = cand
            if i == 1 or new_meter != meter:
                a = ET.SubElement(m, "attributes")
                if i == 1:
                    ET.SubElement(a, "divisions").text = str(a2.DIV)
                    ET.SubElement(ET.SubElement(a, "key"), "fifths").text = str(fifths)
                if new_meter != meter and new_meter is not None:
                    t = ET.SubElement(a, "time")
                    ET.SubElement(t, "beats").text = str(new_meter[0])
                    ET.SubElement(t, "beat-type").text = str(new_meter[1])
                    meter = new_meter
                if i == 1:
                    c = ET.SubElement(a, "clef")
                    ET.SubElement(c, "sign").text = clef_sign
                    ET.SubElement(c, "line").text = str(clef_line)
                    if clef_oct != 0:
                        ET.SubElement(c, "clef-octave-change").text = str(clef_oct)
            if i == 1 or rng.random() < 0.35:
                m.append(a2._make_dynamics_el(self.dynamics.draw()))
            assert meter is not None
            total = F(4 * meter[0], meter[1])
            used: dict[int, int] = {}
            v1 = self._fill_rare_rhythm_measure(total, fifths, clef_spec, used)
            a2._apply_beams(v1, rng, prob=0.88)
            self._add_slurs_and_ties(v1, "symbol_atlas")
            m.extend(v1)
            if i == n_bars and rng.random() < 0.40:
                m.append(a2._make_barline("right", style=rng.choice(["light-heavy", "light-light"])))
            part.append(m)
            notes_total += len(v1)
            if notes_total >= 42:
                break

        return root, "rare_rhythm_atlas"


def _verify_homr_valid(xml_path: str) -> bool:
    """Confirm `xml_path` parses cleanly into valid in-vocab `homr` 6-branch tokens under max_seq_len."""
    from homr.circle_of_fifths import strip_naturals
    from homr.transformer.configs import default_config
    from training.omr_datasets.music_xml_parser import (
        music_xml_file_to_tokens,
        normalize_barlines_and_repeats,
    )
    from training.transformer.data_loader import MAX_ALLOWED_LEDGER_LINES
    from training.transformer.training_vocabulary import (
        max_ledger_lines,
        read_token_lines,
        to_decoder_branches,
        token_lines_to_str,
    )

    try:
        parts = music_xml_file_to_tokens(xml_path)
        if not parts or not parts[0]:
            return False
        syms = strip_naturals(normalize_barlines_and_repeats(parts[0]))
        if not syms:
            return False
        parsed = read_token_lines(token_lines_to_str(syms).splitlines())
        if len(parsed) > default_config.max_seq_len - 4:
            return False
        if max_ledger_lines(parsed) > MAX_ALLOWED_LEDGER_LINES:
            return False
        to_decoder_branches(parsed)
        return True
    except Exception:
        return False


def _collect_excluded_kui_ids() -> set[int]:
    excluded: set[int] = set()
    for pid in exam_page_ids():
        kn = _kui_num(str(pid))
        if kn is not None:
            excluded.add(kn)
    q18 = os.path.join(REPO, "omr_review_app", "check_v18", "queue.json")
    if os.path.isfile(q18):
        with open(q18, encoding="utf-8") as f:
            for it in json.load(f):
                kn = _kui_num(it.get("id", ""))
                if kn is not None:
                    excluded.add(kn)
    # Also exclude every page in check_v18/pages/ directly
    pages_dir = os.path.join(REPO, "omr_review_app", "check_v18", "pages")
    if os.path.isdir(pages_dir):
        for fn in os.listdir(pages_dir):
            kn = _kui_num(fn)
            if kn is not None:
                excluded.add(kn)
    return excluded


def build_grpo_hard_pdfs_zip(out_zip: str, max_pdfs: int = 60) -> int:
    """Bundle top leak-free hard real Kazakh PDFs (with broken-meter bars) for Stage-2 GRPO RL."""
    src_zip = os.path.join(HERE, "consensus_pdfs_95books.zip")
    al_path = os.path.join(HERE, "noisy_student_real_r5", "active_learning_queue.json")
    if not (os.path.isfile(src_zip) and os.path.isfile(al_path)):
        print("[grpo-pdfs] Skipping: missing consensus_pdfs_95books.zip or active_learning_queue.json", flush=True)
        return 0

    excluded = _collect_excluded_kui_ids()
    with open(al_path, encoding="utf-8") as f:
        al = json.load(f)

    # Rank kui IDs by total mismatchBars across topUncertainSystems
    kui_scores: dict[int, int] = collections.defaultdict(int)
    for item in al.get("topUncertainSystems", []):
        kn = _kui_num(item.get("page", ""))
        if kn is not None and kn not in excluded:
            kui_scores[kn] += int(item.get("mismatchBars", 1))

    ranked_kuis = [k for k, _ in sorted(kui_scores.items(), key=lambda kv: -kv[1])]

    with zipfile.ZipFile(src_zip, "r") as zin:
        pdf_by_id: dict[int, str] = {}
        for name in zin.namelist():
            if not name.endswith(".pdf"):
                continue
            kn = _kui_num(os.path.basename(name))
            if kn is not None and kn not in excluded:
                pdf_by_id[kn] = name

        chosen_names: list[str] = []
        seen: set[int] = set()
        for kn in ranked_kuis:
            if kn in pdf_by_id and kn not in seen:
                chosen_names.append(pdf_by_id[kn])
                seen.add(kn)
            if len(chosen_names) >= max_pdfs:
                break
        # Pad deterministically from remaining leak-free diverse books if fewer than max_pdfs
        rng = random.Random(3030)
        rem = [pdf_by_id[kn] for kn in sorted(pdf_by_id) if kn not in seen]
        rng.shuffle(rem)
        for name in rem:
            if len(chosen_names) >= max_pdfs:
                break
            chosen_names.append(name)

        tmp_zip = out_zip + ".tmp"
        with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zout:
            for name in chosen_names:
                zout.writestr(os.path.basename(name), zin.read(name))
            meta = {
                "version": "v0.3.0",
                "numPdfs": len(chosen_names),
                "excludedKuiIdsCount": len(excluded),
                "pdfs": [os.path.basename(n) for n in chosen_names],
            }
            zout.writestr("grpo_pdfs_meta.json", json.dumps(meta, indent=2))
        os.replace(tmp_zip, out_zip)

    mb = os.path.getsize(out_zip) / (1024 * 1024)
    print(f"[grpo-pdfs] Bundled {len(chosen_names)} leak-free hard real Kazakh PDFs -> {out_zip} ({mb:.1f} MB)", flush=True)
    return len(chosen_names)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build mula v0.3.0 Note Atlas v3 pack + GRPO hard real PDFs")
    parser.add_argument("--n-rare", type=int, default=500)
    parser.add_argument("--n-dense", type=int, default=450)
    parser.add_argument("--n-clefs", type=int, default=250)
    parser.add_argument("--grpo-pdfs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=3030)
    parser.add_argument("--out-dir", default=os.path.join(HERE, "build_pack_v030_extra"))
    parser.add_argument("--out-zip", default=os.path.join(HERE, "dombra_train_pack_v030.zip"))
    parser.add_argument("--grpo-zip", default=os.path.join(HERE, "grpo_hard_pdfs_v030.zip"))
    args = parser.parse_args()

    base_zip = os.path.join(HERE, "dombra_train_pack_v010.zip")
    if not os.path.isfile(base_zip):
        raise SystemExit(f"Missing base pack zip: {base_zip}")

    xml_dir = os.path.join(args.out_dir, "musicxml")
    png_dir = os.path.join(args.out_dir, "images")
    os.makedirs(xml_dir, exist_ok=True)
    os.makedirs(png_dir, exist_ok=True)

    # 1. Generate verified Note Atlas v3 MusicXML staves
    rng = random.Random(args.seed)
    atlas = AtlasV3(rng)
    plan = (
        [("rare_rhythm_atlas", args.n_rare)]
        + [("soviet_dense_kui", args.n_dense)]
        + [("clefs_atlas", args.n_clefs)]
    )

    xml_records: list[tuple[str, str, str]] = []  # (sample_id, mode, xml_path)
    idx = 0
    for mode_name, target_n in plan:
        made = 0
        attempts = 0
        while made < target_n and attempts < target_n * 4:
            attempts += 1
            root, out_mode = atlas.system_v3(mode_name)
            sid = f"atlas3_{idx:05d}"
            xml_p = os.path.join(xml_dir, f"{sid}.musicxml")
            ET.ElementTree(root).write(xml_p, encoding="utf-8", xml_declaration=True)
            if _verify_homr_valid(xml_p):
                xml_records.append((sid, out_mode, xml_p))
                idx += 1
                made += 1
            else:
                os.remove(xml_p)
        print(f"[atlas3] Generated {made}/{target_n} verified '{mode_name}' MusicXMLs ({attempts} attempts)", flush=True)

    # 2. Render all Note Atlas v3 staves via MuseScore + Verovio in real-book proportions
    xml_paths = [r[2] for r in xml_records]
    rendered = a2.render_atlas_v2(xml_paths, png_dir, seed=args.seed, mscore_share=0.60, style_count=24)
    print(f"[atlas3] Rendered {len(rendered)}/{len(xml_paths)} PNGs cleanly", flush=True)

    # 3. Merge into dombra_train_pack_v030.zip on top of dombra_train_pack_v010.zip
    with zipfile.ZipFile(base_zip, "r") as zin:
        manifest = json.loads(zin.read("pack_manifest.json").decode("utf-8"))

    # Normalize V030_STYLE_WEIGHTS strictly to sum 1.0
    sw_total = sum(V030_STYLE_WEIGHTS.values())
    norm_sw = {k: round(v / sw_total, 5) for k, v in V030_STYLE_WEIGHTS.items()}
    assert set(norm_sw.keys()) == set(bs.BOOK_STYLES), "V030_STYLE_WEIGHTS must match BOOK_STYLES"

    added = 0
    new_files: list[tuple[str, str]] = []
    for sid, mode_name, xml_p in xml_records:
        png_p = os.path.join(png_dir, f"{sid}.png")
        if not os.path.isfile(png_p):
            continue
        rel_img = f"synthetic/images/{sid}.png"
        rel_xml = f"synthetic/musicxml/{sid}.musicxml"
        manifest["samples"].append({
            "sampleId": sid,
            "pieceId": f"atlas3_{mode_name}",
            "source": "synthetic",
            "mode": mode_name,
            "image": rel_img,
            "musicxml": rel_xml,
        })
        new_files.append((png_p, rel_img))
        new_files.append((xml_p, rel_xml))
        added += 1

    manifest["total"] = len(manifest["samples"])
    manifest["sources"] = dict(collections.Counter(s["source"] for s in manifest["samples"]))
    manifest["version"] = "v0.3.0"
    manifest["atlasV3Added"] = added
    manifest["styleWeights"] = norm_sw

    tmp_zip = args.out_zip + ".tmp"
    with zipfile.ZipFile(base_zip, "r") as zin, zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename == "pack_manifest.json":
                continue
            zout.writestr(item, zin.read(item.filename))
        for src_p, arc_name in new_files:
            zout.write(src_p, arc_name)
        zout.writestr("pack_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    os.replace(tmp_zip, args.out_zip)

    mb = os.path.getsize(args.out_zip) / (1024 * 1024)
    print(
        f"[v0.3.0] Built {args.out_zip} ({mb:.1f} MB) | +{added} Note Atlas v3 staves | "
        f"total={manifest['total']} | sources={manifest['sources']}",
        flush=True,
    )

    # 4. Bundle leak-free hard real Kazakh PDFs for Stage-2 GRPO
    build_grpo_hard_pdfs_zip(args.grpo_zip, max_pdfs=args.grpo_pdfs)


if __name__ == "__main__":
    main()
