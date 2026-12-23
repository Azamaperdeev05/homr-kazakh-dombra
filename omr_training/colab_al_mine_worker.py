#!/usr/bin/env python3
"""
Modal L4 GPU Worker — Phase-2 Active Learning Disagreement Miner.

Runs `homr_dombra_v7` and stock `homr` on diverse real Kazakh kui PDF pages,
finds EVERY staff where the two teachers disagree (including dynamics like `ff/f/p`,
grace notes, tuplets, irregular meters, dense double-stops, and single-teacher collapses),
scores & selects the most informative candidates per shard, renders both `v7` and `stock`
staves to PNG via Verovio + CairoSVG right on Modal (0% local CPU load), and bundles
everything into a compact review shard ZIP.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np


def _ensure_first_bar_time(sys_root: ET.Element, beats: int, beat_type: int) -> None:
    part = sys_root.find("part")
    if part is None:
        return
    m0 = part.find("measure")
    if m0 is None:
        return
    attr = m0.find("attributes")
    if attr is None:
        attr = ET.Element("attributes")
        m0.insert(0, attr)
    if attr.find("time") is None:
        t_el = ET.Element("time")
        ET.SubElement(t_el, "beats").text = str(beats)
        ET.SubElement(t_el, "beat-type").text = str(beat_type)
        # Insert after key (if present) and before clef
        children = list(attr)
        ins_idx = len(children)
        for idx, ch in enumerate(children):
            if ch.tag == "clef":
                ins_idx = idx
                break
        attr.insert(ins_idx, t_el)


def _passes_token_roundtrip(
    xml_path: str,
    tmp_tok_path: str,
    music_xml_file_to_tokens,
    normalize_barlines_and_repeats,
    strip_naturals,
    token_lines_to_str,
    read_tokens,
    max_ledger_lines,
    max_seq_len: int,
    max_allowed_ledger: int = 4,
) -> bool:
    try:
        parts = music_xml_file_to_tokens(xml_path)
        if not parts or not parts[0]:
            return False
        syms = strip_naturals(normalize_barlines_and_repeats(parts[0]))
        with open(tmp_tok_path, "w", encoding="utf-8") as tf:
            tf.write(token_lines_to_str(syms))
        parsed = read_tokens(tmp_tok_path)
        if not parsed or len(parsed) > max_seq_len - 2:
            return False
        if max_ledger_lines(parsed) > max_allowed_ledger:
            return False
        return True
    except Exception:
        return False


def _render_verovio_png(xml_path: str, png_path: str, tk) -> bool:
    import cairosvg

    try:
        tk.loadFile(xml_path)
        svg = tk.renderToSVG(1)
        cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=png_path, background_color="white")
        return os.path.isfile(png_path) and os.path.getsize(png_path) > 100
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Modal L4 Active Learning Disagreement Miner")
    parser.add_argument("--homr-root", default="/opt/homr")
    parser.add_argument("--pages-dir", default="/content/al_pages")
    parser.add_argument("--weights-dir", default="/content/weights_v7")
    parser.add_argument("--second-weights-dir", required=True)
    parser.add_argument("--tools-dir", default="/opt/tools")
    parser.add_argument("--meta-json", default="")
    parser.add_argument("--out-zip", default="/content/al_shard.zip")
    parser.add_argument("--max-candidates", type=int, default=40)
    args = parser.parse_args()

    os.chdir(args.homr_root)
    sys.path.insert(0, args.homr_root)
    sys.path.insert(0, args.tools_dir)

    import verovio
    from active_learning import classify_disagreement, select_diverse_al_batch
    from colab_mine_worker import crop_systems_from_txt, split_musicxml_by_systems
    from dombra_postprocess import postprocess_musicxml
    from homr.circle_of_fifths import strip_naturals
    from homr.transformer.configs import default_config
    from pseudo_label_agreement import disagreement
    from scan_restorer import restore_image_file
    from training.omr_datasets.music_xml_parser import (
        music_xml_file_to_tokens,
        normalize_barlines_and_repeats,
    )
    from training.transformer.training_vocabulary import max_ledger_lines, read_tokens, token_lines_to_str

    meta_by_kui: dict[str, dict] = {}
    if args.meta_json and os.path.isfile(args.meta_json):
        with open(args.meta_json, "r", encoding="utf-8") as mf:
            meta_by_kui = json.load(mf)

    pages = sorted(glob.glob(os.path.join(args.pages_dir, "*.png")))
    print(f"[al-mine] Found {len(pages)} real Kazakh PDF pages", flush=True)

    work_v7 = "/content/al_work_v7"
    work_st = "/content/al_work_stock"
    for d in (work_v7, work_st):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)

    restored_count = 0
    proc_pages: list[tuple[str, str]] = []
    for p in pages:
        dst = os.path.join(work_v7, os.path.basename(p))
        st = restore_image_file(p, dst, force=False)
        if st.triggered:
            restored_count += 1
        shutil.copy2(dst, os.path.join(work_st, os.path.basename(p)))
        proc_pages.append((p, dst))
    print(f"[al-mine] Stage-0 restorer healed {restored_count}/{len(pages)} pages", flush=True)

    run_custom = os.path.join(args.tools_dir, "run_homr_custom.py")
    for label, wdir, target_dir in (
        ("v7", args.weights_dir, work_v7),
        ("stock", args.second_weights_dir, work_st),
    ):
        cmd = [
            sys.executable,
            run_custom,
            "--weights-dir",
            wdir,
            "--constrained-decoding",
            "--dombra-mode",
            "--write-staff-positions",
            "--no-title",
            target_dir,
        ]
        print(f"[al-mine] Running {label} teacher on {len(pages)} pages on L4 CUDA...", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(f"[al-mine] {label} exited rc={proc.returncode}, tail: {proc.stderr[-300:]}", flush=True)

    stage_dir = "/content/al_stage"
    shutil.rmtree(stage_dir, ignore_errors=True)
    os.makedirs(os.path.join(stage_dir, "raw_img"), exist_ok=True)
    os.makedirs(os.path.join(stage_dir, "raw_xml"), exist_ok=True)
    tok_tmp = os.path.join(stage_dir, "_tok.tokens")

    stats = {
        "pagesTotal": len(pages),
        "pagesAligned": 0,
        "systemsExamined": 0,
        "systemsAgreed": 0,
        "systemsDisagreed": 0,
        "candidatesValid": 0,
        "candidatesSelected": 0,
        "renderFailures": 0,
    }
    raw_candidates: list[dict] = []

    for orig_p, work_p in proc_pages:
        base = os.path.splitext(os.path.basename(work_p))[0]
        raw_v7 = os.path.join(work_v7, f"{base}.musicxml")
        txt_v7 = os.path.join(work_v7, f"{base}.txt")
        raw_st = os.path.join(work_st, f"{base}.musicxml")
        if not (os.path.isfile(raw_v7) and os.path.isfile(txt_v7) and os.path.isfile(raw_st)):
            continue

        pp_v7 = os.path.join(work_v7, f"{base}_pp.musicxml")
        pp_st = os.path.join(work_st, f"{base}_pp.musicxml")
        try:
            postprocess_musicxml(raw_v7, pp_v7)
            postprocess_musicxml(raw_st, pp_st)
            crops = crop_systems_from_txt(orig_p, txt_v7)
            sys_v7 = split_musicxml_by_systems(pp_v7)
            sys_st = split_musicxml_by_systems(pp_st)
        except Exception:
            continue

        if not crops or len(crops) != len(sys_v7) or len(sys_v7) != len(sys_st):
            continue
        stats["pagesAligned"] += 1

        kui_match = re.match(r"^(k\d+)", base)
        kui_key = kui_match.group(1) if kui_match else base.split("-")[0]
        kmeta = meta_by_kui.get(kui_key, {})

        for s_idx, (crop_im, (v7_root, sm_v7), (st_root, sm_st)) in enumerate(zip(crops, sys_v7, sys_st), 1):
            stats["systemsExamined"] += 1

            # Visual gutter / aspect hygiene filter
            crop_gray = np.array(crop_im.convert("L"))
            ch_px, cw_px = crop_gray.shape[:2]
            gutter_cols = int(np.sum((crop_gray < 100).mean(axis=0) > 0.65))
            aspect = cw_px / float(max(1, ch_px))
            if gutter_cols >= 12 or aspect < 3.5 or aspect > 16.0:
                continue

            # Require at least one teacher to produce a sane, clean dombra staff
            def _sane(sm: dict) -> bool:
                return (
                    sm["spuriousClefs"] == 0
                    and sm["multiStaves"] == 0
                    and 2 <= sm["totalBars"] <= 7
                    and sm["totalNotes"] >= 12
                )

            if not (_sane(sm_v7) or _sane(sm_st)):
                continue

            try:
                dist = disagreement(v7_root, st_root)
                info = classify_disagreement(v7_root, st_root, dist)
            except Exception as exc:
                print(f"[al-mine] WARN skipping {base} s{s_idx:02d} due to diff error: {exc}", flush=True)
                continue
            if dist <= 0.0 and not info["barDiffs"]:
                stats["systemsAgreed"] += 1
                continue
            stats["systemsDisagreed"] += 1

            sid = f"al_{base}_s{s_idx:02d}"
            v7_xml_p = os.path.join(stage_dir, "raw_xml", f"{sid}_v7.musicxml")
            st_xml_p = os.path.join(stage_dir, "raw_xml", f"{sid}_stock.musicxml")
            ET.ElementTree(v7_root).write(v7_xml_p, encoding="utf-8", xml_declaration=True)
            ET.ElementTree(st_root).write(st_xml_p, encoding="utf-8", xml_declaration=True)

            v7_tok_ok = _passes_token_roundtrip(
                v7_xml_p,
                tok_tmp,
                music_xml_file_to_tokens,
                normalize_barlines_and_repeats,
                strip_naturals,
                token_lines_to_str,
                read_tokens,
                max_ledger_lines,
                default_config.max_seq_len,
            )
            st_tok_ok = _passes_token_roundtrip(
                st_xml_p,
                tok_tmp,
                music_xml_file_to_tokens,
                normalize_barlines_and_repeats,
                strip_naturals,
                token_lines_to_str,
                read_tokens,
                max_ledger_lines,
                default_config.max_seq_len,
            )
            if not (v7_tok_ok or st_tok_ok):
                continue

            scan_p = os.path.join(stage_dir, "raw_img", f"{sid}_scan.png")
            crop_im.save(scan_p, optimize=True)
            stats["candidatesValid"] += 1
            raw_candidates.append({
                "sampleId": sid,
                "page": base,
                "kuiId": kui_key,
                "system": s_idx,
                "title": kmeta.get("title", kui_key),
                "composer": kmeta.get("composer", ""),
                "collection": kmeta.get("collection", ""),
                "v7TokenOk": v7_tok_ok,
                "stockTokenOk": st_tok_ok,
                **info,
                "verdict": "",
                "barChoices": {},
                "comment": "",
            })

    selected = select_diverse_al_batch(raw_candidates, limit=args.max_candidates, max_per_kui=3)
    stats["candidatesSelected"] = len(selected)

    out_dir = "/content/al_out"
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(os.path.join(out_dir, "img"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "xml"), exist_ok=True)

    tk = verovio.toolkit()
    tk.setOptions({
        "pageWidth": 2100,
        "pageHeight": 600,
        "scale": 70,
        "adjustPageHeight": True,
        "breaks": "none",
        "header": "none",
        "footer": "none",
    })

    final_items: list[dict] = []
    for cand in selected:
        sid = cand["sampleId"]
        src_scan = os.path.join(stage_dir, "raw_img", f"{sid}_scan.png")
        src_v7 = os.path.join(stage_dir, "raw_xml", f"{sid}_v7.musicxml")
        src_st = os.path.join(stage_dir, "raw_xml", f"{sid}_stock.musicxml")

        dst_scan = os.path.join(out_dir, "img", f"{sid}_scan.png")
        dst_v7_png = os.path.join(out_dir, "img", f"{sid}_v7.png")
        dst_st_png = os.path.join(out_dir, "img", f"{sid}_stock.png")
        dst_v7_xml = os.path.join(out_dir, "xml", f"{sid}_v7.musicxml")
        dst_st_xml = os.path.join(out_dir, "xml", f"{sid}_stock.musicxml")

        shutil.copy2(src_scan, dst_scan)
        shutil.copy2(src_v7, dst_v7_xml)
        shutil.copy2(src_st, dst_st_xml)

        ok_v7 = _render_verovio_png(dst_v7_xml, dst_v7_png, tk)
        ok_st = _render_verovio_png(dst_st_xml, dst_st_png, tk)
        if not (ok_v7 and ok_st):
            stats["renderFailures"] += 1
            for fp in (dst_scan, dst_v7_png, dst_st_png, dst_v7_xml, dst_st_xml):
                if os.path.exists(fp):
                    os.remove(fp)
            continue

        item = dict(cand)
        item["scanRelPath"] = f"img/{sid}_scan.png"
        item["v7ImgRelPath"] = f"img/{sid}_v7.png"
        item["stockImgRelPath"] = f"img/{sid}_stock.png"
        item["v7XmlRelPath"] = f"xml/{sid}_v7.musicxml"
        item["stockXmlRelPath"] = f"xml/{sid}_stock.musicxml"
        final_items.append(item)

    with open(os.path.join(out_dir, "candidates.json"), "w", encoding="utf-8") as cf:
        json.dump({"stats": stats, "items": final_items}, cf, ensure_ascii=False, indent=2)

    with zipfile.ZipFile(args.out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for root_d, _, files in os.walk(out_dir):
            for fn in sorted(files):
                fp = os.path.join(root_d, fn)
                zf.write(fp, os.path.relpath(fp, out_dir))

    print(
        f"[al-mine] COMPLETE: {len(final_items)} rendered disagreement candidates -> {args.out_zip} "
        f"({os.path.getsize(args.out_zip)/1024:.0f} KB)",
        flush=True,
    )
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
