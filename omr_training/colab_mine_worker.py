#!/usr/bin/env python3
"""
Colab T4 Worker — Stage 1: Noisy-Student Real Kazakh PDF Miner.

Runs `homr_dombra_v3` on ~90 real Kazakh kui PDF pages from 40+ diverse books
(strictly excluding test kuis Qosalqa, Aday, Sarzhaylau), applies adaptive
broken-line scan restoration where needed, runs Dombra Post-Processor, slices
into single-system (image, MusicXML) pairs, and applies a STRICT 5-point
mathematical + structural quality gate so ONLY beat-exact, alignment-verified
real Kazakh staves enter `noisy_student_real/`. With `--second-weights-dir`, Gate 5 also requires
two independently trained teachers to agree note-for-note.
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

import cv2
import numpy as np
from PIL import Image


def crop_systems_from_txt(img_path: str, txt_path: str) -> list[Image.Image]:
    """Crop every detected staff system cleanly from a page PNG using homr's staff boxes."""
    img = Image.open(img_path).convert("RGB")
    gray = np.array(img.convert("L"))
    h, w = gray.shape
    row_ink = (gray < 200).sum(axis=1)

    boxes = []
    if os.path.isfile(txt_path):
        for line in open(txt_path, "r", encoding="utf-8"):
            parts = line.strip().split()
            if len(parts) >= 5:
                cx, cy, bw, bh = map(float, parts[1:5])
                top = int((cy - bh / 2) * h)
                bot = int((cy + bh / 2) * h)
                if bot > top + 12:
                    boxes.append((top, bot))
    boxes.sort(key=lambda b: b[0])

    crops: list[Image.Image] = []
    for row_i, (top, bot) in enumerate(boxes, 1):
        sh = max(36, bot - top)
        if row_i == 1:
            y1 = max(0, top - int(sh * 1.45))
        else:
            prev_bot = boxes[row_i - 2][1]
            lo = min(top - 5, prev_bot + int(sh * 0.45))
            hi = max(lo + 1, top - int(sh * 0.35))
            seg = row_ink[lo:hi]
            cands = np.where(seg == seg.min())[0] + lo if len(seg) else np.array([max(0, top - int(sh * 0.7))])
            y1 = int(cands[len(cands) // 2])

        if row_i == len(boxes):
            y2 = min(h, bot + int(sh * 1.45))
        else:
            next_top = boxes[row_i][0]
            lo = min(next_top - 5, bot + int(sh * 0.45))
            hi = max(lo + 1, next_top - int(sh * 0.35))
            seg = row_ink[lo:hi]
            cands = np.where(seg == seg.min())[0] + lo if len(seg) else np.array([min(h, bot + int(sh * 0.7))])
            y2 = int(cands[len(cands) // 2])

        sub_dark = (gray[y1:y2, :] < 200).astype(np.uint8)
        xs = np.where(sub_dark.sum(axis=0) >= 4)[0]
        x1 = max(0, int(xs[0]) - 20) if len(xs) else 0
        x2 = min(w, int(xs[-1]) + 20) if len(xs) else w
        ys = np.where((gray[y1:y2, x1:x2] < 200).sum(axis=1) >= 3)[0]
        ty1 = max(y1, y1 + int(ys[0]) - 16) if len(ys) else y1
        ty2 = min(y2, y1 + int(ys[-1]) + 16) if len(ys) else y2
        if x2 <= x1 + 100 or ty2 <= ty1 + 30:
            crops.append(Image.new("RGB", (1400, 180), (255, 255, 255)))
            continue
        crop = img.crop((x1, ty1, x2, ty2))
        padded = Image.new("RGB", (crop.width + 28, crop.height + 28), (255, 255, 255))
        padded.paste(crop, (14, 14))
        tw = 1400
        nh = max(60, int(round(padded.height * (tw / padded.width))))
        crops.append(padded.resize((tw, nh), Image.Resampling.LANCZOS))
    return crops


def split_musicxml_by_systems(mxml_path: str) -> list[tuple[ET.Element, dict]]:
    """
    Split a page MusicXML into standalone single-system MusicXML trees,
    returning `(root_element, quality_metrics)` for each system.
    """
    tree = ET.parse(mxml_path)
    root = tree.getroot()
    part = root.find("part")
    if part is None:
        return []

    measures = part.findall("measure")
    if not measures:
        return []

    # Group measures into visual systems using <print new-system="yes"/>
    sys_groups: list[list[ET.Element]] = []
    cur: list[ET.Element] = []
    for m in measures:
        pr = m.find("print")
        is_new = pr is not None and (pr.attrib.get("new-system") == "yes" or pr.attrib.get("new-page") == "yes")
        if is_new and cur:
            sys_groups.append(cur)
            cur = []
        cur.append(m)
    if cur:
        sys_groups.append(cur)

    running = {"divisions": 12, "fifths": "0", "beats": 4, "beat_type": 4}
    out: list[tuple[ET.Element, dict]] = []

    for grp in sys_groups:
        start_state = dict(running)
        new_root = ET.Element("score-partwise", {"version": "4.0"})
        pl = ET.SubElement(new_root, "part-list")
        sp = ET.SubElement(pl, "score-part", {"id": "P1"})
        ET.SubElement(sp, "part-name").text = ""
        new_part = ET.SubElement(new_root, "part", {"id": "P1"})

        exact_bars = 0
        total_bars = len(grp)
        total_notes = 0
        spurious_clefs = 0
        multi_staves = 0

        for idx, m in enumerate(grp):
            for attr in m.findall("attributes"):
                if attr.findtext("divisions"):
                    running["divisions"] = int(attr.findtext("divisions"))
                if attr.find("key/fifths") is not None:
                    running["fifths"] = attr.findtext("key/fifths")
                if attr.find("time/beats") is not None and attr.find("time/beat-type") is not None:
                    try:
                        running["beats"] = int(attr.findtext("time/beats"))
                        running["beat_type"] = int(attr.findtext("time/beat-type"))
                    except ValueError:
                        pass
                if attr.find("staves") is not None and int(attr.findtext("staves") or 1) > 1:
                    multi_staves += 1
                for cl in attr.findall("clef"):
                    if f"{cl.findtext('sign')}{cl.findtext('line')}" != "G2":
                        spurious_clefs += 1

            # Check primary-voice exact rhythmic sum against current time signature
            expected_div = running["divisions"] * running["beats"] * (4.0 / running["beat_type"])
            v1_sum = 0
            for n in m.findall("note"):
                if n.find("grace") is not None:
                    continue
                if n.find("rest") is None:
                    total_notes += 1
                if n.find("chord") is None and (n.findtext("voice") or "1") == "1":
                    v1_sum += int(n.findtext("duration") or 0)
            if abs(v1_sum - expected_div) <= 0.5:
                exact_bars += 1

            mc = copy.deepcopy(m)
            for pr in list(mc.findall("print")):
                mc.remove(pr)
            if idx == 0:
                attr = mc.find("attributes")
                if attr is None:
                    attr = ET.Element("attributes")
                    mc.insert(0, attr)
                if attr.find("divisions") is None:
                    d_el = ET.Element("divisions")
                    d_el.text = str(start_state["divisions"])
                    attr.insert(0, d_el)
                if attr.find("key") is None:
                    k_el = ET.Element("key")
                    ET.SubElement(k_el, "fifths").text = str(start_state["fifths"])
                    attr.append(k_el)
                if attr.find("clef") is None:
                    c_el = ET.Element("clef")
                    ET.SubElement(c_el, "sign").text = "G"
                    ET.SubElement(c_el, "line").text = "2"
                    attr.append(c_el)
            new_part.append(mc)

        metrics = {
            "totalBars": total_bars,
            "exactBars": exact_bars,
            "exactBarRatio": exact_bars / max(1, total_bars),
            "totalNotes": total_notes,
            "spuriousClefs": spurious_clefs,
            "multiStaves": multi_staves,
        }
        out.append((new_root, metrics))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab T4 Noisy-Student real Kazakh PDF miner")
    parser.add_argument("--homr-root", default="/content/homr")
    parser.add_argument("--pages-dir", default="/content/mine_pages")
    parser.add_argument("--weights-dir", default="/content/homr_dombra_v3")
    parser.add_argument("--tools-dir", default="/content/mine_tools")
    parser.add_argument("--out-zip", default="/content/noisy_student_mined.zip")
    parser.add_argument(
        "--second-weights-dir", default=None,
        help="Second, independently trained teacher. A staff is kept only if both teachers agree (Gate 5).",
    )
    parser.add_argument("--max-disagreement", type=float, default=0.0, help="Max normalized note edit distance between teachers")
    args = parser.parse_args()

    os.chdir(args.homr_root)
    sys.path.insert(0, args.homr_root)
    sys.path.insert(0, args.tools_dir)

    from dombra_postprocess import postprocess_musicxml
    from homr.circle_of_fifths import strip_naturals
    from pseudo_label_agreement import disagreement, teachers_agree
    from homr.transformer.configs import default_config
    from scan_restorer import restore_image_file
    from training.omr_datasets.music_xml_parser import (
        music_xml_file_to_tokens,
        normalize_barlines_and_repeats,
    )
    from training.transformer.training_vocabulary import max_ledger_lines, read_tokens, to_decoder_branches, token_lines_to_str

    MAX_ALLOWED_LEDGER_LINES = 4

    pages = sorted(glob.glob(os.path.join(args.pages_dir, "*.png")))
    print(f"[mine] Found {len(pages)} real Kazakh PDF pages across diverse books", flush=True)

    # Step 1: Adaptive Stage-0 restoration ONLY on faded/broken-line pages
    work_dir = "/content/mine_work"
    os.makedirs(work_dir, exist_ok=True)
    restored_count = 0
    proc_pages = []
    for p in pages:
        dst = os.path.join(work_dir, os.path.basename(p))
        st = restore_image_file(p, dst, force=False)
        if st.triggered:
            restored_count += 1
        proc_pages.append((p, dst))
    print(f"[mine] Stage-0 adaptive restorer healed {restored_count}/{len(pages)} faded pages", flush=True)

    # Step 2: Run homr_dombra_v4 teacher across ALL pages in ONE warm CUDA T4 directory pass!
    run_custom = os.path.join(args.tools_dir, "run_homr_custom.py")
    unc_path = "/content/mine_uncertainty.json"
    cmd = [
        sys.executable, run_custom,
        "--weights-dir", args.weights_dir,
        "--constrained-decoding", "--dombra-mode",
        "--meter-tuplets", "--staff-repair", "--heal-lines",
        "--uncertainty-json", unc_path,
        "--write-staff-positions", "--no-title",
        work_dir,
    ]
    def _run_teacher(cmd_list: list[str], tag: str) -> None:
        done_pages = 0
        p = subprocess.Popen(cmd_list, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        tail: list[str] = []
        assert p.stdout is not None
        for line in p.stdout:
            s = line.strip()
            if s:
                tail.append(s)
                if len(tail) > 25:
                    tail.pop(0)
            if s.startswith("Finished ") and s.endswith(".png"):
                done_pages += 1
                if done_pages % 10 == 0 or done_pages == len(pages):
                    print(f"[mine:{tag}] {done_pages}/{len(pages)} pages done", flush=True)
        rc = p.wait()
        if rc != 0:
            print(f"[mine:{tag}] exited rc={rc}, tail:\n" + "\n".join(tail[-10:]), flush=True)

    print(f"[mine] Running Teacher A ({os.path.basename(args.weights_dir.rstrip('/'))}) on {len(pages)} pages on T4 CUDA...", flush=True)
    _run_teacher(cmd, "teacherA")

    # Step 2b: Optional second teacher on the same (restored) pages, in its own directory.
    work_dir_b = None
    if args.second_weights_dir:
        work_dir_b = "/content/mine_work_teacher_b"
        os.makedirs(work_dir_b, exist_ok=True)
        for _, work_p in proc_pages:
            shutil.copy2(work_p, os.path.join(work_dir_b, os.path.basename(work_p)))
        cmd_b = [
            sys.executable, run_custom,
            "--weights-dir", args.second_weights_dir,
            "--constrained-decoding", "--dombra-mode",
            "--meter-tuplets", "--staff-repair", "--heal-lines",
            "--write-staff-positions", "--no-title",
            work_dir_b,
        ]
        print(f"[mine] Running Teacher B ({os.path.basename(args.second_weights_dir.rstrip('/'))}) for the agreement gate...", flush=True)
        _run_teacher(cmd_b, "teacherB")

    # Step 3: Post-process, slice systems, and apply STRICT 5-point mathematical quality gate
    out_dir = "/content/noisy_student_out"
    img_out_dir = os.path.join(out_dir, "images")
    xml_out_dir = os.path.join(out_dir, "musicxml")
    tok_tmp_dir = os.path.join(out_dir, "_tok_check")
    for d in (img_out_dir, xml_out_dir, tok_tmp_dir):
        os.makedirs(d, exist_ok=True)

    records = []
    al_candidates = []
    stats = {
        "pagesTotal": len(pages),
        "pagesTranscribed": 0,
        "pagesAligned": 0,
        "systemsExamined": 0,
        "systemsAccepted": 0,
        "rejectedMisalignedPage": 0,
        "rejectedBeatMismatch": 0,
        "rejectedTooShortOrArtifacts": 0,
        "rejectedGutterOrAspect": 0,
        "rejectedTokenRoundtrip": 0,
        "rejectedTeacherDisagreement": 0,
        "agreementGate": bool(args.second_weights_dir),
    }

    for orig_p, work_p in proc_pages:
        raw_xml = os.path.splitext(work_p)[0] + ".musicxml"
        txt_p = os.path.splitext(work_p)[0] + ".txt"
        if not (os.path.isfile(raw_xml) and os.path.isfile(txt_p)):
            continue
        stats["pagesTranscribed"] += 1

        pp_xml = os.path.splitext(work_p)[0] + "_pp.musicxml"
        try:
            postprocess_musicxml(raw_xml, pp_xml)
        except Exception:
            continue

        # Crop from the ORIGINAL unmodified 300 DPI scan so student learns authentic real PDF pixels!
        crops = crop_systems_from_txt(orig_p, txt_p)
        sys_items = split_musicxml_by_systems(pp_xml)

        # Second teacher's systems for the same page (None -> gate disabled; [] -> teacher failed)
        sys_items_b = None
        if work_dir_b:
            raw_b = os.path.join(work_dir_b, os.path.splitext(os.path.basename(work_p))[0] + ".musicxml")
            sys_items_b = []
            if os.path.isfile(raw_b):
                pp_b = os.path.splitext(raw_b)[0] + "_pp.musicxml"
                try:
                    postprocess_musicxml(raw_b, pp_b)
                    sys_items_b = split_musicxml_by_systems(pp_b)
                except Exception:
                    sys_items_b = []

        # Gate 1: Exact 1-to-1 system count alignment between visual crops & MusicXML systems
        if not crops or len(crops) != len(sys_items):
            stats["rejectedMisalignedPage"] += 1
            continue
        stats["pagesAligned"] += 1

        page_stem = os.path.splitext(os.path.basename(orig_p))[0]
        for s_idx, (crop_im, (sys_root, sm)) in enumerate(zip(crops, sys_items), 1):
            stats["systemsExamined"] += 1

            # Gate 2: Structural & musical density sanity
            if (
                sm["spuriousClefs"] > 0
                or sm["multiStaves"] > 0
                or sm["totalBars"] < 2
                or sm["totalBars"] > 7
                or sm["totalNotes"] < 12
            ):
                stats["rejectedTooShortOrArtifacts"] += 1
                continue

            # Gate 3: Strict beat-sum exactness (100% of measures in the system sum to exact time signature!)
            if sm["exactBars"] != sm["totalBars"]:
                stats["rejectedBeatMismatch"] += 1
                al_candidates.append({
                    "page": page_stem,
                    "system": s_idx,
                    "totalBars": sm["totalBars"],
                    "exactBars": sm["exactBars"],
                    "mismatchBars": sm["totalBars"] - sm["exactBars"],
                    "notes": sm["totalNotes"],
                })
                continue

            # Gate 3b: Visual book-gutter & aspect-ratio hygiene filter (rejects 2-page spine bars!)
            crop_gray = np.array(crop_im.convert("L"))
            ch_px, cw_px = crop_gray.shape[:2]
            gutter_cols = int(np.sum((crop_gray < 100).mean(axis=0) > 0.65))
            aspect = cw_px / float(max(1, ch_px))
            if gutter_cols >= 12 or aspect < 3.5 or aspect > 16.0:
                stats["rejectedGutterOrAspect"] += 1
                continue

            # Gate 5: two independent teachers must agree note-for-note (catches beat-exact pitch errors)
            agreement = None
            if sys_items_b is not None:
                if len(sys_items_b) != len(sys_items) or not teachers_agree(
                    sys_root, sys_items_b[s_idx - 1][0], args.max_disagreement
                ):
                    stats["rejectedTeacherDisagreement"] += 1
                    if len(sys_items_b) == len(sys_items):
                        al_candidates.append({
                            "page": page_stem,
                            "system": s_idx,
                            "totalBars": sm["totalBars"],
                            "exactBars": sm["exactBars"],
                            "mismatchBars": 0,
                            "teacherDisagreement": round(disagreement(sys_root, sys_items_b[s_idx - 1][0]), 4),
                            "notes": sm["totalNotes"],
                        })
                    continue
                agreement = 1.0 - disagreement(sys_root, sys_items_b[s_idx - 1][0])

            # Gate 4: homr native token parser round-trip + ledger-line limit check
            sid = f"ns_{page_stem}_s{s_idx:02d}"
            xml_dst = os.path.join(xml_out_dir, f"{sid}.musicxml")
            ET.ElementTree(sys_root).write(xml_dst, encoding="utf-8", xml_declaration=True)
            try:
                parts = music_xml_file_to_tokens(xml_dst)
                if not parts or not parts[0]:
                    raise ValueError("empty tokens")
                syms = strip_naturals(normalize_barlines_and_repeats(parts[0]))
                tok_p = os.path.join(tok_tmp_dir, f"{sid}.tokens")
                with open(tok_p, "w", encoding="utf-8") as tf:
                    tf.write(token_lines_to_str(syms))
                parsed = read_tokens(tok_p)
                if len(parsed) > default_config.max_seq_len - 2 or max_ledger_lines(parsed) > MAX_ALLOWED_LEDGER_LINES:
                    raise ValueError("exceeds seq or ledger limit")
                to_decoder_branches(parsed)
            except Exception:
                if os.path.exists(xml_dst):
                    os.remove(xml_dst)
                stats["rejectedTokenRoundtrip"] += 1
                continue

            img_dst = os.path.join(img_out_dir, f"{sid}.png")
            crop_im.save(img_dst, optimize=True)
            records.append({
                "sampleId": sid,
                "source": "noisy_student_real",
                "page": page_stem,
                "bars": sm["totalBars"],
                "notes": sm["totalNotes"],
                "teacherAgreement": agreement,
                "imageRelPath": f"images/{sid}.png",
                "musicxmlRelPath": f"musicxml/{sid}.musicxml",
            })
            stats["systemsAccepted"] += 1

    shutil.rmtree(tok_tmp_dir, ignore_errors=True)
    with open(os.path.join(out_dir, "manifest.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "mining_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    # Save Active Learning uncertainty queue (hardest real staves ranked by mismatch & note density)
    al_candidates.sort(key=lambda x: (x["mismatchBars"], x.get("teacherDisagreement", 0.0), x["notes"]), reverse=True)
    with open(os.path.join(out_dir, "active_learning_queue.json"), "w", encoding="utf-8") as f:
        json.dump({"topUncertainSystems": al_candidates[:80], "totalFlagged": len(al_candidates)}, f, ensure_ascii=False, indent=2)
    if os.path.isfile(unc_path):
        shutil.copy2(unc_path, os.path.join(out_dir, "decoder_uncertainty.json"))

    with zipfile.ZipFile(args.out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for root_d, _, files in os.walk(out_dir):
            for fn in sorted(files):
                fp = os.path.join(root_d, fn)
                zf.write(fp, os.path.relpath(fp, out_dir))

    print("\n=== NOISY-STUDENT MINING COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)
    print(f"ZIP READY: {args.out_zip} ({os.path.getsize(args.out_zip)//(1024*1024)} MB)", flush=True)


if __name__ == "__main__":
    main()
