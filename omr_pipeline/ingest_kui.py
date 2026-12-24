#!/usr/bin/env python3
"""
One-command Kazakh Dombra OMR ingestion pipeline:
  PDF -> 300 DPI PNGs -> mula (local or Colab T4 GPU) -> Dombra Post-Processor
      -> Per-system crops & MusicXML slices -> Verovio interactive SVGs
      -> Web Audio score_data.json + MIDI -> Registered in OMR Review Workbench catalog.

Usage:
  python3 omr_pipeline/ingest_kui.py "/path/to/02. Әсемқоңыр.pdf"
  python3 omr_pipeline/ingest_kui.py "/path/to/02. Әсемқоңыр.pdf" --backend colab --title "Әсемқоңыр" --composer "Дина Нұрпейісова"
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime

import music21
import numpy as np
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, "omr_training"))
from homr_pin import HOMR_CPU_SPEC, HOMR_CUDA_SPEC  # noqa: E402
RUN_HOMR_CUSTOM = os.path.join(REPO_ROOT, "omr_training", "run_homr_custom.py")
REVIEW_APP_DIR = os.path.join(REPO_ROOT, "omr_review_app")
APP_DATA_DIR = os.path.join(REVIEW_APP_DIR, "data")
CATALOG_PATH = os.path.join(APP_DATA_DIR, "catalog.json")
OUT_ROOT = os.path.join(REPO_ROOT, "omr_output")

sys.path.insert(0, PIPELINE_DIR)
from dombra_bowing import inject_bowing_into_full_score, inject_bowing_into_musicxml  # noqa: E402
from dombra_tab import tab_musicxml_file  # noqa: E402
from dombra_postprocess import postprocess_musicxml  # noqa: E402
from model_choice import resolve_model, second_weights, uses_fixes  # noqa: E402
SCAN_RESTORER_PY = os.path.join(PIPELINE_DIR, "scan_restorer.py")

CYR_LATIN = {
    "а": "a", "ә": "a", "б": "b", "в": "v", "г": "g", "ғ": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "қ": "q", "л": "l", "м": "m", "н": "n",
    "ң": "ng", "о": "o", "ө": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ұ": "u",
    "ү": "u", "ф": "f", "х": "h", "һ": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sh",
    "ъ": "", "ы": "y", "і": "i", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def slugify(text: str) -> str:
    out = []
    for ch in text.lower():
        if ch in CYR_LATIN:
            out.append(CYR_LATIN[ch])
        elif ch.isalnum():
            out.append(ch)
        else:
            out.append("_")
    slug = re.sub(r"_+", "_", "".join(out)).strip("_")
    return slug or f"kui_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def extract_pdf_meta(pdf_path: str) -> tuple[str, str]:
    title = ""
    author = ""
    try:
        res = subprocess.run(["pdfinfo", pdf_path], capture_output=True, text=True, check=False)
        for line in res.stdout.splitlines():
            if line.startswith("Title:"):
                title = line.split(":", 1)[1].strip()
            elif line.startswith("Author:"):
                author = line.split(":", 1)[1].strip()
    except FileNotFoundError:
        pass
    if not title:
        stem = os.path.splitext(os.path.basename(pdf_path))[0]
        # Strip leading index like "01. " and split on " — " if present
        stem = re.sub(r"^\d+\.\s*", "", stem)
        if " — " in stem:
            parts = stem.split(" — ", 1)
            title = parts[0].strip()
            if not author:
                author = parts[1].strip()
        else:
            title = stem.strip()
    return title, author


def render_pdf_pages(pdf_path: str, pages_dir: str) -> list[str]:
    os.makedirs(pages_dir, exist_ok=True)
    prefix = os.path.join(pages_dir, "page")
    subprocess.run(["pdftoppm", "-png", "-r", "300", pdf_path, prefix], check=True)
    pages = sorted(glob.glob(os.path.join(pages_dir, "page-*.png")))
    if not pages:
        raise RuntimeError(f"pdftoppm produced no PNG pages for {pdf_path}")
    return pages


def run_homr_local(
    pages: list[str],
    work_dir: str,
    custom_weights: str | None = None,
    extra_custom_flags: list[str] | None = None,
) -> tuple[str, list[str], str | None]:
    unc_json: str | None = None
    if custom_weights:
        flags = list(extra_custom_flags or [])
        unc_json = os.path.join(work_dir, "decoder_uncertainty.json")
        if "--uncertainty-json" not in flags:
            flags.extend(["--uncertainty-json", unc_json])
        print(f"[homr local] Running with custom weights '{custom_weights}' ({' '.join(flags) or 'default'}) on {len(pages)} pages...", flush=True)
        cmd = [
            "uvx", "--python", "3.12", "--from", HOMR_CPU_SPEC, "python",
            RUN_HOMR_CUSTOM, "--weights-dir", os.path.abspath(custom_weights),
            *flags, "--write-staff-positions", *pages,
        ]
    else:
        print(f"[homr local] Running stock homr on {len(pages)} pages...", flush=True)
        cmd = ["uvx", "--python", "3.12", "--from", HOMR_CPU_SPEC, "homr", "--write-staff-positions", *pages]
    subprocess.run(cmd, cwd=work_dir, check=True)
    merged = os.path.join(os.path.dirname(pages[0]), os.path.splitext(os.path.basename(pages[0]))[0] + ".musicxml")
    staff_txts = [os.path.splitext(p)[0] + ".txt" for p in pages]
    if unc_json and not os.path.isfile(unc_json):
        unc_json = None
    return merged, staff_txts, unc_json


def run_homr_colab(
    pages: list[str],
    work_dir: str,
    session_name: str,
    keep_colab: bool,
    custom_weights: str | None = None,
    extra_custom_flags: list[str] | None = None,
) -> tuple[str, list[str], str | None]:
    print(f"[homr colab] Provisioning T4 GPU session '{session_name}'...", flush=True)
    zip_in = os.path.join(work_dir, "pages_upload.zip")
    with zipfile.ZipFile(zip_in, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in pages:
            zf.write(p, os.path.basename(p))

    weights_zip = None
    if custom_weights:
        weights_dir = os.path.abspath(custom_weights)
        onnx_files = sorted(glob.glob(os.path.join(weights_dir, "*.onnx")))
        if not onnx_files:
            raise RuntimeError(f"No *.onnx files found in custom weights dir: {weights_dir}")
        weights_zip = os.path.join(work_dir, "custom_weights.zip")
        with zipfile.ZipFile(weights_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for fp in onnx_files:
                zf.write(fp, os.path.basename(fp))
            zf.write(RUN_HOMR_CUSTOM, "run_homr_custom.py")
            for helper in ("homr_fixes.py", "staff_finder.py"):
                zf.write(os.path.join(os.path.dirname(RUN_HOMR_CUSTOM), helper), helper)
            if os.path.isfile(SCAN_RESTORER_PY):
                zf.write(SCAN_RESTORER_PY, "scan_restorer.py")

    subprocess.run(["colab", "new", "-s", session_name, "--gpu", "T4"], check=True)
    try:
        subprocess.run(["colab", "upload", "-s", session_name, zip_in, "/content/pages_upload.zip"], check=True)
        if weights_zip:
            print(f"[homr colab] Uploading custom ONNX weights ({os.path.basename(custom_weights)})...", flush=True)
            subprocess.run(["colab", "upload", "-s", session_name, weights_zip, "/content/custom_weights.zip"], check=True)
        remote_script = os.path.join(work_dir, "remote_homr.py")
        use_custom = bool(weights_zip)
        flags_repr = repr(extra_custom_flags or [])
        with open(remote_script, "w", encoding="utf-8") as f:
            f.write(
                "import glob, os, shutil, subprocess, zipfile\n"
                "os.makedirs('/content/homr_job', exist_ok=True)\n"
                "for old in glob.glob('/content/homr_job/*'):\n"
                "    os.remove(old) if os.path.isfile(old) else shutil.rmtree(old)\n"
                "with zipfile.ZipFile('/content/pages_upload.zip') as zf:\n"
                "    zf.extractall('/content/homr_job')\n"
                "pages = sorted(glob.glob('/content/homr_job/page-*.png'))\n"
                "uvx = shutil.which('uvx') or '/usr/local/bin/uvx'\n"
                + (
                    "os.makedirs('/content/custom_weights', exist_ok=True)\n"
                    "with zipfile.ZipFile('/content/custom_weights.zip') as zf:\n"
                    "    zf.extractall('/content/custom_weights')\n"
                    f"extra_flags = {flags_repr}\n"
                    f"cmd = [uvx, '--python', '3.12', '--from', '{HOMR_CUDA_SPEC}', 'python', "
                    "'/content/custom_weights/run_homr_custom.py', '--weights-dir', '/content/custom_weights', "
                    "'--uncertainty-json', '/content/homr_job/decoder_uncertainty.json', "
                    "*extra_flags, '--write-staff-positions', *pages]\n"
                    if use_custom
                    else f"cmd = [uvx, '--python', '3.12', '--from', '{HOMR_CUDA_SPEC}', 'homr', '--write-staff-positions', *pages]\n"
                )
                + "subprocess.run(cmd, check=True)\n"
                "with zipfile.ZipFile('/content/homr_out.zip', 'w', zipfile.ZIP_DEFLATED) as zf:\n"
                "    for p in sorted(glob.glob('/content/homr_job/*.musicxml') + glob.glob('/content/homr_job/*.txt') + glob.glob('/content/homr_job/*.json')):\n"
                "        zf.write(p, os.path.basename(p))\n"
                "print('COLAB_HOMR_DONE', flush=True)\n"
            )
        subprocess.run(["colab", "exec", "-s", session_name, "--timeout", "600", "-f", remote_script], check=True)
        zip_out = os.path.join(work_dir, "homr_out.zip")
        subprocess.run(["colab", "download", "-s", session_name, "/content/homr_out.zip", zip_out], check=True)
        out_dir = os.path.dirname(pages[0])
        with zipfile.ZipFile(zip_out) as zf:
            zf.extractall(out_dir)
    finally:
        if not keep_colab:
            print(f"[homr colab] Stopping session '{session_name}' (Zero Idle Burn)...", flush=True)
            subprocess.run(["colab", "stop", "-s", session_name], check=False)

    merged = os.path.join(os.path.dirname(pages[0]), os.path.splitext(os.path.basename(pages[0]))[0] + ".musicxml")
    staff_txts = [os.path.splitext(p)[0] + ".txt" for p in pages]
    unc_candidate = os.path.join(os.path.dirname(pages[0]), "decoder_uncertainty.json")
    unc_json = unc_candidate if os.path.isfile(unc_candidate) else None
    return merged, staff_txts, unc_json


def crop_systems_from_staff_txts(pages: list[str], staff_txts: list[str], orig_dir: str) -> list[dict]:
    """Crop every detected staff system cleanly from page PNGs using homr's YOLO staff boxes."""
    os.makedirs(orig_dir, exist_ok=True)
    crops_meta = []
    sys_idx = 0

    for pg_num, (img_path, txt_path) in enumerate(zip(pages, staff_txts), 1):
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
                    boxes.append((top, bot))
        boxes.sort(key=lambda b: b[0])

        for row_i, (top, bot) in enumerate(boxes, 1):
            sys_idx += 1
            sh = max(40, bot - top)
            if row_i == 1:
                y1 = max(0, top - int(sh * (1.4 if pg_num == 1 else 1.7)))
            else:
                prev_bot = boxes[row_i - 2][1]
                lo = min(top - 5, prev_bot + int(sh * 0.45))
                hi = max(lo + 1, top - int(sh * 0.35))
                seg = row_ink[lo:hi]
                min_v = seg.min()
                cands = np.where(seg == min_v)[0] + lo
                y1 = int(cands[len(cands) // 2])

            if row_i == len(boxes):
                y2 = min(h, bot + int(sh * 1.5))
            else:
                next_top = boxes[row_i][0]
                lo = min(next_top - 5, bot + int(sh * 0.45))
                hi = max(lo + 1, next_top - int(sh * 0.35))
                seg = row_ink[lo:hi]
                min_v = seg.min()
                cands = np.where(seg == min_v)[0] + lo
                y2 = int(cands[len(cands) // 2])

            sub_dark = (gray[y1:y2, :] < 200).astype(np.uint8)
            xs = np.where(sub_dark.sum(axis=0) >= 4)[0]
            x1 = max(0, int(xs[0]) - 24) if len(xs) else 0
            x2 = min(w, int(xs[-1]) + 24) if len(xs) else w

            ys = np.where((gray[y1:y2, x1:x2] < 200).sum(axis=1) >= 3)[0]
            ty1 = max(y1, y1 + int(ys[0]) - 18) if len(ys) else y1
            ty2 = min(y2, y1 + int(ys[-1]) + 18) if len(ys) else y2

            crop = img.crop((x1, ty1, x2, ty2))
            padded = Image.new("RGB", (crop.width + 32, crop.height + 32), (255, 255, 255))
            padded.paste(crop, (16, 16))
            target_w = 1400
            new_h = int(round(padded.height * (target_w / padded.width)))
            resized = padded.resize((target_w, new_h), Image.Resampling.LANCZOS)
            out_png = os.path.join(orig_dir, f"sys_{sys_idx:02d}.png")
            resized.save(out_png)
            crops_meta.append({"id": sys_idx, "page": pg_num, "row": row_i})

    return crops_meta


def extract_system_measure_ranges(mxml_path: str, expected_systems: int) -> list[list[int]]:
    """Infer measure ranges per system from <print new-system='yes'/> tags."""
    tree = ET.parse(mxml_path)
    root = tree.getroot()
    systems: list[list[int]] = []
    cur: list[int] = []
    for m in root.findall(".//measure"):
        num = int(m.attrib["number"])
        pr = m.find("print")
        is_new = pr is not None and (pr.attrib.get("new-system") == "yes" or pr.attrib.get("new-page") == "yes")
        if is_new and cur:
            systems.append(cur)
            cur = []
        cur.append(num)
    if cur:
        systems.append(cur)

    # If homr merged a page boundary without a new-system tag (len(systems) < expected_systems),
    # split the longest systems cleanly in half until counts match.
    while len(systems) < expected_systems:
        longest_idx = max(range(len(systems)), key=lambda i: len(systems[i]))
        seg = systems[longest_idx]
        if len(seg) < 2:
            break
        mid = len(seg) // 2
        systems[longest_idx : longest_idx + 1] = [seg[:mid], seg[mid:]]

    return systems


def slice_render_and_package(
    piece_id: str,
    title: str,
    composer: str,
    model_label: str,
    mxml_path: str,
    crops_meta: list[dict],
    sys_ranges: list[list[int]],
    total_pages: int,
    detect_bowing: bool = False,
    uncertainty_entries: list[dict] | None = None,
    bowing_counts: dict[int, int] | None = None,
) -> dict:
    piece_data_dir = os.path.join(APP_DATA_DIR, piece_id)
    mxml_dir = os.path.join(piece_data_dir, "mxml")
    svgs_dir = os.path.join(piece_data_dir, "svgs")
    os.makedirs(mxml_dir, exist_ok=True)
    os.makedirs(svgs_dir, exist_ok=True)

    tree = ET.parse(mxml_path)
    root = tree.getroot()
    part = root.find("part")
    all_measures = {int(m.attrib["number"]): m for m in part.findall("measure")}

    running = {"divisions": "12", "fifths": "0", "beats": "4", "beat_type": "4"}
    state_before = {}
    for num in sorted(all_measures):
        state_before[num] = dict(running)
        m = all_measures[num]
        for attr in m.findall("attributes"):
            if attr.findtext("divisions"):
                running["divisions"] = attr.findtext("divisions")
            if attr.find("key/fifths") is not None:
                running["fifths"] = attr.findtext("key/fifths")
            if attr.find("time/beats") is not None and attr.find("time/beat-type") is not None:
                running["beats"] = attr.findtext("time/beats")
                running["beat_type"] = attr.findtext("time/beat-type")

    unc_rank_map: dict[int, int] = {}
    if uncertainty_entries and len(uncertainty_entries) >= min(len(crops_meta), len(sys_ranges)):
        n_sys_tmp = min(len(crops_meta), len(sys_ranges))
        order = sorted(
            range(n_sys_tmp),
            key=lambda idx: float(
                uncertainty_entries[idx].get(
                    "meanEntropy", uncertainty_entries[idx].get("mean_entropy", 0.0)
                )
            ),
            reverse=True,
        )
        unc_rank_map = {idx: rank + 1 for rank, idx in enumerate(order)}

    systems_json = []
    n_sys = min(len(crops_meta), len(sys_ranges))
    for i in range(n_sys):
        cm = crops_meta[i]
        ms = sys_ranges[i]
        sid = cm["id"]
        m1, m2 = ms[0], ms[-1]

        new_root = ET.Element("score-partwise", {"version": "4.0"})
        pl = ET.SubElement(new_root, "part-list")
        sp = ET.SubElement(pl, "score-part", {"id": "P1"})
        ET.SubElement(sp, "part-name").text = ""
        new_part = ET.SubElement(new_root, "part", {"id": "P1"})
        st = state_before[m1]
        for idx_in_sys, mnum in enumerate(ms):
            m_copy = copy.deepcopy(all_measures[mnum])
            for pr in list(m_copy.findall("print")):
                m_copy.remove(pr)
            if idx_in_sys == 0:
                attr = m_copy.find("attributes")
                if attr is None:
                    attr = ET.Element("attributes")
                    m_copy.insert(0, attr)
                if attr.find("divisions") is None:
                    d_el = ET.Element("divisions")
                    d_el.text = st["divisions"]
                    attr.insert(0, d_el)
                if attr.find("key") is None:
                    k_el = ET.Element("key")
                    ET.SubElement(k_el, "fifths").text = st["fifths"]
                    attr.append(k_el)
                if attr.find("clef") is None:
                    c_el = ET.Element("clef")
                    ET.SubElement(c_el, "sign").text = "G"
                    ET.SubElement(c_el, "line").text = "2"
                    attr.append(c_el)
            new_part.append(m_copy)

        sys_mxml_path = os.path.join(mxml_dir, f"sys_{sid:02d}.musicxml")
        ET.ElementTree(new_root).write(sys_mxml_path, encoding="utf-8", xml_declaration=True)
        bowing_injected = 0
        if bowing_counts is not None:
            bowing_injected = int(bowing_counts.get(sid, 0))
        elif detect_bowing:
            orig_sys_png = os.path.join(piece_data_dir, "orig", f"sys_{sid:02d}.png")
            if os.path.isfile(orig_sys_png):
                try:
                    bres = inject_bowing_into_musicxml(orig_sys_png, sys_mxml_path, sys_mxml_path)
                    bowing_injected = int(bres.get("injectedIntoMusicXML", 0))
                except Exception:
                    bowing_injected = 0
        sys_entry = {
            "id": sid,
            "page": cm["page"],
            "row": cm["row"],
            "startMeasure": m1,
            "endMeasure": m2,
            "measures": ms,
            "bowingCount": bowing_injected,
            "origImage": f"/data/{piece_id}/orig/sys_{sid:02d}.png",
            "omrSvg": f"/data/{piece_id}/svgs/sys_{sid:02d}.svg",
        }
        if uncertainty_entries and i < len(uncertainty_entries):
            ue = uncertainty_entries[i]
            sys_entry["uncertainty"] = {
                "meanEntropy": round(float(ue.get("meanEntropy", ue.get("mean_entropy", 0.0))), 4),
                "lowConfSteps": int(ue.get("lowConfSteps", ue.get("low_conf_steps", 0))),
                "lowConfRatio": round(float(ue.get("lowConfRatio", ue.get("low_conf_ratio", 0.0))), 4),
                "rank": unc_rank_map.get(i, i + 1),
            }
        systems_json.append(sys_entry)

    # Render all single-system SVGs locally using Verovio
    render_code = (
        "import glob, os, verovio\n"
        f"mxml_dir = {mxml_dir!r}\n"
        f"svgs_dir = {svgs_dir!r}\n"
        "tk = verovio.toolkit()\n"
        "tk.setOptions({'breaks': 'none', 'scale': 48, 'pageMarginTop': 10, 'pageMarginBottom': 10, "
        "'pageMarginLeft': 12, 'pageMarginRight': 12, 'adjustPageHeight': True, 'adjustPageWidth': True, "
        "'svgViewBox': True, 'svgAdditionalAttribute': ['measure@n'], 'mnumInterval': 1})\n"
        "for p in sorted(glob.glob(os.path.join(mxml_dir, 'sys_*.musicxml'))):\n"
        "    tk.loadFile(p)\n"
        "    out = os.path.join(svgs_dir, os.path.basename(p).replace('.musicxml', '.svg'))\n"
        "    with open(out, 'w', encoding='utf-8') as f: f.write(tk.renderToSVG(1))\n"
        "print('Rendered SVGs:', len(glob.glob(os.path.join(svgs_dir, 'sys_*.svg'))))\n"
    )
    subprocess.run(["uvx", "--python", "3.12", "--with", "verovio", "python", "-c", render_code], check=True)

    # Extract Web Audio playback data via music21
    score = music21.converter.parse(mxml_path)
    p0 = score.parts[0]
    measures_audio = {}
    cur_ts, cur_ks = "4/4", 0
    for m in p0.getElementsByClass("Measure"):
        mnum = int(m.number)
        tss = list(m.getElementsByClass("TimeSignature"))
        if tss:
            cur_ts = tss[0].ratioString
        kss = list(m.getElementsByClass("KeySignature"))
        if kss:
            cur_ks = int(kss[0].sharps)
        events = []
        for el in m.flatten().notes:
            off = float(el.offset)
            dur = float(el.duration.quarterLength)
            if dur <= 0:
                dur = 0.25
            pitches = [int(p.midi) for p in el.pitches] if el.isChord else [int(el.pitch.midi)]
            events.append({"t": round(off, 4), "d": round(dur, 4), "m": pitches})
        events.sort(key=lambda x: x["t"])
        try:
            m_len = float(m.barDuration.quarterLength)
        except Exception:
            m_len = max([e["t"] + e["d"] for e in events] + [2.0])
        measures_audio[str(mnum)] = {
            "number": mnum,
            "timeSig": cur_ts,
            "keyFifths": cur_ks,
            "lengthQ": round(m_len, 4),
            "events": events,
        }

    score_data = {
        "pieceId": piece_id,
        "title": title,
        "composer": composer,
        "model": model_label,
        "totalPages": total_pages,
        "totalSystems": len(systems_json),
        "totalMeasures": len(all_measures),
        "defaultBpm": 108,
        "systems": systems_json,
        "measures": measures_audio,
    }
    with open(os.path.join(piece_data_dir, "score_data.json"), "w", encoding="utf-8") as f:
        json.dump(score_data, f, ensure_ascii=False)

    # Register in catalog.json
    catalog = {"pieces": []}
    if os.path.isfile(CATALOG_PATH):
        with open(CATALOG_PATH, "r", encoding="utf-8") as f:
            catalog = json.load(f)
    entry = {
        "pieceId": piece_id,
        "title": title,
        "composer": composer,
        "model": model_label,
        "totalSystems": len(systems_json),
        "totalMeasures": len(all_measures),
        "dataPath": f"/data/{piece_id}/score_data.json",
        "updatedAt": datetime.now().isoformat(timespec="seconds"),
    }
    catalog["pieces"] = [p for p in catalog.get("pieces", []) if p.get("pieceId") != piece_id]
    catalog["pieces"].append(entry)
    with open(CATALOG_PATH, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)

    return score_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a Kazakh dombra sheet music PDF into OMR Review Workbench")
    parser.add_argument("pdf", help="Path to sheet music PDF")
    parser.add_argument("--id", dest="piece_id", default=None, help="Custom piece ID slug")
    parser.add_argument("--title", default=None, help="Piece title (auto-detected from PDF if omitted)")
    parser.add_argument("--composer", default=None, help="Composer name (auto-detected from PDF if omitted)")
    parser.add_argument("--backend", choices=["local", "colab"], default="local", help="Where to run the model")
    parser.add_argument("--custom-weights", default=None, help="Directory with other ONNX weights to run instead of models/mula")
    parser.add_argument("--stock", action="store_true", help="Run the original upstream weights without any of our steps, for comparison")
    parser.add_argument(
        "--one-model", action="store_true",
        help="Do not let the second model read staves again whose bars do not fill their meter (faster)",
    )
    parser.add_argument(
        "--no-fixes", action="store_true",
        help="Turn off the fixes around the model: tuplets and meters checked against the bars, broken staves found and redrawn",
    )
    parser.add_argument("--beam-size", type=int, default=1, help="Beam width for Beat-Aware Beam Search (e.g. 4)")
    parser.add_argument("--auto-restore", action="store_true", help="Enable Stage-0 adaptive broken-staff-line restorer")
    parser.add_argument("--constrained-decoding", action="store_true", help="Enable Stage-3 grammar-constrained decoding")
    parser.add_argument("--dombra-mode", action="store_true", help="Enable Stage-3 Kazakh dombra treble-clef prior")
    parser.add_argument("--tta", action="store_true", help="Enable Stage-3 Musical-Reward Best-of-2 TTA")
    parser.add_argument("--detect-bowing", action="store_true", help="Enable Stage-4 Kazakh dombra П/V bowing detection & MusicXML injection")
    parser.add_argument("--colab-session", default="homr-gpu", help="Colab session name when --backend colab")
    parser.add_argument("--keep-colab", action="store_true", help="Do not stop Colab session after job")
    parser.add_argument("--skip-postprocess", action="store_true", help="Skip Kazakh Dombra Post-Processor")
    parser.add_argument(
        "--tab", default=None, metavar="TUNING",
        help="Also write dombra tablature (string/fret): auto, quart (D4-G4), quint (D4-A4) or HIGH,LOW",
    )
    args = parser.parse_args()

    weights, full = resolve_model(args)
    print(f"Model: {os.path.basename(os.path.abspath(weights)) if weights else 'original upstream weights'}"
          f"{', doubtful staves read again by a second model' if second_weights(args) else ''}", flush=True)

    extra_custom_flags: list[str] = []
    if full or args.auto_restore:
        extra_custom_flags.append("--auto-restore")
    if full or args.constrained_decoding:
        extra_custom_flags.append("--constrained-decoding")
    if full or args.dombra_mode:
        extra_custom_flags.append("--dombra-mode")
    if uses_fixes(args):
        extra_custom_flags += ["--meter-tuplets", "--staff-repair", "--heal-lines", "--staff-tta"]
    second = second_weights(args)
    if second:
        extra_custom_flags += ["--second-weights", second]
    if args.beam_size > 1:
        extra_custom_flags.extend(["--beam-size", str(args.beam_size)])
    if args.tta:
        extra_custom_flags.append("--tta")
    use_bowing = bool(full or args.detect_bowing)
    args.custom_weights = weights

    pdf_path = os.path.abspath(args.pdf)
    if not os.path.isfile(pdf_path):
        raise SystemExit(f"PDF not found: {pdf_path}")

    auto_title, auto_author = extract_pdf_meta(pdf_path)
    title = args.title or auto_title
    composer = args.composer or auto_author
    piece_id = args.piece_id or slugify(title)

    out_dir = os.path.join(OUT_ROOT, f"{piece_id}_mula")
    os.makedirs(out_dir, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"homr_{piece_id}_") as tmp:
        pages_dir = os.path.join(tmp, "pages")
        pages = render_pdf_pages(pdf_path, pages_dir)
        print(f"Rendered {len(pages)} pages for '{title}' ({composer}) -> pieceId='{piece_id}'", flush=True)

        model_name = os.path.basename(os.path.abspath(args.custom_weights)) if args.custom_weights else "original upstream weights"
        if args.backend == "colab":
            raw_mxml, staff_txts, unc_json = run_homr_colab(
                pages, tmp, args.colab_session, args.keep_colab,
                custom_weights=args.custom_weights,
                extra_custom_flags=extra_custom_flags,
            )
            model_label = f"{model_name} (CUDA)"
        else:
            raw_mxml, staff_txts, unc_json = run_homr_local(
                pages, tmp,
                custom_weights=args.custom_weights,
                extra_custom_flags=extra_custom_flags,
            )
            model_label = f"{model_name} (CPU)"

        uncertainty_entries: list[dict] | None = None
        if unc_json and os.path.isfile(unc_json):
            try:
                with open(unc_json, "r", encoding="utf-8") as f:
                    uncertainty_entries = json.load(f)
                shutil.copy2(unc_json, os.path.join(out_dir, f"{piece_id}_uncertainty.json"))
            except Exception:
                uncertainty_entries = None

        raw_dst = os.path.join(out_dir, f"{piece_id}_raw.musicxml")
        fixed_dst = os.path.join(out_dir, f"{piece_id}_mula.musicxml")
        shutil.copy2(raw_mxml, raw_dst)

        if args.skip_postprocess:
            shutil.copy2(raw_dst, fixed_dst)
            model_label = model_label.replace(" + Домбыра Post-Processor", " (raw)")
        else:
            log = postprocess_musicxml(raw_dst, fixed_dst, title=title, composer=composer)
            log_path = os.path.join(out_dir, f"{piece_id}_postprocess_log.json")
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(log.to_dict(), f, ensure_ascii=False, indent=2)
            print("Post-processor fixes:", json.dumps(log.to_dict(), ensure_ascii=False))

        # Crop original system images and infer per-system measure ranges
        orig_dir = os.path.join(APP_DATA_DIR, piece_id, "orig")
        crops_meta = crop_systems_from_staff_txts(pages, staff_txts, orig_dir)
        sys_ranges = extract_system_measure_ranges(fixed_dst, len(crops_meta))

        # Inject Stage-4 П/V bowing marks into the full-score MusicXML before MIDI, tab, and slicing
        bowing_counts: dict[int, int] | None = None
        if use_bowing:
            system_entries = [
                (os.path.join(orig_dir, f"sys_{cm['id']:02d}.png"), ms)
                for cm, ms in zip(crops_meta, sys_ranges)
            ]
            bowing_res = inject_bowing_into_full_score(fixed_dst, fixed_dst, system_entries)
            bowing_counts = {
                crops_meta[ps["systemIndex"] - 1]["id"]: int(ps["injected"])
                for ps in bowing_res["perSystem"]
                if 1 <= ps["systemIndex"] <= len(crops_meta)
            }
            print(
                f"Stage-4 bowing: detected={bowing_res['detectedTotal']}, "
                f"injected={bowing_res['injectedTotal']} "
                f"(down={bowing_res['downBowCount']}, up={bowing_res['upBowCount']})"
            )

        # Export MIDI (from full score with bowing if enabled)
        score = music21.converter.parse(fixed_dst)
        mid_dst = os.path.join(out_dir, f"{piece_id}_mula.mid")
        score.write("midi", fp=mid_dst)

        tab_lines = ""
        if args.tab:
            tab_xml = os.path.join(out_dir, f"{piece_id}_tab.musicxml")
            tab_txt = os.path.join(out_dir, f"{piece_id}_tab.txt")
            tres = tab_musicxml_file(fixed_dst, tab_xml, tuning=args.tab, text_out=tab_txt)
            print("Dombra tablature:", json.dumps(tres.to_dict(), ensure_ascii=False))
            tab_lines = f"  Tab:      {tab_xml} ({tres.tuning}, {len(tres.unplayable)} unplayable notes)\n"

        # Package slices, Verovio SVGs, and Web Audio data for Review Workbench
        score_data = slice_render_and_package(
            piece_id=piece_id,
            title=title,
            composer=composer,
            model_label=model_label,
            mxml_path=fixed_dst,
            crops_meta=crops_meta,
            sys_ranges=sys_ranges,
            total_pages=len(pages),
            detect_bowing=use_bowing,
            uncertainty_entries=uncertainty_entries,
            bowing_counts=bowing_counts,
        )

    print(
        f"\nDONE! '{title}' ingested ({score_data['totalSystems']} systems, {score_data['totalMeasures']} measures).\n"
        f"  MusicXML: {fixed_dst}\n"
        f"  MIDI:     {mid_dst}\n"
        f"{tab_lines}"
        f"  Review:   http://127.0.0.1:8780/?piece={piece_id}"
    )


if __name__ == "__main__":
    main()
