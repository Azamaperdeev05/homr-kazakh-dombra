#!/usr/bin/env python3
"""
Stage 4 — Kazakh Dombra Bowing (`П` / `V`) Mark Detector & MusicXML Injector.

Detects traditional Kazakh dombra strumming/bowing strokes printed above staff systems:
  - `П` (қара қағыс / down-stroke) -> MusicXML `<notations><technical><down-bow/></technical></notations>`
  - `V` (ілме қағыс / up-stroke)   -> MusicXML `<notations><technical><up-bow/></technical></notations>`

Works directly on cropped single-system PNGs (e.g., from `dombra_dataset/` or
`omr_review_app/data/<piece>/orig/sys_XX.png`) and aligns detected strokes to the
corresponding note/chord events in the system's MusicXML.

Usage:
  python3 omr_pipeline/dombra_bowing.py sys_01.png sys_01.musicxml out_with_bowing.musicxml
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class BowingMark:
    kind: str  # "down-bow" (П) or "up-bow" (V)
    x_center: float
    y_center: float
    bbox: tuple[int, int, int, int]  # x, y, w, h
    confidence: float

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "symbol": "П" if self.kind == "down-bow" else "V",
            "x": round(self.x_center, 1),
            "y": round(self.y_center, 1),
            "bbox": list(self.bbox),
            "confidence": round(self.confidence, 3),
        }


def _find_staff_band(gray: np.ndarray) -> tuple[int, int, int, int]:
    """Locate (top_y, bot_y, left_x, right_x) of the 5-line musical staff."""
    h, w = gray.shape[:2]
    dark = (gray < 185).astype(np.uint8)
    row_sum = dark.sum(axis=1)
    staff_rows = np.where(row_sum > w * 0.35)[0]
    if len(staff_rows) >= 5:
        top_y = int(staff_rows[0])
        bot_y = int(staff_rows[-1])
    else:
        top_y, bot_y = int(h * 0.35), int(h * 0.65)
    # Horizontal extent of staff lines
    col_sum = dark[top_y : bot_y + 1, :].sum(axis=0)
    xs = np.where(col_sum >= 3)[0]
    left_x = int(xs[0]) if len(xs) else 0
    right_x = int(xs[-1]) if len(xs) else w - 1
    return top_y, bot_y, left_x, right_x


def _classify_bowing_glyph(patch_bin: np.ndarray) -> tuple[str | None, float]:
    """
    Classify a normalized binary connected-component patch (1=ink, 0=white)
    as Kazakh dombra `П` (down-bow), `V` (up-bow), or None (other glyph/text/digit).
    """
    ph, pw = patch_bin.shape
    if ph < 8 or pw < 6:
        return None, 0.0
    aspect = pw / float(ph)
    if not (0.50 <= aspect <= 1.55):
        return None, 0.0

    # Resize to a canonical 24x24 grid for crisp geometric feature ratios
    norm = cv2.resize(patch_bin.astype(np.uint8) * 255, (24, 24), interpolation=cv2.INTER_AREA)
    b = (norm > 100).astype(np.float32)

    fill = float(b.mean())
    if not (0.14 <= fill <= 0.68):
        return None, 0.0

    # --- Test 1: `П` (down-bow) geometry ---
    # Strong top horizontal bar (often thick, occupying top 35-45%), left & right vertical legs,
    # OPEN bottom-center cavity in lower half!
    top_bar = float(b[0:9, 2:22].mean())
    left_leg = float(b[8:24, 0:8].mean())
    right_leg = float(b[8:24, 16:24].mean())
    bot_center_cavity = float(b[13:24, 8:16].mean())
    bot_edge = float(b[19:24, 8:16].mean())  # Rejects 'O', '0', 'D', 'B', 'Д', 'а', 'е'

    if top_bar >= 0.40 and left_leg >= 0.30 and right_leg >= 0.30 and bot_center_cavity <= 0.16 and bot_edge <= 0.08:
        if float(b[16:24, 0:9].mean()) >= 0.24 and float(b[16:24, 15:24].mean()) >= 0.24:
            score = min(1.0, (top_bar + left_leg + right_leg) / 2.2 * (1.0 - bot_center_cavity * 2.0))
            if score >= 0.45:
                return "down-bow", float(score)

    # --- Test 2: `V` (up-bow) geometry ---
    # Open top-center cavity, ink in top-left & top-right wings, pointed bottom-center apex,
    # empty bottom-left & bottom-right corners!
    top_center_cavity = float(b[0:10, 9:15].mean())
    top_left = float(b[0:9, 0:9].mean())
    top_right = float(b[0:9, 15:24].mean())
    bot_apex = float(b[16:24, 7:17].mean())
    bot_left_corner = float(b[18:24, 0:5].mean())
    bot_right_corner = float(b[18:24, 19:24].mean())

    if (
        top_center_cavity <= 0.16
        and top_left >= 0.22
        and top_right >= 0.22
        and bot_apex >= 0.32
        and bot_left_corner <= 0.12
        and bot_right_corner <= 0.12
    ):
        # Reject horizontal middle bars (like 'A', 'H', '4') by checking top-half width > bottom-half width
        top_width = int(np.sum(b[0:6, :].max(axis=0) > 0))
        bot_width = int(np.sum(b[18:24, :].max(axis=0) > 0))
        if top_width >= bot_width + 4:
            score = min(1.0, (top_left + top_right + bot_apex) / 1.9 * (1.0 - top_center_cavity * 2.0))
            if score >= 0.45:
                return "up-bow", float(score)

    return None, 0.0


def detect_bowing_marks(img_path_or_gray: str | np.ndarray) -> tuple[list[BowingMark], tuple[int, int, int, int]]:
    """
    Detect all Kazakh dombra `П` (down-bow) and `V` (up-bow) marks above a single-staff image.
    Returns (sorted_marks, staff_band=(top_y, bot_y, left_x, right_x)).
    """
    if isinstance(img_path_or_gray, str):
        gray = cv2.imread(img_path_or_gray, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Could not read image: {img_path_or_gray}")
    else:
        gray = cv2.cvtColor(img_path_or_gray, cv2.COLOR_BGR2GRAY) if img_path_or_gray.ndim == 3 else img_path_or_gray

    h, w = gray.shape[:2]
    top_y, bot_y, left_x, right_x = _find_staff_band(gray)
    sh = max(24, bot_y - top_y)

    # Search strip above the staff (excluding left clef region ~7% of staff width)
    y_lo = max(0, top_y - int(sh * 2.2))
    y_hi = max(y_lo + 10, top_y - 2)
    x_lo = left_x + int((right_x - left_x) * 0.055)
    x_hi = right_x

    roi = gray[y_lo:y_hi, x_lo:x_hi]
    bin_roi = (roi < 175).astype(np.uint8)

    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_roi, connectivity=8)

    # Expected bowing-mark height bounds relative to staff height
    min_h = max(10, int(sh * 0.11))
    max_h = max(28, int(sh * 0.72))
    min_w = max(8, int(sh * 0.10))
    max_w = max(28, int(sh * 0.78))

    # First pass: collect all medium components to detect tempo-text lines (dense clusters of >5 words/letters)
    all_cands = []
    for i in range(1, n_lbl):
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        x, y, bw, bh, area = (
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_HEIGHT]),
            int(stats[i, cv2.CC_STAT_AREA]),
        )
        if min_h <= bh <= max_h and min_w <= bw <= max_w and area >= 22:
            patch = (labels[y : y + bh, x : x + bw] == i).astype(np.uint8)
            kind, conf = _classify_bowing_glyph(patch)
            if kind is not None:
                all_cands.append(BowingMark(
                    kind=kind,
                    x_center=x_lo + cx,
                    y_center=y_lo + cy,
                    bbox=(x_lo + x, y_lo + y, bw, bh),
                    confidence=conf,
                ))

    if not all_cands:
        return [], (top_y, bot_y, left_x, right_x)

    # Row-band coherence filter: bowing marks on a staff always lie along a consistent horizontal band
    # (near the median y of detected marks, within +-0.55*sh) — cleanly rejects title/tempo text high above!
    ys = np.array([m.y_center for m in all_cands])
    # Prefer the lower horizontal band (closer to the staff) when tempo text is high above
    if len(all_cands) >= 3:
        # Cluster around the 65th percentile y (closest to staff, below title/tempo text)
        anchor_y = float(np.percentile(ys, 65))
        filtered = [m for m in all_cands if abs(m.y_center - anchor_y) <= sh * 0.55]
    else:
        filtered = all_cands

    # Deduplicate overlapping marks within 0.35*sh horizontally
    filtered.sort(key=lambda m: m.x_center)
    dedup: list[BowingMark] = []
    for m in filtered:
        if dedup and abs(m.x_center - dedup[-1].x_center) < sh * 0.30:
            if m.confidence > dedup[-1].confidence:
                dedup[-1] = m
        else:
            dedup.append(m)

    return dedup, (top_y, bot_y, left_x, right_x)


def inject_bowing_into_measures(
    img_path_or_gray: str | np.ndarray,
    measures: list[ET.Element],
) -> dict:
    """
    Detect `П` / `V` marks on a single-system scan and inject `<down-bow/>` / `<up-bow/>`
    onto the horizontally aligned voice-1 main note/chord onsets in `measures` (in place).
    Grace notes and rests are skipped so they never distort spacing or steal bowing marks.
    """
    marks, (top_y, bot_y, left_x, right_x) = detect_bowing_marks(img_path_or_gray)

    # Collect primary-voice note/chord anchors in chronological order with cumulative rhythmic x-position
    anchors: list[tuple[float, ET.Element]] = []
    cur_t = 0.0
    for m in measures:
        cur_t += 1.5  # barline spacing
        for el in m:
            if el.tag == "note":
                if (
                    el.find("chord") is not None
                    or el.find("rest") is not None
                    or el.find("grace") is not None
                ):
                    continue
                voice = el.findtext("voice") or "1"
                if voice != "1":
                    continue
                dur = float(el.findtext("duration") or 6.0)
                anchors.append((cur_t, el))
                # Visual spacing scales sublinearly with note duration (engraving proportion)
                cur_t += max(0.75, (dur / 6.0) ** 0.55)

    injected = 0
    if marks and anchors:
        # Normalize both mark x-coordinates and musical anchor positions into [0, 1]
        music_x0 = left_x + (right_x - left_x) * 0.09
        music_x1 = right_x - (right_x - left_x) * 0.02
        span_x = max(1.0, music_x1 - music_x0)

        t_min, t_max = anchors[0][0], anchors[-1][0]
        span_t = max(1e-3, t_max - t_min)
        anchor_norm = [(t - t_min) / span_t for t, _ in anchors]

        used_indices: set[int] = set()
        for mk in marks:
            mx = (mk.x_center - music_x0) / span_x
            # Find nearest unused anchor within reasonable horizontal tolerance
            best_i = None
            best_d = 1e9
            for idx, ax in enumerate(anchor_norm):
                if idx in used_indices:
                    continue
                d = abs(ax - mx)
                if d < best_d:
                    best_d = d
                    best_i = idx
            if best_i is not None and best_d <= 0.12:
                used_indices.add(best_i)
                note_el = anchors[best_i][1]
                notations = note_el.find("notations")
                if notations is None:
                    notations = ET.SubElement(note_el, "notations")
                tech = notations.find("technical")
                if tech is None:
                    tech = ET.SubElement(notations, "technical")
                if tech.find(mk.kind) is None:
                    ET.SubElement(tech, mk.kind)
                    injected += 1

    return {
        "detectedTotal": len(marks),
        "downBowCount": sum(1 for m in marks if m.kind == "down-bow"),
        "upBowCount": sum(1 for m in marks if m.kind == "up-bow"),
        "injectedIntoMusicXML": injected,
        "marks": [m.to_dict() for m in marks],
    }


def inject_bowing_into_musicxml(
    img_path: str,
    mxml_in: str,
    mxml_out: str,
) -> dict:
    """
    Detect `П` / `V` marks on a single-system scan and inject `<down-bow/>` / `<up-bow/>`
    onto the horizontally aligned note/chord onsets in its MusicXML.
    """
    tree = ET.parse(mxml_in)
    root = tree.getroot()
    res = inject_bowing_into_measures(img_path, root.findall(".//measure"))
    os.makedirs(os.path.dirname(os.path.abspath(mxml_out)), exist_ok=True)
    tree.write(mxml_out, encoding="utf-8", xml_declaration=True)
    return res


def inject_bowing_into_full_score(
    mxml_in: str,
    mxml_out: str,
    system_entries: list[tuple[str, list[int]]],
) -> dict:
    """
    Detect and inject `П` / `V` bowing marks across every system of a full-score MusicXML.
    `system_entries` is a list of `(system_image_path, measure_numbers)` aligned per system.
    """
    tree = ET.parse(mxml_in)
    root = tree.getroot()
    part = root.find("part")
    measures_by_num: dict[int, ET.Element] = {}
    if part is not None:
        for m in part.findall("measure"):
            try:
                measures_by_num[int(m.attrib["number"])] = m
            except (KeyError, ValueError):
                continue

    detected_total = 0
    down_total = 0
    up_total = 0
    injected_total = 0
    per_system: list[dict] = []

    for sys_idx, (img_path, measure_nums) in enumerate(system_entries, 1):
        sys_measures = [measures_by_num[n] for n in measure_nums if n in measures_by_num]
        detected = 0
        injected = 0
        if img_path and os.path.isfile(img_path) and sys_measures:
            try:
                bres = inject_bowing_into_measures(img_path, sys_measures)
                detected = int(bres.get("detectedTotal", 0))
                down_total += int(bres.get("downBowCount", 0))
                up_total += int(bres.get("upBowCount", 0))
                injected = int(bres.get("injectedIntoMusicXML", 0))
            except Exception:
                detected = 0
                injected = 0
        detected_total += detected
        injected_total += injected
        per_system.append({
            "systemIndex": sys_idx,
            "measures": list(measure_nums),
            "detected": detected,
            "injected": injected,
        })

    os.makedirs(os.path.dirname(os.path.abspath(mxml_out)), exist_ok=True)
    tree.write(mxml_out, encoding="utf-8", xml_declaration=True)
    return {
        "systemsProcessed": len(per_system),
        "detectedTotal": detected_total,
        "downBowCount": down_total,
        "upBowCount": up_total,
        "injectedTotal": injected_total,
        "perSystem": per_system,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Detect Kazakh dombra П/V bowing marks and inject into MusicXML")
    parser.add_argument("image", help="Single-system scan PNG")
    parser.add_argument("mxml_in", nargs="?", default=None, help="Input single-system MusicXML")
    parser.add_argument("mxml_out", nargs="?", default=None, help="Output MusicXML with <down-bow/> / <up-bow/>")
    args = parser.parse_args()

    if args.mxml_in and args.mxml_out:
        res = inject_bowing_into_musicxml(args.image, args.mxml_in, args.mxml_out)
    else:
        marks, band = detect_bowing_marks(args.image)
        res = {
            "staffBand": list(band),
            "detectedTotal": len(marks),
            "downBowCount": sum(1 for m in marks if m.kind == "down-bow"),
            "upBowCount": sum(1 for m in marks if m.kind == "up-bow"),
            "marks": [m.to_dict() for m in marks],
        }
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
