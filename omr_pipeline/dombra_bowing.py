#!/usr/bin/env python3
"""
Stage 4 — Kazakh Dombra Bowing (`П` / `V`) Mark Detector & Exact Notehead-Aligned Injector.

Detects traditional Kazakh dombra strumming/bowing strokes printed above staff systems:
  - `П` (қара қағыс / down-stroke) -> MusicXML `<notations><technical><down-bow/></technical></notations>`
  - `V` (ілме қағыс / up-stroke)   -> MusicXML `<notations><technical><up-bow/></technical></notations>`

Pipeline:
  1. Tilt-aware 5-line staff comb finder (robust to broken/faded lines, beams, and hairpins).
  2. Topological `П` / `V` glyph classifier (handles narrow Soviet `V`, wide flat `П`, modern
     engraved fonts, and split thin `V` fragments) with fermata, beam-stem, and Cyrillic
     tempo/title text-word rejection.
  3. Visual barline + notehead-column detection and monotonic DP alignment that maps each
     detected `П` / `V` mark directly onto its visually aligned voice-1 MusicXML notehead
     (with hard barline isolation so marks never spill into neighboring measures).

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


@dataclass
class _StaffGeometry:
    top_y: int
    bot_y: int
    left_x: int
    right_x: int
    y_left: int
    y_right: int
    spacing: int

    @property
    def height(self) -> int:
        return max(24, self.bot_y - self.top_y)

    def top_at(self, x: float) -> int:
        span = max(1.0, float(self.right_x - self.left_x))
        t = min(1.0, max(0.0, (x - self.left_x) / span))
        return int(round(self.y_left + (self.y_right - self.y_left) * t))

    def band(self) -> tuple[int, int, int, int]:
        return (self.top_y, self.bot_y, self.left_x, self.right_x)


def _best_five_line_comb(
    row_score: np.ndarray,
    img_h: int,
    d_range: range,
) -> tuple[int, int, float]:
    best_sc = -1e9
    best_y0 = int(img_h * 0.35)
    best_d = max(8, int(img_h * 0.075))
    for d in d_range:
        limit = img_h - 4 * d - 2
        if limit <= 2:
            continue
        for y0 in range(2, limit):
            line_sc = 0.0
            for k in range(5):
                yk = y0 + k * d
                line_sc += float(row_score[max(0, yk - 1) : min(img_h, yk + 2)].max())
            space_sc = 0.0
            for k in range(4):
                ys = y0 + int(round((k + 0.5) * d))
                space_sc += float(row_score[ys])
            sc = line_sc - 0.9 * space_sc
            if sc > best_sc:
                best_sc = sc
                best_y0 = y0
                best_d = d
    return best_y0, best_d, best_sc


def _find_staff_geometry(gray: np.ndarray) -> _StaffGeometry:
    """Locate exact 5-line musical staff geometry (including subtle scan tilt)."""
    h, w = gray.shape[:2]
    dark = (gray < 195).astype(np.uint8)
    # Remove vertically thick blobs/beams (>= 7px) so only thin horizontal staff lines/dashes remain
    v_thick = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)))
    thin = cv2.subtract(dark, v_thick)
    h_runs = cv2.morphologyEx(
        thin,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(8, w // 120), 1)),
    )
    rs = h_runs.sum(axis=1).astype(np.float32)

    d_min = max(6, int(h * 0.025))
    d_max = min(45, max(d_min + 1, int(h * 0.22)))
    y0, d, sc = _best_five_line_comb(rs, h, range(d_min, d_max + 1))

    if sc <= w * 0.35:
        # Fallback for unusual low-contrast/synthetic images
        row_sum = dark.sum(axis=1)
        staff_rows = np.where(row_sum > w * 0.35)[0]
        if len(staff_rows) >= 5:
            y0 = int(staff_rows[0])
            d = max(6, int(round((int(staff_rows[-1]) - y0) / 4.0)))
        else:
            y0 = int(h * 0.35)
            d = max(8, int(h * 0.075))

    top_y = y0
    bot_y = min(h - 1, y0 + 4 * d)
    col_sum = h_runs[max(0, top_y - 3) : min(h, bot_y + 4), :].sum(axis=0)
    xs = np.where(col_sum >= 2)[0]
    if len(xs) < 10:
        col_sum = dark[top_y : bot_y + 1, :].sum(axis=0)
        xs = np.where(col_sum >= 3)[0]
    left_x = int(xs[0]) if len(xs) else 0
    right_x = int(xs[-1]) if len(xs) else w - 1

    # Estimate subtle linear tilt across left and right thirds
    span = max(30, right_x - left_x)
    d_near = range(max(6, d - 1), min(max(7, h // 4), d + 2))
    yl, _, _ = _best_five_line_comb(h_runs[:, left_x : left_x + span // 3].sum(axis=1).astype(np.float32), h, d_near)
    yr, _, _ = _best_five_line_comb(h_runs[:, right_x - span // 3 : right_x + 1].sum(axis=1).astype(np.float32), h, d_near)
    if abs(yr - yl) > d:
        yl = yr = top_y

    return _StaffGeometry(
        top_y=top_y,
        bot_y=bot_y,
        left_x=left_x,
        right_x=right_x,
        y_left=yl,
        y_right=yr,
        spacing=d,
    )


def _find_staff_band(gray: np.ndarray) -> tuple[int, int, int, int]:
    """Locate (top_y, bot_y, left_x, right_x) of the 5-line musical staff."""
    return _find_staff_geometry(gray).band()


def _row_runs(row_bool: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive (start, end) column spans of True pixels in a 1-D boolean row."""
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for idx, val in enumerate(row_bool):
        if val and not in_run:
            in_run, start = True, idx
        elif not val and in_run:
            runs.append((start, idx - 1))
            in_run = False
    if in_run:
        runs.append((start, len(row_bool) - 1))
    return runs


def _classify_bowing_glyph(patch_bin: np.ndarray) -> tuple[str | None, float]:
    """
    Classify a normalized binary connected-component patch (1=ink, 0=white)
    as Kazakh dombra `П` (down-bow), `V` (up-bow), or None (other glyph/text/fermata/digit).
    """
    ph, pw = patch_bin.shape
    if ph < 8 or pw < 6:
        return None, 0.0
    aspect = pw / float(ph)
    if not (0.22 <= aspect <= 1.85):
        return None, 0.0

    # Resize to a canonical 24x24 grid for scale-invariant topological feature checks
    norm = cv2.resize(patch_bin.astype(np.uint8) * 255, (24, 24), interpolation=cv2.INTER_AREA)
    b = (norm > 95).astype(np.float32)

    fill = float(b.mean())
    if not (0.14 <= fill <= 0.78):
        return None, 0.0

    # --- Test 1: `П` (down-bow) topology ---
    # Single flat horizontal top bar with SQUARE top corners (rejects rounded fermata arches),
    # splitting into two vertical legs with an open bottom-center cavity.
    if 0.62 <= aspect <= 1.85:
        top_bar = float(b[0:9, 2:22].mean())
        tl_corner = float(b[0:6, 0:6].mean())
        tr_corner = float(b[0:6, 18:24].mean())
        left_leg = float(b[8:24, 0:8].mean())
        right_leg = float(b[8:24, 16:24].mean())
        bot_center_cavity = float(b[14:24, 8:16].mean())
        bot_edge = float(b[19:24, 8:16].mean())
        low_l = float(b[16:24, 0:9].mean())
        low_r = float(b[16:24, 15:24].mean())

        mid_two_leg_rows = 0
        for r in range(12, 23):
            rs = _row_runs(b[r] > 0.5)
            if len(rs) >= 2 and rs[0][0] <= 6 and rs[-1][1] >= 17 and (rs[-1][0] - rs[0][1]) >= 5:
                mid_two_leg_rows += 1

        top_wide_rows = sum(
            1
            for r in range(0, 10)
            for rs in [_row_runs(b[r] > 0.5)]
            if len(rs) == 1 and (rs[0][1] - rs[0][0] + 1) >= 15
        )

        # Allow one faded leg tip in low-DPI scans only when the top bar is rock-solid
        legs_ok = (
            (left_leg >= 0.22 and right_leg >= 0.22 and low_l >= 0.14 and low_r >= 0.14)
            or (top_bar >= 0.85 and left_leg >= 0.18 and right_leg >= 0.18 and max(low_l, low_r) >= 0.20)
        )

        if (
            top_bar >= 0.42
            and max(tl_corner, tr_corner) >= 0.38
            and (tl_corner + tr_corner) >= 0.45
            and top_wide_rows >= 2
            and legs_ok
            and bot_center_cavity <= 0.20
            and bot_edge <= 0.08
            and mid_two_leg_rows >= 3
        ):
            score = min(1.0, (top_bar + left_leg + right_leg) / 2.2 * (1.0 - bot_center_cavity * 1.8))
            if score >= 0.42:
                return "down-bow", float(score)

    # --- Test 2: `V` (up-bow) topology ---
    # Two separate wings in the upper half separated by a genuine open white notch,
    # converging to a single narrow central apex with empty bottom-left & bottom-right corners.
    if 0.22 <= aspect <= 1.48:
        bot_apex = float(b[16:24, 5:19].mean())
        bot_left_corner = float(b[19:24, 0:4].mean())
        bot_right_corner = float(b[19:24, 20:24].mean())
        top_left = float(b[0:10, 0:10].mean())
        top_right = float(b[0:10, 14:24].mean())

        two_wing_rows = 0
        max_top_gap = 0
        for r in range(0, 12):
            rs = _row_runs(b[r] > 0.5)
            if len(rs) >= 2:
                gap = rs[-1][0] - rs[0][1] - 1
                if rs[0][0] <= 9 and rs[-1][1] >= 14 and gap >= 2:
                    two_wing_rows += 1
                    max_top_gap = max(max_top_gap, gap)

        single_apex_rows = 0
        for r in range(16, 24):
            rs = _row_runs(b[r] > 0.5)
            if len(rs) == 1:
                w_r = rs[0][1] - rs[0][0] + 1
                if w_r <= 14 and rs[0][0] >= 2 and rs[0][1] <= 21:
                    single_apex_rows += 1

        top_cols = np.where(b[0:8, :].max(axis=0) > 0.5)[0]
        bot_cols = np.where(b[18:24, :].max(axis=0) > 0.5)[0]
        top_span = int(top_cols[-1] - top_cols[0] + 1) if len(top_cols) else 0
        bot_span = int(bot_cols[-1] - bot_cols[0] + 1) if len(bot_cols) else 24

        top_closed_rows = sum(
            1
            for r in range(0, 6)
            for rs in [_row_runs(b[r] > 0.5)]
            if len(rs) == 1 and (rs[0][1] - rs[0][0] + 1) >= 15
        )

        min_gap_req = 3 if aspect < 0.45 else 4
        min_narrow = 3 if aspect < 0.45 else 4
        if (
            top_closed_rows == 0
            and two_wing_rows >= 3
            and max_top_gap >= min_gap_req
            and single_apex_rows >= 4
            and top_left >= 0.16
            and top_right >= 0.16
            and bot_apex >= 0.26
            and bot_left_corner <= 0.12
            and bot_right_corner <= 0.12
            and top_span >= bot_span + min_narrow
        ):
            score = min(1.0, (top_left + top_right + bot_apex) / 1.9 * min(1.0, two_wing_rows / 4.0))
            if score >= 0.36:
                return "up-bow", float(score)

    return None, 0.0


def _load_gray(img_path_or_gray: str | np.ndarray) -> np.ndarray:
    if isinstance(img_path_or_gray, str):
        gray = cv2.imread(img_path_or_gray, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Could not read image: {img_path_or_gray}")
        return gray
    return cv2.cvtColor(img_path_or_gray, cv2.COLOR_BGR2GRAY) if img_path_or_gray.ndim == 3 else img_path_or_gray


def _detect_bowing_with_geom(gray: np.ndarray) -> tuple[list[BowingMark], _StaffGeometry]:
    geom = _find_staff_geometry(gray)
    top_y, bot_y, left_x, right_x = geom.band()
    sh = geom.height

    # Search strip above the staff (excluding leftmost clef margin)
    y_lo = max(0, top_y - int(sh * 2.4))
    y_hi = max(y_lo + 10, top_y - 1)
    x_lo = left_x + int((right_x - left_x) * 0.04)
    x_hi = right_x

    roi = gray[y_lo:y_hi, x_lo:x_hi]
    if roi.size == 0:
        return [], geom
    roi_h = roi.shape[0]
    bg = float(np.percentile(roi, 92))
    thr = min(205, max(165, int(bg * 0.80)))
    bin_roi = (roi < thr).astype(np.uint8)

    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_roi, connectivity=8)

    min_h = max(8, int(sh * 0.14))
    max_h = max(28, int(sh * 0.85))
    min_w = max(6, int(sh * 0.09))
    max_w = max(28, int(sh * 0.85))

    all_comps: list[tuple[int, int, int, int, int, float, float]] = []
    thin_frags: list[tuple[int, int, int, int, int]] = []
    raw_cands: list[tuple[BowingMark, int]] = []

    for i in range(1, n_lbl):
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        x, y, bw, bh, area = (
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_HEIGHT]),
            int(stats[i, cv2.CC_STAT_AREA]),
        )
        # Anything touching the top staff line is a stem/beam/clef/accidental, never a floating bowing mark
        touches_staff = (y + bh >= roi_h - 1)
        if touches_staff:
            continue
        if 6 <= bh <= max_h and 3 <= bw <= max_w * 2 and area >= 10:
            all_comps.append((i, x, y, bw, bh, cx, cy))
        if min_h <= bh <= max_h and min_w <= bw <= max_w and area >= 18:
            patch = (labels[y : y + bh, x : x + bw] == i).astype(np.uint8)
            kind, conf = _classify_bowing_glyph(patch)
            if kind is not None:
                raw_cands.append((
                    BowingMark(
                        kind=kind,
                        x_center=x_lo + cx,
                        y_center=y_lo + cy,
                        bbox=(x_lo + x, y_lo + y, bw, bh),
                        confidence=conf,
                    ),
                    i,
                ))
            elif bw <= int(sh * 0.22):
                thin_frags.append((i, x, y, bw, bh))
        elif min_h <= bh <= max_h and 3 <= bw <= int(sh * 0.22) and area >= 10:
            thin_frags.append((i, x, y, bw, bh))

    # Heal faded/broken thin `V` strokes split into two adjacent narrow fragments
    thin_frags.sort(key=lambda t: t[1])
    used_frags: set[int] = set()
    for a_idx in range(len(thin_frags)):
        if a_idx in used_frags:
            continue
        i1, x1, y1, w1, h1 = thin_frags[a_idx]
        for b_idx in range(a_idx + 1, min(len(thin_frags), a_idx + 4)):
            if b_idx in used_frags:
                continue
            i2, x2, y2, w2, h2 = thin_frags[b_idx]
            gap = x2 - (x1 + w1)
            if gap > max(6, int(sh * 0.14)):
                break
            if gap < -2:
                continue
            ov = min(y1 + h1, y2 + h2) - max(y1, y2)
            if ov < min(h1, h2) * 0.45:
                continue
            ux0, uy0 = min(x1, x2), min(y1, y2)
            ux1, uy1 = max(x1 + w1, x2 + w2), max(y1 + h1, y2 + h2)
            uw, uh = ux1 - ux0, uy1 - uy0
            if min_w <= uw <= max_w and min_h <= uh <= max_h:
                patch = np.isin(labels[uy0:uy1, ux0:ux1], [i1, i2]).astype(np.uint8)
                kind, conf = _classify_bowing_glyph(patch)
                if kind == "up-bow":
                    raw_cands.append((
                        BowingMark(
                            kind=kind,
                            x_center=x_lo + (ux0 + ux1) / 2.0,
                            y_center=y_lo + (uy0 + uy1) / 2.0,
                            bbox=(x_lo + ux0, y_lo + uy0, uw, uh),
                            confidence=conf,
                        ),
                        -1,
                    ))
                    used_frags.add(a_idx)
                    used_frags.add(b_idx)
                    break

    if not raw_cands:
        return [], geom

    # Reject letters embedded inside Cyrillic/Latin tempo or title text words
    cand_ids = {cid for _, cid in raw_cands if cid > 0}
    non_bow_comps = [t for t in all_comps if t[0] not in cand_ids]
    text_filtered: list[BowingMark] = []
    for mk, _ in raw_cands:
        gx, gy, bw, bh = mk.bbox
        lx0, ly0 = gx - x_lo, gy - y_lo
        cy_l = ly0 + bh / 2.0
        adj_non_bow = 0
        line_non_bow = 0
        for _, ox, oy, obw, obh, _, ocy in non_bow_comps:
            if abs(ocy - cy_l) <= max(bh, obh) * 0.55 and 0.55 <= (obh / float(bh)) <= 1.65:
                h_gap = max(ox - (lx0 + bw), lx0 - (ox + obw))
                if 0 <= h_gap <= max(bw, obw) * 0.65:
                    adj_non_bow += 1
                if -bw <= h_gap <= sh * 1.8:
                    line_non_bow += 1
        if adj_non_bow >= 1 and line_non_bow >= 3:
            continue
        text_filtered.append(mk)

    if not text_filtered:
        return [], geom

    # Row-band coherence filter (wide enough to tolerate low-beam vs high-beam shifts)
    if len(text_filtered) >= 4:
        ys = np.array([m.y_center for m in text_filtered])
        anchor_y = float(np.percentile(ys, 65))
        band_filtered = [m for m in text_filtered if abs(m.y_center - anchor_y) <= sh * 0.95]
    else:
        band_filtered = text_filtered

    # Deduplicate overlapping marks within 0.25 * sh horizontally
    band_filtered.sort(key=lambda m: m.x_center)
    dedup: list[BowingMark] = []
    for m in band_filtered:
        if dedup and abs(m.x_center - dedup[-1].x_center) < sh * 0.25:
            if m.confidence > dedup[-1].confidence:
                dedup[-1] = m
        else:
            dedup.append(m)

    return dedup, geom


def detect_bowing_marks(img_path_or_gray: str | np.ndarray) -> tuple[list[BowingMark], tuple[int, int, int, int]]:
    """
    Detect all Kazakh dombra `П` (down-bow) and `V` (up-bow) marks above a single-staff image.
    Returns (sorted_marks, staff_band=(top_y, bot_y, left_x, right_x)).
    """
    gray = _load_gray(img_path_or_gray)
    marks, geom = _detect_bowing_with_geom(gray)
    return marks, geom.band()


# ---------------------------------------------------------------------------
# Visual Barline & Notehead Detection + Monotonic DP Alignment
# ---------------------------------------------------------------------------

def _detect_barline_candidates(gray: np.ndarray, geom: _StaffGeometry) -> list[tuple[float, float]]:
    """Detect internal barline x-positions and confidence scores using tilt-aware staff edges."""
    top_y, bot_y, lx, rx = geom.band()
    d = geom.spacing
    sh = geom.height
    h_img, w_img = gray.shape[:2]

    band_slice = gray[max(0, top_y) : min(h_img, bot_y + 1), lx : rx + 1]
    if band_slice.size == 0:
        return []
    bg = float(np.percentile(band_slice, 92))
    thr = min(210, max(170, int(bg * 0.82)))
    dark = (gray < thr).astype(np.uint8)

    nk = max(5, int(round(d * 0.62)))
    blobs = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (nk, max(4, nk - 1))))
    dil = cv2.dilate(dark, np.ones((1, 3), np.uint8))

    span = max(1.0, float(rx - lx))
    x_start = lx + int(span * 0.08)
    x_end = rx - max(12, int(span * 0.03))
    if x_end <= x_start:
        return []

    col_fill = np.zeros(w_img, dtype=np.float32)
    for x in range(x_start, x_end):
        ty_x = geom.top_at(x)
        by_x = ty_x + 4 * d
        col_fill[x] = float(dil[max(0, ty_x + 2) : min(h_img, by_x - 1), x].mean())

    cands: list[tuple[float, float]] = []
    x = x_start
    pad_in = max(5, int(round(d * 0.45)))
    pad_out = max(12, int(round(d * 1.15)))
    wing = max(4, int(round(d * 0.45)))

    while x < x_end:
        if col_fill[x] >= 0.80:
            x0 = x
            while x < x_end and col_fill[x] >= 0.72:
                x += 1
            x1 = x - 1
            xc = (x0 + x1) / 2.0
            ty_x = geom.top_at(xc)
            by_x = ty_x + 4 * d
            above_ink = (
                float(dark[max(0, ty_x - pad_out) : max(0, ty_x - pad_in), max(0, x0 - 1) : min(w_img, x1 + 2)].mean())
                if ty_x > pad_in + 2
                else 0.0
            )
            below_ink = (
                float(dark[min(h_img, by_x + pad_in + 1) : min(h_img, by_x + pad_out + 1), max(0, x0 - 1) : min(w_img, x1 + 2)].mean())
                if by_x + pad_in + 2 < h_img
                else 0.0
            )
            lb = float(blobs[max(0, ty_x - 2) : min(h_img, by_x + 3), max(0, x0 - wing) : max(0, x0)].mean())
            rb = float(blobs[max(0, ty_x - 2) : min(h_img, by_x + 3), min(w_img, x1 + 1) : min(w_img, x1 + 1 + wing)].mean())
            if above_ink < 0.35 and below_ink < 0.35 and min(lb, rb) < 0.08 and max(lb, rb) < 0.32:
                score = float(col_fill[x0 : x1 + 1].max()) - 0.6 * (above_ink + below_ink) - 1.0 * (lb + rb)
                cands.append((xc, score))
        else:
            x += 1

    # Merge double / repeat barlines within 0.55 * sh
    merged: list[tuple[float, float]] = []
    for xc, sc in cands:
        if merged and (xc - merged[-1][0]) < sh * 0.55:
            px, ps = merged[-1]
            merged[-1] = ((px + xc) / 2.0, max(ps, sc) + 0.15)
        else:
            merged.append((xc, sc))
    return merged


def _detect_notehead_peaks(
    gray: np.ndarray,
    geom: _StaffGeometry,
    bar_xs: list[float],
) -> list[tuple[float, float]]:
    """Detect horizontal notehead-column centers (x_px, strength) across the staff band."""
    top_y, bot_y, lx, rx = geom.band()
    d = max(6, geom.spacing)
    sh = geom.height
    h_img, w_img = gray.shape[:2]

    band_slice = gray[max(0, top_y) : min(h_img, bot_y + 1), lx : rx + 1]
    if band_slice.size == 0:
        return []
    bg = float(np.percentile(band_slice, 92))
    thr = min(210, max(170, int(bg * 0.82)))
    dark = (gray < thr).astype(np.uint8)

    y0 = max(0, top_y - int(sh * 0.7))
    y1 = min(h_img, bot_y + int(sh * 0.7))
    sub = dark[y0:y1, :].copy()

    # Fill tiny enclosed white rings of hollow half/whole noteheads so they register as notehead blobs
    contours, hierarchy = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for idx, hier in enumerate(hierarchy[0]):
            if hier[3] != -1:  # interior hole
                _, _, cw, ch = cv2.boundingRect(contours[idx])
                if 2 <= cw <= int(d * 1.25) and 2 <= ch <= int(d * 1.05):
                    cv2.drawContours(sub, contours, idx, 1, -1)

    nk_w = max(5, int(round(d * 0.65)))
    nk_h = max(4, int(round(d * 0.55)))
    blobs = cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (nk_w, nk_h)))
    # Suppress thick horizontal beams (wider than 2.2 * staff-line spacing)
    beams = cv2.morphologyEx(
        blobs,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, int(round(d * 2.2))), 1)),
    )
    nh_only = cv2.subtract(blobs, beams)

    # Zero out confirmed barline columns
    for bx in bar_xs:
        b0 = max(0, int(bx - sh * 0.22))
        b1 = min(w_img, int(bx + sh * 0.22))
        nh_only[:, b0:b1] = 0

    prof = nh_only.sum(axis=0).astype(np.float32)
    ksize = max(5, int(round(d * 0.70)) | 1)
    smooth = cv2.GaussianBlur(prof.reshape(1, -1), (ksize, 1), 0).ravel()

    x_lo = lx + int((rx - lx) * 0.075)
    x_hi = rx - max(6, int(sh * 0.15))
    if x_hi <= x_lo + 4:
        return []
    nz = smooth[x_lo:x_hi]
    nz_pos = nz[nz > 0]
    if len(nz_pos) == 0:
        return []

    min_val = max(3.0, float(np.percentile(nz_pos, 35)) * 0.45)
    min_sep = max(11, int(round(d * 1.15)))
    peaks: list[tuple[float, float]] = []
    for x in range(x_lo + 1, x_hi - 1):
        if smooth[x] >= min_val and smooth[x] >= smooth[x - 1] and smooth[x] >= smooth[x + 1]:
            if peaks and (x - peaks[-1][0]) < min_sep:
                if smooth[x] > peaks[-1][1]:
                    peaks[-1] = (float(x), float(smooth[x]))
            else:
                peaks.append((float(x), float(smooth[x])))
    return peaks


def _select_measure_boundaries(
    n_measures: int,
    bar_cands: list[tuple[float, float]],
    peaks: list[tuple[float, float]],
    measure_note_counts: list[int],
    measure_weights: list[float],
    music_x0: float,
    music_x1: float,
) -> dict[int, float]:
    """
    Match confident visual barlines to exact internal measure boundaries k in 1..n_measures-1.
    Returns dict {boundary_index: barline_x} for every confidently matched boundary.
    """
    if n_measures <= 1 or not bar_cands:
        return {}

    good = [(x, sc) for x, sc in bar_cands if sc >= 0.60 and music_x0 + 20 < x < music_x1 - 15]
    if not good:
        return {}

    span_x = max(1.0, music_x1 - music_x0)
    tot_w = max(1e-3, sum(measure_weights))
    cum_w = [0.0]
    for w in measure_weights:
        cum_w.append(cum_w[-1] + w / tot_w)

    peak_xs = [px for px, _ in peaks]
    has_peaks = len(peak_xs) >= max(3, sum(measure_note_counts) // 2)

    # DP over internal boundaries k = 1..n_measures-1; each boundary matches a candidate idx or stays unmatched (-1).
    # State = (k, last_cand_idx + 1) -> min_cost; keep exact assignment of subset of good barlines to boundaries.
    n_b = n_measures - 1
    n_c = len(good)

    def _span_cost(m_start: int, m_end: int, xl: float, xr: float) -> float:
        exp_frac = cum_w[m_end] - cum_w[m_start]
        act_frac = (xr - xl) / span_x
        if act_frac <= 0.02:
            return 100.0
        cost = abs(act_frac - exp_frac) * 5.0
        if has_peaks:
            exp_notes = sum(measure_note_counts[m_start:m_end])
            n_peaks = sum(1 for px in peak_xs if xl + 3.0 < px < xr - 3.0)
            # Strongly reject spurious early barlines with 0 peaks when measure has notes
            if exp_notes >= 2 and n_peaks == 0:
                cost += 12.0
            else:
                cost += abs(n_peaks - exp_notes) / max(2.0, float(exp_notes)) * 2.4
        return cost

    # Build DP over locked boundary pairs: dp[(k, c_idx)] where k in 1..n_b, c_idx in 0..n_c-1
    # Starting from virtual boundary (k=0, x=music_x0) and ending at (k=n_measures, x=music_x1).
    skip_pen = 1.65  # penalty per unmatched internal measure boundary
    # dp_states maps (k, c_idx) -> (cost, parent_key)
    # Use c_idx = -1 for start boundary k = 0
    dp: dict[tuple[int, int], float] = {(0, -1): 0.0}
    parent: dict[tuple[int, int], tuple[int, int] | None] = {(0, -1): None}

    for k in range(1, n_b + 1):
        for ci in range(n_c):
            cx, csc = good[ci]
            best_val = 1e9
            best_prev = None
            for (pk, pci), pcost in dp.items():
                if pk >= k or pci >= ci:
                    continue
                px = music_x0 if pci == -1 else good[pci][0]
                if cx <= px + 18.0:
                    continue
                skipped = (k - pk - 1) * skip_pen
                sc = pcost + skipped + _span_cost(pk, k, px, cx) - 0.55 * csc
                if sc < best_val:
                    best_val = sc
                    best_prev = (pk, pci)
            if best_prev is not None:
                dp[(k, ci)] = best_val
                parent[(k, ci)] = best_prev

    # Close to end boundary k = n_measures at music_x1
    best_total = 1e9
    best_end = (0, -1)
    for (pk, pci), pcost in dp.items():
        px = music_x0 if pci == -1 else good[pci][0]
        skipped = (n_measures - pk - 1) * skip_pen
        tot = pcost + skipped + _span_cost(pk, n_measures, px, music_x1)
        if tot < best_total:
            best_total = tot
            best_end = (pk, pci)

    matched: dict[int, float] = {}
    cur: tuple[int, int] | None = best_end
    while cur is not None and cur[0] > 0:
        k, ci = cur
        matched[k] = good[ci][0]
        cur = parent[cur]
    return matched


def _align_span_anchors_to_peaks(
    exp_u: list[float],
    span_peaks: list[tuple[float, float]],
    x_left: float,
    x_right: float,
) -> tuple[list[float], bool]:
    """
    Map K chronological MusicXML anchors (with expected normalized positions `exp_u` in [0, 1])
    to exact visual notehead X-coordinates inside `[x_left, x_right]` using Monotonic DP.
    Returns `(anchor_xs, used_visual_peaks)`.
    """
    k_cnt = len(exp_u)
    if k_cnt == 0:
        return [], False
    span_w = max(1.0, x_right - x_left)
    fallback_xs = [x_left + u * span_w for u in exp_u]

    p_cnt = len(span_peaks)
    if p_cnt == 0:
        return fallback_xs, False

    peak_xs = [px for px, _ in span_peaks]
    peak_us = [(px - x_left) / span_w for px in peak_xs]
    max_s = max(s for _, s in span_peaks) or 1.0
    peak_str = [s / max_s for _, s in span_peaks]

    # Case 1: P >= K — choose K strictly increasing peaks matching expected layout & notehead strength
    if p_cnt >= k_cnt:
        inf = 1e9
        dp = [[inf] * p_cnt for _ in range(k_cnt)]
        back = [[-1] * p_cnt for _ in range(k_cnt)]
        for j in range(p_cnt - k_cnt + 1):
            dp[0][j] = 1.6 * abs(peak_us[j] - exp_u[0]) - 0.25 * peak_str[j]
        for i in range(1, k_cnt):
            exp_du = exp_u[i] - exp_u[i - 1]
            for j in range(i, p_cnt - (k_cnt - 1 - i)):
                emit = 1.6 * abs(peak_us[j] - exp_u[i]) - 0.25 * peak_str[j]
                best_v = inf
                best_p = -1
                for pj in range(i - 1, j):
                    du = peak_us[j] - peak_us[pj]
                    val = dp[i - 1][pj] + 3.0 * abs(du - exp_du) + emit
                    if val < best_v:
                        best_v = val
                        best_p = pj
                dp[i][j] = best_v
                back[i][j] = best_p

        best_j = min(range(k_cnt - 1, p_cnt), key=lambda j: dp[k_cnt - 1][j])
        chosen = [0] * k_cnt
        cur_j = best_j
        for i in range(k_cnt - 1, -1, -1):
            chosen[i] = cur_j
            cur_j = back[i][cur_j]
        return [peak_xs[j] for j in chosen], True

    # Case 2: 0 < P < K — anchor each detected peak to its best XML index, then interpolate gaps
    inf = 1e9
    dp = [[inf] * k_cnt for _ in range(p_cnt)]
    back = [[-1] * k_cnt for _ in range(p_cnt)]
    for i in range(k_cnt - p_cnt + 1):
        dp[0][i] = 1.6 * abs(peak_us[0] - exp_u[i])
    for j in range(1, p_cnt):
        du_p = peak_us[j] - peak_us[j - 1]
        for i in range(j, k_cnt - (p_cnt - 1 - j)):
            emit = 1.6 * abs(peak_us[j] - exp_u[i])
            best_v = inf
            best_pi = -1
            for pi in range(j - 1, i):
                du_e = exp_u[i] - exp_u[pi]
                val = dp[j - 1][pi] + 3.0 * abs(du_p - du_e) + emit
                if val < best_v:
                    best_v = val
                    best_pi = pi
            dp[j][i] = best_v
            back[j][i] = best_pi

    best_i = min(range(p_cnt - 1, k_cnt), key=lambda i: dp[p_cnt - 1][i])
    anchored: dict[int, float] = {}
    cur_i = best_i
    for j in range(p_cnt - 1, -1, -1):
        anchored[cur_i] = peak_xs[j]
        cur_i = back[j][cur_i]

    # Interpolate any un-anchored indices between their nearest anchored neighbors
    out_xs = list(fallback_xs)
    known = sorted(anchored.items())
    for idx, x_val in known:
        out_xs[idx] = x_val
    # Interpolate interior gaps
    for seg_i in range(len(known) - 1):
        i0, x0 = known[seg_i]
        i1, x1 = known[seg_i + 1]
        if i1 - i0 > 1:
            u0, u1 = exp_u[i0], exp_u[i1]
            du = max(1e-4, u1 - u0)
            for mid in range(i0 + 1, i1):
                frac = (exp_u[mid] - u0) / du
                out_xs[mid] = x0 + frac * (x1 - x0)
    # Extrapolate prefix/suffix gently within span bounds
    first_i, first_x = known[0]
    if first_i > 0:
        u_first = max(1e-4, exp_u[first_i])
        for idx in range(first_i):
            out_xs[idx] = x_left + (exp_u[idx] / u_first) * (first_x - x_left)
    last_i, last_x = known[-1]
    if last_i < k_cnt - 1:
        u_rem = max(1e-4, 1.0 - exp_u[last_i])
        for idx in range(last_i + 1, k_cnt):
            out_xs[idx] = last_x + ((exp_u[idx] - exp_u[last_i]) / u_rem) * (x_right - last_x)
    return out_xs, True


def _assign_marks_monotonic(
    marks: list[BowingMark],
    anchor_xs: list[float],
    max_tol_px: float,
) -> list[tuple[BowingMark, int]]:
    """
    Monotonic 1-to-1 DP matching sorted bowing marks to sorted notehead X-coordinates.
    Marks never cross order, each anchor receives at most one mark, and assignments
    beyond `max_tol_px` are rejected.
    """
    r_cnt = len(marks)
    k_cnt = len(anchor_xs)
    if r_cnt == 0 or k_cnt == 0:
        return []

    skip_cost = max_tol_px + 1.0
    # dp[r][k] = min cost processing first r marks using anchors in 0..k-1
    dp = [[0.0] * (k_cnt + 1) for _ in range(r_cnt + 1)]
    action = [[0] * (k_cnt + 1) for _ in range(r_cnt + 1)]  # 1=skip_mark, 2=skip_anchor, 3=match

    for r in range(1, r_cnt + 1):
        dp[r][0] = r * skip_cost
        action[r][0] = 1

    for r in range(1, r_cnt + 1):
        mx = marks[r - 1].x_center
        for k in range(1, k_cnt + 1):
            # Option 1: skip mark r-1
            best = dp[r - 1][k] + skip_cost
            act = 1
            # Option 2: skip anchor k-1
            v_skip_a = dp[r][k - 1]
            if v_skip_a < best:
                best = v_skip_a
                act = 2
            # Option 3: match mark r-1 to anchor k-1
            dist = abs(mx - anchor_xs[k - 1])
            if dist <= max_tol_px:
                v_match = dp[r - 1][k - 1] + dist
                if v_match < best:
                    best = v_match
                    act = 3
            dp[r][k] = best
            action[r][k] = act

    pairs: list[tuple[BowingMark, int]] = []
    r, k = r_cnt, k_cnt
    while r > 0 and k > 0:
        act = action[r][k]
        if act == 3:
            pairs.append((marks[r - 1], k - 1))
            r -= 1
            k -= 1
        elif act == 1:
            r -= 1
        else:
            k -= 1
    pairs.reverse()
    return pairs


def inject_bowing_into_measures(
    img_path_or_gray: str | np.ndarray,
    measures: list[ET.Element],
) -> dict:
    """
    Detect `П` / `V` marks on a single-system scan and inject `<down-bow/>` / `<up-bow/>`
    onto the visually aligned voice-1 main note/chord onsets in `measures` (in place).
    Grace notes and rests are skipped so they never distort spacing or steal bowing marks.
    """
    gray = _load_gray(img_path_or_gray)
    marks, geom = _detect_bowing_with_geom(gray)
    _, _, left_x, right_x = geom.band()
    sh = geom.height

    # Collect primary-voice note/chord anchors per measure with sublinear rhythmic widths
    per_measure_anchors: list[list[tuple[float, ET.Element]]] = []
    measure_weights: list[float] = []
    for m in measures:
        m_list: list[tuple[float, ET.Element]] = []
        cur_t = 0.0
        for el in m:
            if el.tag == "note":
                if (
                    el.find("chord") is not None
                    or el.find("rest") is not None
                    or el.find("grace") is not None
                ):
                    continue
                if (el.findtext("voice") or "1") != "1":
                    continue
                dur = float(el.findtext("duration") or 6.0)
                m_list.append((cur_t, el))
                cur_t += max(0.75, (dur / 6.0) ** 0.55)
        per_measure_anchors.append(m_list)
        measure_weights.append(max(1.2, cur_t + 1.0))

    total_anchors = sum(len(ml) for ml in per_measure_anchors)
    injected = 0
    alignment_mode = "none"

    if marks and total_anchors > 0:
        staff_w = max(1.0, float(right_x - left_x))
        music_x0 = left_x + staff_w * 0.085
        music_x1 = right_x - staff_w * 0.015

        bar_cands = _detect_barline_candidates(gray, geom)
        initial_bar_xs = [bx for bx, sc in bar_cands if sc >= 0.70]
        raw_peaks = _detect_notehead_peaks(gray, geom, initial_bar_xs)
        matched_bars = _select_measure_boundaries(
            len(measures),
            bar_cands,
            raw_peaks,
            [len(ml) for ml in per_measure_anchors],
            measure_weights,
            music_x0,
            music_x1,
        )
        confirmed_bar_xs = [matched_bars[k] for k in sorted(matched_bars)]
        peaks = raw_peaks if confirmed_bar_xs == initial_bar_xs else _detect_notehead_peaks(gray, geom, confirmed_bar_xs)

        # Build barline-delimited spans covering measures [0..len(measures)]
        boundary_indices = [0] + sorted(matched_bars.keys()) + [len(measures)]
        boundary_xs = [left_x + staff_w * 0.075] + confirmed_bar_xs + [right_x - staff_w * 0.01]

        used_visual_any = False
        # Assign each mark strictly to the span containing its x_center (prevents cross-barline spillover!)
        span_marks_buckets: list[list[BowingMark]] = [[] for _ in range(len(boundary_indices) - 1)]
        for mk in marks:
            placed = False
            for si in range(len(boundary_indices) - 1):
                xl, xr = boundary_xs[si], boundary_xs[si + 1]
                if (si == 0 or mk.x_center >= xl) and (si == len(boundary_indices) - 2 or mk.x_center < xr):
                    span_marks_buckets[si].append(mk)
                    placed = True
                    break
            if not placed:
                span_marks_buckets[-1].append(mk)

        for si in range(len(boundary_indices) - 1):
            m_start, m_end = boundary_indices[si], boundary_indices[si + 1]
            xl, xr = boundary_xs[si], boundary_xs[si + 1]
            s_marks = span_marks_buckets[si]
            if not s_marks:
                continue

            # Flatten voice-1 anchors inside this span with expected normalized positions
            span_els: list[ET.Element] = []
            span_ts: list[float] = []
            cur_t = 0.0
            for mi in range(m_start, m_end):
                if mi > m_start:
                    cur_t += 1.4  # interior un-detected barline gap
                m_list = per_measure_anchors[mi]
                if not m_list:
                    cur_t += 1.0
                    continue
                for local_t, el in m_list:
                    span_els.append(el)
                    span_ts.append(cur_t + local_t)
                cur_t += measure_weights[mi] - 1.0

            if not span_els:
                continue

            pad_l = 0.12 if m_start == 0 else 0.08
            pad_r = 0.07
            if len(span_ts) == 1:
                exp_u = [0.5]
            else:
                t0, t1 = span_ts[0], span_ts[-1]
                dt = max(1e-3, t1 - t0)
                exp_u = [pad_l + (1.0 - pad_l - pad_r) * ((t - t0) / dt) for t in span_ts]

            span_peaks = [(px, st) for px, st in peaks if xl + 2.0 < px < xr - 2.0]
            anchor_xs, used_vis = _align_span_anchors_to_peaks(exp_u, span_peaks, xl, xr)
            if used_vis:
                used_visual_any = True
                gaps = [anchor_xs[i + 1] - anchor_xs[i] for i in range(len(anchor_xs) - 1)]
                med_gap = float(np.median(gaps)) if gaps else float(sh)
                tol_px = max(0.85 * sh, med_gap * 0.72)
            else:
                # Synthetic notehead-free staff fallback
                tol_px = 0.12 * staff_w

            for mk, a_idx in _assign_marks_monotonic(s_marks, anchor_xs, tol_px):
                note_el = span_els[a_idx]
                notations = note_el.find("notations")
                if notations is None:
                    notations = ET.SubElement(note_el, "notations")
                tech = notations.find("technical")
                if tech is None:
                    tech = ET.SubElement(notations, "technical")
                if tech.find(mk.kind) is None:
                    ET.SubElement(tech, mk.kind)
                    injected += 1

        alignment_mode = "visual-notehead" if used_visual_any else "rhythmic-fallback"

    return {
        "detectedTotal": len(marks),
        "downBowCount": sum(1 for m in marks if m.kind == "down-bow"),
        "upBowCount": sum(1 for m in marks if m.kind == "up-bow"),
        "injectedIntoMusicXML": injected,
        "alignmentMode": alignment_mode,
        "marks": [m.to_dict() for m in marks],
    }


def inject_bowing_into_musicxml(
    img_path: str,
    mxml_in: str,
    mxml_out: str,
) -> dict:
    """
    Detect `П` / `V` marks on a single-system scan and inject `<down-bow/>` / `<up-bow/>`
    onto the visually aligned note/chord onsets in its MusicXML.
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
