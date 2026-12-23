#!/usr/bin/env python3
"""
Stage 0 — Adaptive Geometric 5-Line Comb Scan Restorer (`homr_dombra_v4`).

Specifically solves the #1 remaining OMR failure mode (`broken_toner_faded`, e.g.
Sarzhaylau vintage scans) where severely eroded, dashed, or faded staff lines cause
SegNet staff detection to lose broken segments BEFORE the transformer sees the music.

How it works (zero notehead smearing!):
  1. Measures background illumination unevenness, horizontal staff-line fragmentation,
     and isolated dust speck density. Crisp scans pass through 100% untouched.
  2. Flattens uneven scanner-lamp waves via large-kernel paper illumination normalization.
  3. Removes isolated 1-2px photocopy dust specks (preserves staccato dots >= 8px).
  4. Fits exact 5-line parallel staff combs `(y0, spacing d, tilt angle)` via Radon/tilt
     projection on thin horizontal ink runs, then reconstructs ONLY missing white gaps
     along the 5 exact staff-line trajectories with crisp 1.5px continuous strokes —
     NEVER smearing adjacent close noteheads or dense sextuplets!
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RestoreStats:
    triggered: bool
    reason: str
    bg_unevenness: float
    fragmentation_score: float
    specks_removed: int
    staves_healed: int

    def to_dict(self) -> dict:
        return {
            "triggered": self.triggered,
            "reason": self.reason,
            "bgUnevenness": round(self.bg_unevenness, 2),
            "fragmentationScore": round(self.fragmentation_score, 3),
            "specksRemoved": self.specks_removed,
            "stavesHealed": self.staves_healed,
        }


def analyze_scan_degradation(gray: np.ndarray) -> tuple[bool, str, float, float]:
    """Detect whether a sheet-music scan suffers from faded toner, uneven lighting, or broken staff lines."""
    h, w = gray.shape[:2]
    k_bg = max(31, (min(h, w) // 18) | 1)
    bg_est = cv2.GaussianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), (k_bg, k_bg), 0)
    bg_uneven = float(np.percentile(bg_est, 95) - np.percentile(bg_est, 10))

    ink = (gray < 185).astype(np.uint8)
    row_density = ink.mean(axis=1)
    cand_rows = np.where((row_density > 0.05) & (row_density < 0.50))[0]
    frag_scores = []
    for r in cand_rows:
        row_bits = ink[r]
        transitions = int(np.sum((row_bits[1:] == 1) & (row_bits[:-1] == 0)))
        ink_px = int(row_bits.sum())
        if ink_px > w * 0.05:
            frag_scores.append(transitions / max(1, ink_px))
    frag_score = float(np.percentile(frag_scores, 85)) if len(frag_scores) >= 5 else 0.0

    # Check if there are few solid continuous staff rows (> 0.55 density) compared to fragmented rows
    solid_rows = int(np.sum(row_density > 0.55))
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    tiny_count = int(np.sum((stats[1:, cv2.CC_STAT_AREA] <= 2))) if num_labels > 1 else 0
    speck_density = tiny_count / max(1.0, (h * w) / 100000.0)

    reasons = []
    if bg_uneven > 24.0:
        reasons.append(f"uneven_bg({bg_uneven:.1f})")
    if frag_score > 0.175 and solid_rows < 4:
        reasons.append(f"broken_lines({frag_score:.2f})")
    elif speck_density > 38.0 and frag_score > 0.145 and solid_rows < 4:
        reasons.append(f"faded_speckled({speck_density:.1f})")

    triggered = len(reasons) > 0
    return triggered, ",".join(reasons) if reasons else "clean_or_crisp", bg_uneven, frag_score


def _extract_thin_horizontal_ink(gray: np.ndarray) -> np.ndarray:
    """Keep ink pixels belonging to thin horizontal strokes (height <= 4px) — excludes tall noteheads & stems."""
    ink = (gray < 190).astype(np.uint8)
    # Tall vertical elements (>= 5px tall) are removed by subtracting morphological opening with (5, 1)
    tall = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((5, 1), np.uint8))
    thin = np.clip(ink.astype(np.int16) - tall.astype(np.int16), 0, 1).astype(np.uint8)
    return thin


def _heal_staff_combs(flat: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Find every 5-line musical staff band in `flat`, fit its exact 5 equally-spaced
    parallel lines (with tilt estimation in [-1.8, +1.8] deg), and draw crisp 1.5px
    faint gray strokes ONLY into missing white gaps along those 5 exact lines.
    """
    h, w = flat.shape[:2]
    thin = _extract_thin_horizontal_ink(flat)

    # Find best global small tilt angle maximizing sharp horizontal peak energy
    best_angle = 0.0
    best_energy = -1.0
    center = (w / 2.0, h / 2.0)
    for ang in np.linspace(-1.6, 1.6, 17):
        if abs(ang) < 1e-6:
            rot = thin
        else:
            M = cv2.getRotationMatrix2D(center, float(ang), 1.0)
            rot = cv2.warpAffine(thin, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = rot.sum(axis=1).astype(np.float32)
        energy = float(np.sum(proj * proj))
        if energy > best_energy:
            best_energy = energy
            best_angle = float(ang)

    # Work in deskewed coordinates if tilted, then rotate restored staff lines back
    if abs(best_angle) > 0.05:
        M_fwd = cv2.getRotationMatrix2D(center, best_angle, 1.0)
        M_inv = cv2.getRotationMatrix2D(center, -best_angle, 1.0)
        work = cv2.warpAffine(flat, M_fwd, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
        thin_w = _extract_thin_horizontal_ink(work)
    else:
        work = flat.copy()
        thin_w = thin
        M_inv = None

    proj = thin_w.sum(axis=1).astype(np.float32)
    # Smooth 3px to merge subpixel line jitter
    proj_s = cv2.GaussianBlur(proj[:, None], (1, 3), 0.7)[:, 0]

    # Locate candidate staff clusters using an exact 5-line comb matched filter over spacing d in [6..42] px.
    # Requiring strong minimum support across all 5 lines prevents half-spacing (d/2) harmonics and
    # prevents phantom combs shifted upward into bowing marks / ledger lines!
    best_comb_score = np.zeros(h, dtype=np.float32)
    best_comb_d = np.zeros(h, dtype=np.float32)
    min_single_line = max(16.0, w * 0.020)
    for d in np.linspace(6.0, 42.0, 73):
        span = int(round(4 * d))
        if span + 4 >= h:
            break
        offsets = [int(round(k * d)) for k in range(5)]
        mid_offsets = [int(round((k + 0.5) * d)) for k in range(4)]
        max_y = h - span - 1
        line_arrs = [proj_s[o : o + max_y] for o in offsets]
        # Stack (5, max_y): check both average AND 2nd-weakest/weakest line so all 5 lines must exist
        stacked = np.stack(line_arrs, axis=0)
        sorted_lines = np.sort(stacked, axis=0)
        min_line = sorted_lines[0]
        second_min = sorted_lines[1]
        mean_line = stacked.mean(axis=0)
        neg = sum(proj_s[o : o + max_y] for o in mid_offsets) / 4.0

        # Valid 5-line staff: every single line has real horizontal ink (even faded lines keep >= 2% width),
        # and inter-line spaces have much less thin horizontal ink than the lines themselves.
        valid = (min_line >= min_single_line) & (second_min >= min_single_line * 1.4) & (min_line >= 0.18 * mean_line)
        score = np.where(valid, 0.70 * min_line + 0.65 * mean_line - 0.90 * neg, 0.0)
        better = score > best_comb_score[:max_y]
        best_comb_score[:max_y][better] = score[better]
        best_comb_d[:max_y][better] = d

    # Threshold: strong genuine 5-line comb response
    min_comb_peak = max(35.0, w * 0.045)
    healed_overlay = np.zeros((h, w), dtype=np.uint8)
    staves_healed = 0
    used_y = np.zeros(h, dtype=bool)

    while True:
        masked = np.where(used_y, -1.0, best_comb_score)
        y0 = int(np.argmax(masked))
        peak = float(masked[y0])
        if peak < min_comb_peak:
            break
        d = float(best_comb_d[y0])
        span = int(round(4 * d))
        # Determine active horizontal music extent of this staff (from overall ink, including noteheads!)
        band_ink = (work[max(0, y0 - int(d)) : min(h, y0 + span + int(d)), :] < 180).sum(axis=0)
        xs = np.where(band_ink >= 2)[0]
        if len(xs) >= int(w * 0.20):
            x_left = int(xs[0])
            x_right = int(xs[-1])
            # Refine each of the 5 individual line y-positions locally (+-2px)
            for k in range(5):
                yk = int(round(y0 + k * d))
                lo = max(0, yk - 2)
                hi = min(h, yk + 3)
                yk_best = lo + int(np.argmax(proj_s[lo:hi]))
                # Draw crisp continuous staff line into overlay
                cv2.line(healed_overlay, (x_left, yk_best), (x_right, yk_best), 175, thickness=1, lineType=cv2.LINE_AA)
                if yk_best + 1 < h and d >= 10:
                    cv2.line(healed_overlay, (x_left, yk_best + 1), (x_right, yk_best + 1), 110, thickness=1, lineType=cv2.LINE_AA)
            staves_healed += 1
        # Mask out a generous band around this staff so no overlapping phantom staff can trigger above/below it
        used_y[max(0, y0 - int(4.5 * d)) : min(h, y0 + span + int(4.5 * d))] = True

    if staves_healed == 0:
        return flat, 0

    if M_inv is not None:
        healed_overlay = cv2.warpAffine(healed_overlay, M_inv, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    # Composite ONLY into missing white/faint pixels along the exact 5 staff lines (never alters noteheads!)
    restored = np.minimum(flat, 255 - healed_overlay)
    return restored, staves_healed


def restore_faded_scan(
    img_bgr: np.ndarray,
    force: bool = False,
) -> tuple[np.ndarray, RestoreStats]:
    """
    Adaptively restore faded/broken-toner sheet-music scans using geometric 5-line comb
    reconstruction while keeping crisp high-contrast scans completely untouched.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()
    triggered, reason, bg_uneven, frag_score = analyze_scan_degradation(gray)

    if not triggered and not force:
        return img_bgr, RestoreStats(False, reason, bg_uneven, frag_score, 0, 0)

    h, w = gray.shape[:2]

    # 1. Flatten uneven scanner-lamp illumination
    k_bg = max(35, (min(h, w) // 14) | 1)
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    paper = cv2.GaussianBlur(paper, (k_bg, k_bg), 0).astype(np.float32)
    paper = np.maximum(paper, 120.0)
    flat = np.clip((gray.astype(np.float32) / paper) * 255.0, 0, 255).astype(np.uint8)

    # 2. Remove isolated 1-2px photocopy dust specks
    ink_bin = (flat < 175).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(ink_bin, connectivity=8)
    specks_removed = 0
    if n_lbl > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        tiny_ids = np.where(areas <= 2)[0] + 1
        if len(tiny_ids) > 0:
            specks_removed = int(len(tiny_ids))
            flat[np.isin(labels, tiny_ids)] = 255

    # 3. Geometric 5-line comb staff restoration (bridges 100px missing gaps with ZERO notehead smearing!)
    restored, staves_healed = _heal_staff_combs(flat)

    out_bgr = cv2.cvtColor(restored, cv2.COLOR_GRAY2BGR)
    return out_bgr, RestoreStats(True, reason, bg_uneven, frag_score, specks_removed, staves_healed)


def restore_image_file(src_path: str, dst_path: str, force: bool = False) -> RestoreStats:
    img = cv2.imread(src_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {src_path}")
    out, stats = restore_faded_scan(img, force=force)
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    cv2.imwrite(dst_path, out)
    return stats


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Adaptive 5-line comb faded-scan restorer for OMR")
    parser.add_argument("src", help="Input PNG/JPG path")
    parser.add_argument("dst", help="Output PNG path")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    stats = restore_image_file(args.src, args.dst, force=args.force)
    print(json.dumps(stats.to_dict(), indent=2))


if __name__ == "__main__":
    main()
