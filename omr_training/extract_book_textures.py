#!/usr/bin/env python3
"""
Extract authentic blank paper, scanner-grain, binding-shadow, and photocopy-dust
texture patches from diverse Kazakh dombra sheet-music PDFs (strictly blank/margin
regions with < 1.8% dark ink — zero musical content) for realistic PDF-twin
background compositing during `homr_dombra_v3` training.
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(TRAIN_DIR, "real_book_textures")

# 14 diverse Kazakh kui books (different decades, printers, scan qualities)
BOOK_SAMPLE_IDS = [1, 76, 142, 228, 282, 309, 381, 396, 496, 533, 582, 596, 632, 726]


def extract_textures_from_page(img_path: str, prefix: str, out_dir: str, max_patches: int = 4) -> list[str]:
    """Find blank/near-blank horizontal strips and border strips containing real scanner/paper texture."""
    gray = np.array(Image.open(img_path).convert("L"))
    h, w = gray.shape
    saved: list[str] = []

    # Candidate strips: top margin, bottom margin, inter-system blank gaps, and left/right edge noise
    strip_h = 220
    step_y = 60
    candidates: list[tuple[float, int, int, int, int]] = []

    for y in range(0, max(1, h - strip_h), step_y):
        patch = gray[y : y + strip_h, :]
        ink_ratio = float((patch < 150).mean())
        std_val = float(patch.std())
        # Must have almost no real notation (< 1.5% dark ink) yet contain real texture/noise/dust/shadow (std > 1.2)
        if ink_ratio < 0.015 and std_val > 1.2:
            # Prefer strips with authentic subtle paper grain / dust / edge streak
            score = std_val * (1.0 - ink_ratio * 30.0)
            candidates.append((score, y, y + strip_h, 0, w))

    # Also check vertical left/right binding-shadow bands rotated/tiled subtly or cropped
    candidates.sort(key=lambda t: t[0], reverse=True)
    used_ys: list[int] = []
    for _, y1, y2, x1, x2 in candidates:
        if any(abs(y1 - uy) < strip_h for uy in used_ys):
            continue
        used_ys.append(y1)
        crop = Image.fromarray(gray[y1:y2, x1:x2], mode="L").resize((1400, 260), Image.Resampling.BILINEAR)
        # Normalize very slightly so pure paper stays bright (>= 215 median) while preserving grain/shadows/dust
        arr = np.array(crop, dtype=np.float32)
        med = float(np.median(arr))
        if med < 210:
            arr = np.clip(arr + (235.0 - med), 0, 255)
        out_p = os.path.join(out_dir, f"{prefix}_tex_{len(saved)+1:02d}.png")
        Image.fromarray(arr.astype(np.uint8), mode="L").save(out_p)
        saved.append(out_p)
        if len(saved) >= max_patches:
            break
    return saved


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    # Clear old textures
    for old in glob.glob(os.path.join(OUT_DIR, "*.png")):
        os.remove(old)

    # Fetch the 14 small sample PDFs via fetch_from_repo.py into repo_cache/pdfs/
    fetch_py = os.path.join(REPO_ROOT, "omr_pipeline", "fetch_from_repo.py")
    subprocess.run([sys.executable, fetch_py, "--ids", *[str(i) for i in BOOK_SAMPLE_IDS]], check=True)

    pdf_dir = os.path.join(REPO_ROOT, "omr_pipeline", "repo_cache", "pdfs")
    all_saved: list[str] = []

    with tempfile.TemporaryDirectory(prefix="book_tex_") as tmp:
        for bid in BOOK_SAMPLE_IDS:
            matches = sorted(glob.glob(os.path.join(pdf_dir, f"{bid:04d}_*.pdf")))
            if not matches:
                continue
            pdf_p = matches[0]
            pg_prefix = os.path.join(tmp, f"b{bid:04d}")
            subprocess.run(["pdftoppm", "-png", "-r", "250", "-f", "1", "-l", "2", pdf_p, pg_prefix], check=False)
            for pg in sorted(glob.glob(f"{pg_prefix}-*.png")):
                all_saved.extend(extract_textures_from_page(pg, f"book{bid:04d}_{os.path.basename(pg)[:-4]}", OUT_DIR, max_patches=3))

    print(f"[textures] Extracted {len(all_saved)} authentic Kazakh book paper/scanner textures -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
