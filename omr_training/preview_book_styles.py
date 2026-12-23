#!/usr/bin/env python3
"""
Generate a visual showcase gallery of Note Atlas v2 across all 18 Kazakh real-book styles,
alongside real Kazakh book scans for side-by-side human inspection.

Usage:
  uvx --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless \
      python omr_training/preview_book_styles.py --out-dir omr_training/preview_v17
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import atlas_v2
import book_styles as bs


def _load_textures() -> list[np.ndarray]:
    tex_dir = os.path.join(HERE, "real_book_textures")
    out = []
    for p in sorted(glob.glob(os.path.join(tex_dir, "*.png"))):
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if im is not None and float((im < 110).mean()) <= 0.002:
            out.append(im)
    return out


def _annotate_strip(img_bgr: np.ndarray, label: str, target_w: int = 1280, target_h: int = 190) -> np.ndarray:
    """Resize strip preserving aspect ratio onto a uniform card with a crisp Kazakh title header."""
    header_h = 34
    card = np.full((target_h + header_h, target_w, 3), 248, dtype=np.uint8)
    # Fit image cleanly into (target_w - 16, target_h - 10)
    h, w = img_bgr.shape[:2]
    scale = min((target_w - 16) / max(1, w), (target_h - 10) / max(1, h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    x0 = (target_w - nw) // 2
    y0 = header_h + (target_h - nh) // 2
    card[y0:y0 + nh, x0:x0 + nw] = resized
    # Subtle card border + header bar
    cv2.rectangle(card, (0, 0), (target_w - 1, header_h - 1), (234, 236, 240), -1)
    cv2.rectangle(card, (0, 0), (target_w - 1, target_h + header_h - 1), (195, 200, 208), 1)
    # Render Cyrillic label via Pillow
    pil = Image.fromarray(cv2.cvtColor(card, cv2.COLOR_BGR2RGB))
    font = bs._load_font("serif_bold", 18)
    ImageDraw.Draw(pil).text((12, 6), label, fill=(24, 28, 36), font=font)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def build_preview(out_dir: str, seed: int = 1717) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    xml_dir = os.path.join(out_dir, "musicxml")
    clean_dir = os.path.join(out_dir, "clean")
    styled_dir = os.path.join(out_dir, "styled")
    for d in (xml_dir, clean_dir, styled_dir):
        os.makedirs(d, exist_ok=True)

    rng = random.Random(seed)
    atlas = atlas_v2.AtlasV2(rng)
    modes_cycle = (
        ["kui_idioms"] * 5
        + ["dombra_atlas"] * 4
        + ["symbol_atlas"] * 5
        + ["clefs_atlas"] * 3
        + ["dense_complex"] * 1
        # 6 new styles (#19-#24): handwriting + mobile phone photos on authentic Kazakh kui & dombra scores!
        + ["kui_idioms", "dombra_atlas", "kui_idioms", "kui_idioms", "dombra_atlas", "symbol_atlas"]
    )
    assert len(modes_cycle) == len(bs.BOOK_STYLES)

    xml_paths: list[str] = []
    mode_by_stem: dict[str, str] = {}
    for idx, (style, mode) in enumerate(zip(bs.BOOK_STYLES, modes_cycle), 1):
        root, actual_mode = atlas.system(forced_mode=mode)
        stem = f"{idx:02d}_{style}"
        xp = os.path.join(xml_dir, f"{stem}.musicxml")
        ET.ElementTree(root).write(xp, encoding="utf-8", xml_declaration=True)
        xml_paths.append(xp)
        mode_by_stem[stem] = actual_mode

    engraved = atlas_v2.render_atlas_v2(xml_paths, clean_dir, seed=seed, mscore_share=0.60, style_count=9)
    textures = _load_textures()

    # Collect clean rendered staves as a realistic ghost bank for reverse-page bleed-through
    ghost_bank = []
    for p in sorted(glob.glob(os.path.join(clean_dir, "*.png"))):
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is not None:
            ghost_bank.append(g)

    cards_part1: list[np.ndarray] = []
    cards_part2: list[np.ndarray] = []
    cards_part3: list[np.ndarray] = []
    ink_stats = []

    for idx, style in enumerate(bs.BOOK_STYLES, 1):
        stem = f"{idx:02d}_{style}"
        cp = os.path.join(clean_dir, f"{stem}.png")
        gray = cv2.imread(cp, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        s_rng = random.Random(seed + idx * 97)
        s_np = np.random.default_rng(seed + idx * 97)
        mode = mode_by_stem[stem]
        # Apply authentic Kazakh book overlays BEFORE scan/print degradation
        with_ov = bs.apply_kazakh_book_overlays(gray, s_rng, mode=mode, force_pencil=False)
        styled = bs.apply_book_style(with_ov, style, s_rng, s_np, textures=textures, ghost_bank=ghost_bank)
        out_p = os.path.join(styled_dir, f"{stem}.png")
        cv2.imwrite(out_p, styled)

        st_gray = cv2.cvtColor(styled, cv2.COLOR_BGR2GRAY)
        ink_stats.append((style, styled.shape[1], styled.shape[0], float((st_gray < 140).mean()) * 100))

        eng = engraved.get(f"{stem}.musicxml", "")
        lbl = f"{bs.STYLE_LABELS_KK[style]}  [{mode} | {eng}]"
        card = _annotate_strip(styled, lbl)
        if idx <= 9:
            cards_part1.append(card)
        elif idx <= 18:
            cards_part2.append(card)
        else:
            cards_part3.append(card)

    # Also build a Real vs Synthetic comparison sheet (3 real books + 3 matching synthetic styles!)
    real_paths = [
        ("ШЫН КІТАП: Аман бол шешем (ескі 1-бит, қазақша жазу, П/V)", os.path.join(REPO, "dombra_dataset", "images", "aman_bol_sheshem_aman_bol_kuy_sys_01.png")),
        ("ШЫН КІТАП: k1884 (жұқа баспа, такт нөмірі 32, ребро сызаты)", os.path.join(REPO, "omr_training", "noisy_student_real_r4", "images", "ns_k1884-1_s06.png")),
        ("ШЫН КІТАП: k2869 (қарындашпен жазылған 'каданс.', қиқымдар)", os.path.join(REPO, "omr_training", "noisy_student_real_r4", "images", "ns_k2869-2_s03.png")),
    ]
    comp_cards = []
    for title, rp in real_paths:
        if os.path.isfile(rp):
            im = cv2.imread(rp)
            if im is not None:
                comp_cards.append(_annotate_strip(im, title))
    # Add 3 synthetic counterparts right underneath for direct eye comparison
    for idx, st_name in ((1, "soviet_1bit_bold"), (2, "soviet_zincography_cracks"), (17, "pencil_annotated_book")):
        sp = os.path.join(styled_dir, f"{idx:02d}_{st_name}.png")
        if os.path.isfile(sp):
            im = cv2.imread(sp)
            if im is not None:
                comp_cards.append(_annotate_strip(im, f"БІЗДІҢ СИНТЕТИКА (100% дәл жауап): {bs.STYLE_LABELS_KK[st_name]}"))

    sheets = []
    for fname, cards in (
        ("gallery_styles_01_to_09.png", cards_part1),
        ("gallery_styles_10_to_18.png", cards_part2),
        ("gallery_styles_19_to_24.png", cards_part3),
        ("gallery_real_vs_synthetic.png", comp_cards),
    ):
        if cards:
            sheet = np.vstack(cards)
            sp = os.path.join(out_dir, fname)
            cv2.imwrite(sp, sheet)
            sheets.append(sp)

    for st, w, h, ink in ink_stats:
        print(f"  {st:28s} {w}x{h} ink={ink:4.1f}%")
    print("Sheets:", sheets)
    return sheets


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default=os.path.join(HERE, "preview_v17"))
    p.add_argument("--seed", type=int, default=1717)
    args = p.parse_args()
    build_preview(args.out_dir, seed=args.seed)
