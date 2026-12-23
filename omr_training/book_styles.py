#!/usr/bin/env python3
"""
Authentic 18-Style Kazakh Real-Book Visual Engine for `mula` (v17+).

Turns clean rendered notation into photorealistic vintage Kazakh printed books,
Soviet zincography, 1-bit archives, multi-generation photocopies, yellowed/stained
pages, reverse-page bleed-through, gutter bends, and pencil-annotated scores.

Built from quantitative & visual analysis of 181 real Kazakh PDF books and 1,300+
scanned staves in this repository. Only depends on OpenCV, NumPy, and Pillow, so it
runs identically on local macOS pack builds and Colab T4 training workers.
"""

from __future__ import annotations

import io
import os
import random
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Ordered catalog of all 24 real-book, handwriting, and mobile-photo visual styles
BOOK_STYLES: tuple[str, ...] = (
    "soviet_1bit_bold",
    "soviet_zincography_cracks",
    "soviet_thin_delicate",
    "dense_filled_ink",
    "faded_broken_lines",
    "broken_then_healed",
    "aged_yellow_paper",
    "aged_bleedthrough_ghost",
    "aged_stains_foxing",
    "book_gutter_bend",
    "xerox_gen2",
    "xerox_gen3_streaks",
    "low_dpi_fax",
    "soft_gray_flatbed",
    "overexposed_washed",
    "underexposed_dark_paper",
    "pencil_annotated_book",
    "clean_modern_engraved",
    # Handwriting family (+3)
    "handwritten_ballpoint_notebook",
    "handwritten_pencil_sketch",
    "handwritten_fountain_ink",
    # Mobile phone photo family (+3)
    "phone_photo_angled",
    "phone_photo_shadow_lamp",
    "phone_camscanner_filter",
)

# Kazakh display names for visual review gallery
STYLE_LABELS_KK: dict[str, str] = {
    "soviet_1bit_bold": "1. Қалың 1-бит кеңестік баспа",
    "soviet_zincography_cracks": "2. Цинкография (ақ сызат, тесік бояу)",
    "soviet_thin_delicate": "3. Жұқа ескі типография",
    "dense_filled_ink": "4. Бояуы жайылған тығыз баспа",
    "faded_broken_lines": "5. Бояуы өшкен, үзік бес сызық",
    "broken_then_healed": "6. Үзік + қайта сызылған сызық",
    "aged_yellow_paper": "7. Сарғайған ескі кітап қағазы",
    "aged_bleedthrough_ghost": "8. Артқы бет нотасы өтіп көрінуі",
    "aged_stains_foxing": "9. Дақ, фоксинг, бүктелген із",
    "book_gutter_bend": "10. Кітап түбінің иілуі, көлеңкесі",
    "xerox_gen2": "11. 2-буын ксерокс + шаң",
    "xerox_gen3_streaks": "12. 3-буын ксерокс + қара жолақтар",
    "low_dpi_fax": "13. Төмен DPI архив сканы",
    "soft_gray_flatbed": "14. Жұмсақ сұр сканер + текстура",
    "overexposed_washed": "15. Жарығы тым көп (сұр) скан",
    "underexposed_dark_paper": "16. Қараңғы ескі сұр-қоңыр қағаз",
    "pencil_annotated_book": "17. Қарындаш жазуы бар кітап",
    "clean_modern_engraved": "18. Таза заманауи PDF",
    "handwritten_ballpoint_notebook": "19. Қолжазба: көк-қара қалам, дәптер",
    "handwritten_pencil_sketch": "20. Қолжазба: қарындаш, нота парағы",
    "handwritten_fountain_ink": "21. Қолжазба: ескі сия қаламұш",
    "phone_photo_angled": "22. Телефон фотосы: қисық бұрыш",
    "phone_photo_shadow_lamp": "23. Телефон фотосы: шам және қол көлеңкесі",
    "phone_camscanner_filter": "24. Телефон фотосы: CamScanner сүзгісі",
}

# Default sampling weights calibrated toward real Kazakh books + handwriting + mobile photos (sums to 1.00)
STYLE_WEIGHTS_DEFAULT: dict[str, float] = {
    "soviet_1bit_bold": 0.08,
    "soviet_zincography_cracks": 0.07,
    "soviet_thin_delicate": 0.05,
    "dense_filled_ink": 0.07,
    "faded_broken_lines": 0.07,
    "broken_then_healed": 0.05,
    "aged_yellow_paper": 0.05,
    "aged_bleedthrough_ghost": 0.05,
    "aged_stains_foxing": 0.05,
    "book_gutter_bend": 0.05,
    "xerox_gen2": 0.05,
    "xerox_gen3_streaks": 0.04,
    "low_dpi_fax": 0.03,
    "soft_gray_flatbed": 0.03,
    "overexposed_washed": 0.02,
    "underexposed_dark_paper": 0.02,
    "pencil_annotated_book": 0.02,
    "clean_modern_engraved": 0.02,
    "handwritten_ballpoint_notebook": 0.04,
    "handwritten_pencil_sketch": 0.03,
    "handwritten_fountain_ink": 0.03,
    "phone_photo_angled": 0.03,
    "phone_photo_shadow_lamp": 0.03,
    "phone_camscanner_filter": 0.02,
}

# Authentic Kazakh & Russian Cyrillic text found on real Kazakh dombra books
TEMPO_HEADERS = [
    "Орташа екпінде, сөйлете",
    "Жай, әндете",
    "Шапшаң, шалқыта",
    "Орташа, ширақ",
    "Жүрдек",
    "Жылдам",
    "Асықпай, толғана",
    "Екпіндете",
    "Салмақты, баяу",
    "Ойнақы, жеңіл",
    "Қоңыр сазбен",
    "Еркін, әуезді",
    "Легко, игриво",
    "ОРТАША. УМЕРЕННО",
    "Орташа",
    "Шапшаңдата",
    "Бірқалыпты",
]

PERFORMER_HEADERS = [
    "Орындаушы Оқап Қабиғожин",
    "Орындаушы Ғинолла Бісмағұлов",
    "Ор. Тымат Мерғалиев",
    "Ор. Жүнісбай Стамбаев",
    "Исполнитель Рыспай Габдиев",
    "Құрманғазы",
    "Дәулеткерей",
    "Дина Нұрпейісова",
    "Тәттімбет",
    "Асанқайғы",
    "Қазанғап",
    "Халық күйі",
    "Абай",
]

PENCIL_NOTES = [
    "каданс.",
    "ақырын",
    "қайталау",
    "соңы",
    "жылдам",
    "күшейтіп",
    "баяу",
    "тоқтап",
    "2 рет",
    "акцент",
]

_FONT_CANDIDATES: dict[str, list[str]] = {
    "serif_bold": [
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
        "/System/Library/Fonts/Supplemental/PTSerif.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
    ],
    "serif_italic": [
        "/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold Italic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf",
    ],
    "serif_regular": [
        "/System/Library/Fonts/Supplemental/Georgia.ttf",
        "/System/Library/Fonts/Supplemental/PTSerif.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    ],
    "handwritten": [
        "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
        "/System/Library/Fonts/Supplemental/Brush Script.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf",
    ],
}


@lru_cache(maxsize=64)
def _load_font(kind: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(10, int(size))
    for path in _FONT_CANDIDATES.get(kind, ()):
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Staff geometry & note-column detection
# ---------------------------------------------------------------------------

def detect_staff_geometry(gray: np.ndarray) -> tuple[int, int, float, int, int, np.ndarray]:
    """
    Locate the 5 horizontal staff lines on a clean rendered staff image.
    Returns (top_y, bot_y, unit, x0, x1, line_mask_u8).
    """
    h, w = gray.shape[:2]
    ink = gray < 165
    cols = np.where(ink.any(0))[0]
    mask = np.zeros((h, w), dtype=np.uint8)
    if len(cols) < 40:
        unit = max(8.0, h * 0.08)
        top_y = int(h * 0.35)
        bot_y = int(top_y + 4 * unit)
        return top_y, bot_y, unit, int(w * 0.04), int(w * 0.96), mask

    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    row_cov = ink[:, x0:x1].mean(1)
    staff_rows = np.where(row_cov > 0.52)[0]
    if len(staff_rows) < 5:
        staff_rows = np.where(row_cov > 0.35)[0]
    if len(staff_rows) >= 5:
        top_y, bot_y = int(staff_rows[0]), int(staff_rows[-1])
        mask[staff_rows, x0:x1] = 255
        unit = max(6.0, (bot_y - top_y) / 4.0)
    else:
        unit = max(8.0, h * 0.08)
        top_y = int(h * 0.35)
        bot_y = int(top_y + 4 * unit)
    return top_y, bot_y, unit, x0, x1, mask


def _find_note_columns(gray: np.ndarray, top_y: int, bot_y: int, unit: float, x0: int, x1: int) -> list[int]:
    """
    Detect approximate x-positions of noteheads/beats along the staff (skipping clef/key/time)
    so П/V bowing marks and fingerings align directly above real notes, just like real books.
    """
    h, w = gray.shape[:2]
    # Look inside the staff + 1.5 spaces above/below, erasing horizontal staff lines first
    y_a = max(0, int(top_y - 1.5 * unit))
    y_b = min(h, int(bot_y + 1.5 * unit))
    ink = (gray < 150).astype(np.uint8)
    # Remove horizontal staff lines via vertical opening (keeps noteheads & stems!)
    v_open = cv2.morphologyEx(ink[y_a:y_b, :], cv2.MORPH_OPEN, np.ones((max(3, int(round(unit * 0.35))), 1), np.uint8))
    # Skip left clef + key + time signature (~7..11 staff spaces from x0)
    start_x = min(w - 1, int(x0 + 8.5 * unit))
    end_x = max(start_x + 1, int(x1 - 1.5 * unit))
    if end_x <= start_x:
        return []
    col_mass = v_open[:, start_x:end_x].sum(0).astype(np.float32)
    # Smooth slightly and find local peaks separated by at least ~1.8 * unit
    k = max(3, int(round(unit * 0.8)) | 1)
    smooth = cv2.GaussianBlur(col_mass[None, :], (k, 1), 0)[0]
    thr = max(2.0, float(np.percentile(smooth[smooth > 0], 35)) if np.any(smooth > 0) else 2.0)
    min_sep = max(12, int(round(unit * 1.9)))
    peaks: list[int] = []
    i = 1
    while i < len(smooth) - 1:
        if smooth[i] >= thr and smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            if not peaks or (i - peaks[-1]) >= min_sep:
                peaks.append(i)
            elif smooth[i] > smooth[peaks[-1]]:
                peaks[-1] = i
        i += 1
    return [start_x + p for p in peaks]


# ---------------------------------------------------------------------------
# Stage 1: Authentic Kazakh Book Overlays (applied BEFORE optical degradation)
# ---------------------------------------------------------------------------

def apply_kazakh_book_overlays(
    gray: np.ndarray,
    rng: random.Random,
    mode: str = "dombra_atlas",
    force_pencil: bool = False,
) -> np.ndarray:
    """
    Draw authentic Kazakh printed-book annotations cleanly onto a rendered staff image
    BEFORE scan/print degradation so ink & paper physics affects them identically to notes:
      - Beat-aligned bold П / V bowing row
      - Italic measure number above treble/bass clef (7, 13, 19, 32...)
      - Kazakh/Russian Cyrillic tempo & performer headers
      - Serif fingering digits (1-4) & Roman string numerals (I, II)
      - Hairpin crescendo/diminuendo wedges below staff
      - Clipped neighbor-line slivers at top/bottom edge
      - Optional handwritten Cyrillic pencil mark (каданс., ақырын...)
    """
    h, w = gray.shape[:2]
    top_y, bot_y, unit, x0, x1, _ = detect_staff_geometry(gray)
    note_xs = _find_note_columns(gray, top_y, bot_y, unit, x0, x1)

    # Ensure enough top headroom if we plan to add Cyrillic header + П/V
    is_dombra = mode in ("dombra_atlas", "dense_complex", "kui_idioms")
    want_header = rng.random() < (0.36 if is_dombra else 0.20)
    want_bowing = is_dombra and rng.random() < 0.58 and len(note_xs) >= 3
    want_barnum = (not want_header) and rng.random() < 0.45
    want_finger = rng.random() < (0.24 if is_dombra else 0.14) and len(note_xs) >= 3
    want_hairpin = rng.random() < 0.22
    want_roman = is_dombra and rng.random() < 0.16
    want_clipped = rng.random() < 0.22
    want_pencil = force_pencil or rng.random() < 0.06

    # Expand canvas slightly upward only if header + bowing genuinely need extra room
    extra_top = 0
    if (want_header or want_pencil) and top_y < int(3.8 * unit):
        extra_top = int(3.8 * unit) - top_y
    if want_bowing and top_y + extra_top < int(2.9 * unit):
        extra_top = max(extra_top, int(2.9 * unit) - top_y)
    if extra_top > 0:
        gray = cv2.copyMakeBorder(gray, extra_top, 0, 0, 0, cv2.BORDER_CONSTANT, value=255)
        top_y += extra_top
        bot_y += extra_top
        h = gray.shape[0]

    arr = gray.copy()
    pil = Image.fromarray(arr, mode="L")
    draw = ImageDraw.Draw(pil)

    def _box_clear(xa: int, ya: int, xb: int, yb: int, max_ink: float = 0.002) -> bool:
        xa, ya = max(0, xa), max(0, ya)
        xb, yb = min(w, xb), min(h, yb)
        if xb <= xa or yb <= ya:
            return False
        return float((arr[ya:yb, xa:xb] < 185).mean()) <= max_ink

    # 1. Beat-aligned bold П / V bowing row (clean horizontal row just like Aman Bol / Qosalqa / Balbyrauyn!)
    bowing_top_y = top_y
    if want_bowing:
        sz = max(10, min(15, int(round(unit * rng.uniform(0.82, 1.08)))))
        lw = max(2, min(3, int(round(unit * rng.uniform(0.14, 0.21)))))
        if rng.random() < 0.55:
            span = note_xs[: rng.randint(4, min(len(note_xs), 14))]
        else:
            span = note_xs
        local_tops = []
        for nx in span:
            col = arr[:top_y, max(0, nx - sz):min(w, nx + sz)]
            ys = np.where((col < 175).any(1))[0]
            local_tops.append(int(ys[0]) if len(ys) else top_y)
        min_safe_y = max(12, int(0.9 * unit))
        close_mode = rng.random() < 0.42
        gap_unit = rng.uniform(0.18, 0.30) if close_mode else 0.45
        row_y = max(min_safe_y, min(top_y - int((1.15 if close_mode else 1.6) * unit), int(np.percentile(local_tops, 20)) - sz - max(3, int(gap_unit * unit))))
        kaz_let_font = _load_font("serif_bold", max(10, min(14, int(round(unit * 0.92)))))
        for idx, nx in enumerate(span):
            if rng.random() < 0.14:
                continue
            col = arr[:top_y, max(0, nx - sz // 2 - 2):min(w, nx + sz // 2 + 3)]
            ys = np.where((col < 175).any(1))[0]
            local_y = int(ys[0]) if len(ys) else top_y
            sy = min(row_y, local_y - sz - max(2 if close_mode else 5, int((0.18 if close_mode else 0.35) * unit)))
            if sy < min_safe_y:
                continue
            x_left = nx - sz // 2
            if not _box_clear(x_left - 2, sy - 2, x_left + sz + 2, sy + sz + 2, max_ink=0.002 if close_mode else 0.001):
                continue
            mark = "down" if (idx % 2 == 0 if rng.random() < 0.7 else rng.random() < 0.55) else "up"
            ink_val = rng.randint(5, 25)
            if mark == "down":
                top_w = max(lw + 1, int(round(lw * 1.65)))
                draw.line([(x_left, sy), (x_left + sz, sy)], fill=ink_val, width=top_w)
                draw.line([(x_left, sy), (x_left, sy + sz)], fill=ink_val, width=lw)
                draw.line([(x_left + sz, sy), (x_left + sz, sy + sz)], fill=ink_val, width=lw)
            else:
                mid_x = x_left + sz // 2
                draw.line([(x_left, sy), (mid_x, sy + sz)], fill=ink_val, width=lw)
                draw.line([(x_left + sz, sy), (mid_x, sy + sz)], fill=ink_val, width=lw)
            # Occasionally add Kazakh dombra technique letters ("б", "с") right next to П/V (like Alym Sazy / Zhanabergen)
            if close_mode and rng.random() < 0.18:
                let = rng.choice(["б", "с"])
                lx = x_left + sz + 2
                if lx + 12 < w and _box_clear(lx, sy - 2, lx + 11, sy + sz + 2, max_ink=0.002):
                    draw.text((lx, sy - 1), let, fill=ink_val, font=kaz_let_font)
            bowing_top_y = min(bowing_top_y, sy)
        arr = np.array(pil)

    # 2. Italic measure number right above clef (7, 13, 19, 25, 32...)
    if want_barnum:
        fsize = max(13, min(20, int(round(unit * rng.uniform(1.05, 1.40)))))
        font = _load_font("serif_italic", fsize)
        num_txt = str(rng.randint(4, 148))
        bb = font.getbbox(num_txt)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = max(8, int(x0 + rng.uniform(-0.1, 0.7) * unit))
        ty = max(6, int(top_y - th - rng.uniform(1.1, 2.0) * unit))
        if _box_clear(tx - 3, ty - 2, tx + tw + 4, ty + th + 4, max_ink=0.001):
            draw.text((tx, ty), num_txt, fill=rng.randint(10, 35), font=font)
            arr = np.array(pil)

    # 3. Kazakh / Russian Cyrillic tempo & performer headers (strictly ABOVE any bowing or stems!)
    if want_header:
        fsize = max(15, min(22, int(round(unit * rng.uniform(1.20, 1.60)))))
        font_kind = rng.choice(["serif_bold", "serif_bold", "serif_regular"])
        font = _load_font(font_kind, fsize)
        txt = rng.choice(TEMPO_HEADERS)
        bb = font.getbbox(txt)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = max(14, int(x0 + rng.uniform(1.2, 4.0) * unit))
        if tx + tw < w - 20:
            # Find highest existing ink across the text's exact horizontal span
            span_ink = np.where((arr[:top_y, max(0, tx - 4):min(w, tx + tw + 4)] < 185).any(1))[0]
            span_top = int(span_ink[0]) if len(span_ink) else top_y
            ty = span_top - th - max(6, int(0.45 * unit))
            if ty < 4:
                # Expand top canvas cleanly so header NEVER collides with П/V or gets cut off
                pad_up = (6 - ty)
                arr = cv2.copyMakeBorder(arr, pad_up, 0, 0, 0, cv2.BORDER_CONSTANT, value=255)
                pil = Image.fromarray(arr, mode="L")
                draw = ImageDraw.Draw(pil)
                top_y += pad_up
                bot_y += pad_up
                bowing_top_y += pad_up
                h = arr.shape[0]
                ty = 6
            if _box_clear(tx - 3, ty - 2, tx + tw + 4, ty + th + 4, max_ink=0.001):
                draw.text((tx, ty), txt, fill=rng.randint(5, 30), font=font)
                arr = np.array(pil)
            # Optional right-aligned performer / composer (occasionally slightly top-clipped like Aman Bol!)
            if rng.random() < 0.45:
                p_txt = rng.choice(PERFORMER_HEADERS)
                p_font = _load_font(rng.choice(["serif_bold", "serif_regular"]), max(13, min(20, int(fsize * rng.uniform(0.85, 1.0)))))
                pbb = p_font.getbbox(p_txt)
                ptw, pth = pbb[2] - pbb[0], pbb[3] - pbb[1]
                px = max(tx + tw + 24, w - ptw - rng.randint(16, 48))
                py = -rng.randint(2, max(3, pth // 3)) if rng.random() < 0.45 else max(2, ty - rng.randint(0, 4))
                if px + ptw < w - 4 and _box_clear(px - 2, max(0, py), px + ptw + 3, max(1, py + pth + 3), max_ink=0.001):
                    draw.text((px, py), p_txt, fill=rng.randint(5, 30), font=p_font)
                    arr = np.array(pil)

    # 4. Authentic serif fingering digits (1, 2, 3, 4)
    if want_finger:
        fsize = max(11, min(15, int(round(unit * rng.uniform(0.80, 1.05)))))
        font = _load_font("serif_regular", fsize)
        for nx in rng.sample(note_xs, min(len(note_xs), rng.randint(2, 6))):
            digit = rng.choice(["1", "2", "3", "4"])
            bb = font.getbbox(digit)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            col = arr[:top_y, max(0, nx - tw):min(w, nx + tw)]
            ys = np.where((col < 175).any(1))[0]
            local_y = int(ys[0]) if len(ys) else top_y
            fy = local_y - th - max(4, int(0.30 * unit))
            fx = nx - tw // 2
            if fy >= 6 and _box_clear(fx - 3, fy - 2, fx + tw + 3, fy + th + 3, max_ink=0.001):
                draw.text((fx, fy), digit, fill=rng.randint(10, 35), font=font)
        arr = np.array(pil)

    # 5. Roman numeral string indicators below staff (I, II)
    if want_roman and bot_y + int(2.2 * unit) < h:
        fsize = max(11, min(15, int(round(unit * rng.uniform(0.85, 1.05)))))
        font = _load_font("serif_regular", fsize)
        for _ in range(rng.randint(1, 3)):
            rx = rng.randint(int(w * 0.15), int(w * 0.88))
            ry = min(h - fsize - 4, int(bot_y + rng.uniform(1.6, 2.8) * unit))
            lbl = rng.choice(["I", "II"])
            bb = font.getbbox(lbl)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            if _box_clear(rx - 3, ry - 2, rx + tw + 4, ry + th + 3, max_ink=0.001):
                draw.text((rx, ry), lbl, fill=rng.randint(15, 45), font=font)
        arr = np.array(pil)

    # 6. Hairpin crescendo/diminuendo wedge below staff
    if want_hairpin and bot_y + int(2.2 * unit) < h:
        hy = min(h - 10, int(bot_y + rng.uniform(1.8, 3.0) * unit))
        hx1 = int(w * rng.uniform(0.14, 0.52))
        hx2 = min(w - 24, hx1 + int(w * rng.uniform(0.16, 0.34)))
        spread = max(3, min(7, int(round(unit * rng.uniform(0.30, 0.46)))))
        if _box_clear(hx1, hy - spread - 2, hx2, hy + spread + 2, max_ink=0.002):
            lw = max(1, min(2, int(round(unit * 0.12))))
            c = rng.randint(10, 35)
            if rng.random() < 0.5:
                draw.line([(hx1, hy), (hx2, hy - spread)], fill=c, width=lw)
                draw.line([(hx1, hy), (hx2, hy + spread)], fill=c, width=lw)
            else:
                draw.line([(hx1, hy - spread), (hx2, hy)], fill=c, width=lw)
                draw.line([(hx1, hy + spread), (hx2, hy)], fill=c, width=lw)
            arr = np.array(pil)

    # 7. Handwritten graphite Cyrillic pencil annotation (like k2869 "каданс.")
    if want_pencil:
        arr = _draw_pencil_mark(arr, rng, top_y, unit)
        pil = Image.fromarray(arr, mode="L")
        draw = ImageDraw.Draw(pil)

    # 8. Clipped neighbor-line slivers right at top or bottom crop edge (matching dense books 1059 / 3259 / k2869)
    if want_clipped:
        edge = rng.choice(["top", "bottom"])
        sliver_h = rng.randint(3, 6)
        y_pos = 0 if edge == "top" else h - sliver_h
        if _box_clear(int(w * 0.12), max(0, y_pos - 6), int(w * 0.88), min(h, y_pos + sliver_h + 6), max_ink=0.001):
            for _ in range(rng.randint(2, 6)):
                cx = rng.randint(int(w * 0.10), int(w * 0.90))
                cw = rng.randint(6, 26)
                draw.rectangle([cx, y_pos, min(w - 1, cx + cw), min(h - 1, y_pos + rng.randint(2, sliver_h))],
                               fill=rng.randint(15, 70))
            arr = np.array(pil)

    return arr


def _draw_pencil_mark(arr: np.ndarray, rng: random.Random, top_y: int, unit: float) -> np.ndarray:
    """Draw a single authentic handwritten graphite Cyrillic note above the staff without colliding with ink."""
    h, w = arr.shape[:2]
    fsize = max(16, min(24, int(round(unit * rng.uniform(1.35, 1.85)))))
    font = _load_font("handwritten", fsize)
    txt = rng.choice(PENCIL_NOTES)
    bb = font.getbbox(txt)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad = 8
    patch = Image.new("L", (tw + 2 * pad, th + 2 * pad), 255)
    ImageDraw.Draw(patch).text((pad - bb[0], pad - bb[1]), txt, fill=rng.randint(35, 85), font=font)
    patch = patch.rotate(rng.uniform(-7.0, 7.0), resample=Image.Resampling.BICUBIC, fillcolor=255)
    p_arr = np.array(patch)
    for _ in range(8):
        px = rng.randint(int(w * 0.16), max(int(w * 0.18), int(w * 0.82) - patch.width))
        span_ink = np.where((arr[:top_y, px:min(w, px + patch.width)] < 185).any(1))[0]
        span_top = int(span_ink[0]) if len(span_ink) else top_y
        py = span_top - patch.height - 2
        if py >= 2 and px + patch.width < w:
            region = arr[py:py + patch.height, px:px + patch.width]
            if float((region < 185).mean()) <= 0.005:
                out = arr.copy()
                out[py:py + patch.height, px:px + patch.width] = np.minimum(region, p_arr)
                return out
    return arr


# ---------------------------------------------------------------------------
# Low-level physical print, paper, optical & scanner primitives
# ---------------------------------------------------------------------------

def _smooth_field(rng_np: np.random.Generator, shape: tuple[int, int], cell: int) -> np.ndarray:
    """Smooth random field in [0, 1] with spatial scale ~`cell` pixels."""
    h, w = shape
    small = rng_np.random((max(2, h // cell + 2), max(2, w // cell + 2)), dtype=np.float32)
    f = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    span = float(f.max() - f.min())
    return np.clip((f - f.min()) / (span + 1e-6), 0.0, 1.0)


def _micro_ink_wobble(gray: np.ndarray, rng: random.Random, rng_np: np.random.Generator, amp: float = 0.55) -> np.ndarray:
    """Subtle sub-pixel contour roughness simulating vintage metal-type / zincography edges."""
    h, w = gray.shape[:2]
    gh, gw = max(4, h // 10), max(8, w // 10)
    dx = cv2.resize(rng_np.normal(0.0, amp, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(rng_np.normal(0.0, amp, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(gray, (x + dx).astype(np.float32), (y + dy).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def _beam_cracks_and_ink_pits(gray: np.ndarray, rng: random.Random, rng_np: np.random.Generator, unit: float) -> np.ndarray:
    """
    Authentic Soviet metal-plate defects seen directly in k1884, k2869, 0229_14:
      - 1-2px vertical white hairline cracks slicing through thick horizontal beams
      - Tiny white micro-pits inside solid black noteheads/beams (incomplete ink transfer)
    """
    out = gray.copy()
    h, w = out.shape[:2]
    dark = out < 120
    # Find thick dark patches (beams / noteheads) via 2D erosion
    thick = cv2.erode(dark.astype(np.uint8), np.ones((max(3, int(round(unit * 0.30))), max(3, int(round(unit * 0.30)))), np.uint8)) > 0
    # 1. Micro white pits inside solid ink (incomplete ink transfer)
    pits = thick & (rng_np.random((h, w)) < rng.uniform(0.008, 0.025))
    out[pits] = np.clip(out[pits].astype(np.int32) + rng.randint(150, 235), 0, 255).astype(np.uint8)

    # 2. Vertical 1-2px hairline plate cracks slicing through thick black beams
    beam_mask = cv2.erode(dark.astype(np.uint8), np.ones((max(3, int(round(unit * 0.25))), max(10, int(round(unit * 1.4)))), np.uint8))
    ys, xs = np.where(beam_mask > 0)
    if len(xs) > 10:
        n_cracks = rng.randint(2, 7)
        for _ in range(n_cracks):
            idx = rng.randrange(len(xs))
            cx, cy = int(xs[idx]), int(ys[idx])
            crack_w = rng.choice([1, 1, 2])
            crack_h = max(4, int(round(unit * rng.uniform(0.6, 1.3))))
            y0, y1 = max(0, cy - crack_h // 2), min(h, cy + crack_h // 2)
            out[y0:y1, cx:min(w, cx + crack_w)] = rng.randint(220, 255)
    return out


def sanitize_paper_texture(tex: np.ndarray) -> np.ndarray:
    """
    Strip stray dark notation/text remnants (e.g. clipped V/П or titles) from extracted real
    book background strips while preserving genuine paper grain, shadows, and fiber tone.
    """
    g = tex.copy() if tex.ndim == 2 else cv2.cvtColor(tex, cv2.COLOR_BGR2GRAY)
    bg = int(np.percentile(g, 82))
    bad = cv2.dilate((g < 175).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if bad.any():
        g[bad] = bg
        g = cv2.GaussianBlur(g, (3, 3), 0.7)
    return g


def _apply_paper_texture(gray: np.ndarray, rng: random.Random, textures: list[np.ndarray] | None,
                         prob: float = 0.65, alpha_range: tuple[float, float] = (0.45, 0.95)) -> np.ndarray:
    if not textures or rng.random() > prob:
        return gray
    h, w = gray.shape[:2]
    tex = sanitize_paper_texture(rng.choice(textures))
    tex_r = cv2.resize(tex, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        tex_r = np.flip(tex_r, axis=1)
    alpha = rng.uniform(*alpha_range)
    blend = (255.0 * (1.0 - alpha) + tex_r.astype(np.float32) * alpha) / 255.0
    return np.clip(gray.astype(np.float32) * blend, 0, 255).astype(np.uint8)


def _aged_paper_field(shape: tuple[int, int], rng: random.Random, rng_np: np.random.Generator,
                      stains: int = 0, fold: bool = False, scratches: int = 0) -> np.ndarray:
    """
    Physical aged book paper darkness field in [0, 1] (ported & adapted from age_pages.py):
    mottling, horizontal/vertical paper fibers, tea/water stains with dark rims, foxing dots,
    horizontal fold crease, and fine scratches.
    """
    h, w = shape
    d = (
        rng.uniform(0.05, 0.13)
        + rng.uniform(0.03, 0.08) * _smooth_field(rng_np, shape, max(60, w // 3))
        + rng.uniform(0.02, 0.06) * _smooth_field(rng_np, shape, 64)
        + rng.uniform(0.01, 0.04) * _smooth_field(rng_np, shape, 12)
    )
    # Paper fibers
    fib = cv2.GaussianBlur(rng_np.standard_normal(shape).astype(np.float32), (0, 0), sigmaX=5.0, sigmaY=0.8)
    fib += cv2.GaussianBlur(rng_np.standard_normal(shape).astype(np.float32), (0, 0), sigmaX=0.8, sigmaY=5.0)
    d += fib * rng.uniform(0.04, 0.09)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Organic stains with darker drying ring
    for _ in range(stains):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(28, max(50, int(h * 0.75)))
        dist = np.hypot(xx - cx, (yy - cy) * rng.uniform(0.7, 1.4)) / r
        d += rng.uniform(0.04, 0.11) * np.exp(-dist ** 4) + rng.uniform(0.02, 0.07) * np.exp(-((dist - 1.0) * 8.0) ** 2)
    # Foxing dots
    for _ in range(stains * 6):
        c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        cv2.circle(d, c, int(rng.uniform(1, 5)), float(rng.uniform(0.16, 0.34)), -1, cv2.LINE_AA)
    # Fold crease
    if fold:
        fy = int(h * rng.uniform(0.25, 0.75))
        d += rng.uniform(0.07, 0.15) * np.exp(-np.abs(yy - fy - 4.0 * np.sin(xx / 280.0)) / 2.2)
    # Fine scratches
    for _ in range(scratches):
        sx, sy = rng.uniform(0, w), rng.uniform(0, h)
        pts = [(sx, sy)]
        ang = rng.uniform(0, np.pi)
        for _ in range(rng.randint(3, 10)):
            ang += rng.uniform(-0.45, 0.45)
            sx += np.cos(ang) * 10
            sy += np.sin(ang) * 10
            pts.append((sx, sy))
        cv2.polylines(d, [np.int32(pts)], False, float(rng.uniform(0.28, 0.65)), 1, cv2.LINE_AA)

    # Subtle darker edge / spine vignette
    edge = np.minimum(xx, w - xx)
    d += rng.uniform(0.04, 0.14) * np.exp(-edge / 65.0)
    return np.clip(cv2.GaussianBlur(d, (0, 0), 0.7), 0.0, 0.75)


def _jpeg_roundtrip(img_bgr: np.ndarray, quality: int) -> np.ndarray:
    ok, enc = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return img_bgr
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return dec if dec is not None else img_bgr


def _add_margin_streak(img: np.ndarray, rng: random.Random, heavy: bool = False) -> np.ndarray:
    """Vertical black photocopy / binding border on extreme left or right margin (like 2571_01, 2350_01)."""
    out = img.copy()
    h, w = out.shape[:2]
    side_left = rng.random() < 0.75
    bw = rng.randint(4, 14) if heavy else rng.randint(2, 6)
    x = rng.randint(0, 14) if side_left else max(0, w - rng.randint(4, 18) - bw)
    y0 = rng.randint(0, h // 5)
    y1 = rng.randint(int(h * 0.75), h)
    val = rng.randint(0, 35)
    if out.ndim == 2:
        out[y0:y1, x:min(w, x + bw)] = np.minimum(out[y0:y1, x:min(w, x + bw)], val)
    else:
        out[y0:y1, x:min(w, x + bw)] = np.minimum(out[y0:y1, x:min(w, x + bw)], val)
    return out


def _bend_gutter(gray: np.ndarray, rng: random.Random, strength: float = 1.0) -> np.ndarray:
    """Open-book gutter bend, horizontal squeeze, subtle keystone, and dark binding shadow."""
    h, w = gray.shape[:2]
    side = rng.choice([-1, 1])
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    u = x / max(1, w) if side < 0 else 1.0 - x / max(1, w)
    reach = rng.uniform(0.08, 0.22)
    curve = np.exp(-u / reach)
    lift = strength * h * rng.uniform(0.04, 0.11) * rng.choice([-1, 1])
    wave = strength * h * rng.uniform(0.008, 0.022) * np.sin(2 * np.pi * (x / w * rng.uniform(0.6, 1.5) + rng.random()))
    dy = lift * curve + wave
    squeeze = strength * w * rng.uniform(0.015, 0.042) * curve * (1 if side < 0 else -1)
    lean = np.tan(np.deg2rad(rng.uniform(-3.5, 3.5) * strength)) * (y - h / 2.0)
    out = cv2.remap(gray, (x - squeeze + lean).astype(np.float32), (y + dy).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    shade = 1.0 - strength * rng.uniform(0.18, 0.48) * np.exp(-u / rng.uniform(0.04, 0.10))
    return np.clip(out.astype(np.float32) * shade, 0, 255).astype(np.uint8)


def _compose_ghost(gray: np.ndarray, rng: random.Random, ghost_bank: list[np.ndarray] | None) -> np.ndarray:
    """Create faint mirrored reverse-page bleed-through darkness field in [0, 1]."""
    h, w = gray.shape[:2]
    if ghost_bank:
        src = rng.choice(ghost_bank)
        src = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
    else:
        # Fallback: horizontally mirror & shift the current staff vertically so reverse notes show through!
        src = np.flip(gray, axis=1)
        shift_y = rng.choice([-1, 1]) * rng.randint(max(8, h // 9), max(12, h // 4))
        shift_x = rng.randint(-w // 8, w // 8)
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        src = cv2.warpAffine(src, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    dark = 1.0 - src.astype(np.float32) / 255.0
    return cv2.GaussianBlur(dark, (0, 0), rng.uniform(1.6, 3.2)) * rng.uniform(0.10, 0.22)


# ---------------------------------------------------------------------------
# Stage 2: The 18 Authentic Kazakh Book & Scan Visual Styles
# ---------------------------------------------------------------------------

def _handwritten_elastic_warp(gray: np.ndarray, rng: random.Random, rng_np: np.random.Generator,
                              strength: float = 1.0) -> np.ndarray:
    """
    Organic hand-drawn distortion: gentle hand-slant (shear), multi-scale elastic stroke
    wobble (making straight beams, stems, and 5 staff lines subtly hand-drawn and uneven),
    and slight non-uniform vertical rhythm across the staff.
    """
    h, w = gray.shape[:2]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    # Subtle natural handwriting italic slant (-5..+6 deg)
    slant = np.tan(np.deg2rad(rng.uniform(-5.5, 6.5) * strength)) * (y - h / 2.0)
    # Slow wave along the staff (hand-drawn staff lines never stay laser-straight)
    slow_dy = strength * rng.uniform(1.2, 2.8) * np.sin(2 * np.pi * (x / w * rng.uniform(1.0, 2.6) + rng.random()))
    # Medium elastic displacement (each note/stem tilts & shifts slightly organically)
    gh_m, gw_m = max(4, h // 22), max(10, w // 32)
    dx_m = cv2.resize(rng_np.normal(0.0, 1.5 * strength, (gh_m, gw_m)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    dy_m = cv2.resize(rng_np.normal(0.0, 1.1 * strength, (gh_m, gw_m)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    # Fine pen-tremor jitter
    gh_f, gw_f = max(8, h // 7), max(16, w // 9)
    dx_f = cv2.resize(rng_np.normal(0.0, 0.55 * strength, (gh_f, gw_f)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    dy_f = cv2.resize(rng_np.normal(0.0, 0.45 * strength, (gh_f, gw_f)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    mx = (x + slant + dx_m + dx_f).astype(np.float32)
    my = (y + slow_dy + dy_m + dy_f).astype(np.float32)
    return cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def _perspective_phone_warp(img: np.ndarray, rng: random.Random, bg: tuple[int, int, int] | int = 235) -> np.ndarray:
    """Realistic angled smartphone camera keystone / trapezoid perspective warp."""
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    # Camera pitched slightly up/down or rolled left/right -> realistic trapezoid without clipping notes
    dx_t = w * rng.uniform(0.008, 0.028)
    dx_b = w * rng.uniform(0.008, 0.028)
    dy_l = h * rng.uniform(0.02, 0.09)
    dy_r = h * rng.uniform(0.02, 0.09)
    if rng.random() < 0.5:
        dst = np.float32([[dx_t, dy_l], [w - 1 - dx_t, 0], [w - 1, h - 1 - dy_r], [0, h - 1]])
    else:
        dst = np.float32([[0, 0], [w - 1 - dx_t, dy_r], [w - 1, h - 1], [dx_b, h - 1 - dy_l]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)


def _notebook_background(shape: tuple[int, int], rng: random.Random, rng_np: np.random.Generator,
                         grid: bool = False) -> np.ndarray:
    """Warm manuscript / school notebook paper in BGR with optional faint graph/ruled grid."""
    h, w = shape
    pap = _aged_paper_field(shape, rng, rng_np, stains=rng.randint(0, 1), fold=False, scratches=0) * 0.45
    paper_bgr = np.array([rng.uniform(222, 242), rng.uniform(234, 248), rng.uniform(240, 252)], np.float32)
    bg = np.clip(paper_bgr * (1.0 - pap[..., None]), 180, 255).astype(np.uint8)
    if grid:
        step = rng.randint(18, 28)
        line_c = (rng.randint(205, 224), rng.randint(196, 216), rng.randint(190, 212))  # faint blue-gray notebook grid
        for y in range(rng.randint(0, step), h, step):
            cv2.line(bg, (0, y), (w, y), line_c, 1)
        if rng.random() < 0.65:
            for x in range(rng.randint(0, step), w, step):
                cv2.line(bg, (x, 0), (x, h), line_c, 1)
    return bg


def pick_style(rng: random.Random, level: int | None = None, custom_weights: dict[str, float] | None = None) -> str:
    """Sample one of the 24 book/handwriting/phone styles (optionally using error-targeted custom weights)."""
    weights = dict(STYLE_WEIGHTS_DEFAULT)
    if custom_weights:
        for k, v in custom_weights.items():
            if k in weights and v >= 0:
                weights[k] = float(v)
    if level == 1:
        for k in ("clean_modern_engraved", "soft_gray_flatbed", "soviet_1bit_bold", "aged_yellow_paper"):
            weights[k] *= 2.4
        for k in (
            "faded_broken_lines", "dense_filled_ink", "xerox_gen3_streaks", "low_dpi_fax",
            "handwritten_fountain_ink", "phone_photo_shadow_lamp",
        ):
            weights[k] *= 0.35
    elif level == 3:
        for k in (
            "faded_broken_lines", "dense_filled_ink", "soviet_zincography_cracks", "xerox_gen3_streaks",
            "low_dpi_fax", "aged_stains_foxing", "book_gutter_bend",
            "handwritten_ballpoint_notebook", "handwritten_pencil_sketch", "handwritten_fountain_ink",
            "phone_photo_angled", "phone_photo_shadow_lamp", "phone_camscanner_filter",
        ):
            weights[k] *= 1.6
        weights["clean_modern_engraved"] = 0.0
    keys = list(BOOK_STYLES)
    vals = [max(0.0, weights[k]) for k in keys]
    if sum(vals) <= 0:
        vals = [STYLE_WEIGHTS_DEFAULT[k] for k in keys]
    return rng.choices(keys, vals, k=1)[0]


def apply_book_style(
    gray: np.ndarray,
    style: str | None,
    rng: random.Random,
    rng_np: np.random.Generator,
    textures: list[np.ndarray] | None = None,
    ghost_bank: list[np.ndarray] | None = None,
    level: int | None = None,
    style_weights: dict[str, float] | None = None,
) -> np.ndarray:
    """
    Transform a clean rendered grayscale staff into one of the 24 authentic Kazakh
    book / handwriting / mobile-photo styles. Returns a 3-channel uint8 BGR image.
    """
    if style is None:
        style = pick_style(rng, level=level, custom_weights=style_weights)
    if style not in BOOK_STYLES:
        raise ValueError(f"Unknown book style '{style}'. Expected one of {BOOK_STYLES}")

    work = gray.copy() if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = work.shape[:2]
    _, _, unit, _, _, line_mask = detect_staff_geometry(work)

    # Slight scan rotation on almost all non-digital styles
    if style != "clean_modern_engraved" and rng.random() < 0.80:
        angle = rng.uniform(-1.4, 1.4)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        work = cv2.warpAffine(work, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        line_mask = cv2.warpAffine(line_mask, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Guard small print from illegible heavy ink collapse
    if unit < 8.5 and style in ("dense_filled_ink", "soviet_1bit_bold") and rng.random() < 0.75:
        style = "soft_gray_flatbed"

    # ---- 1. Classic bold 1-bit Soviet print (Qosalqa / Balbyrauyn / Aday) ----
    if style == "soviet_1bit_bold":
        work = _micro_ink_wobble(work, rng, rng_np, amp=rng.uniform(0.35, 0.70))
        if rng.random() < 0.75:
            work = cv2.erode(work, np.ones((2, 2), np.uint8), iterations=1)
        arr = cv2.GaussianBlur(work, (3, 3), rng.uniform(0.5, 1.0)).astype(np.float32)
        arr += rng_np.normal(0, rng.uniform(5.0, 12.0), arr.shape).astype(np.float32)
        out = np.where(arr < rng.uniform(160, 208), 0, 255).astype(np.uint8)
        out[rng_np.random(out.shape) < rng.uniform(0.0002, 0.0010)] = 0
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    # ---- 2. Soviet zincography: white beam plate cracks + pitted notehead ink ----
    if style == "soviet_zincography_cracks":
        work = _micro_ink_wobble(work, rng, rng_np, amp=rng.uniform(0.45, 0.85))
        work = cv2.erode(work, np.ones((2, 2), np.uint8), iterations=1)
        work = _beam_cracks_and_ink_pits(work, rng, rng_np, unit)
        arr = cv2.GaussianBlur(work, (3, 3), rng.uniform(0.4, 0.9)).astype(np.float32)
        arr += rng_np.normal(0, rng.uniform(5.0, 11.0), arr.shape).astype(np.float32)
        out = np.where(arr < rng.uniform(155, 200), 0, 255).astype(np.uint8)
        out[rng_np.random(out.shape) < rng.uniform(0.0002, 0.0009)] = 0
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    # ---- 3. Delicate thin vintage typography (Mayda Qonyr / k0848 / k1884) ----
    if style == "soviet_thin_delicate":
        work = _micro_ink_wobble(work, rng, rng_np, amp=rng.uniform(0.30, 0.60))
        # Slight horizontal erosion thins stems/flags & occasionally breaks thin 8th flags
        if unit > 9.5 and rng.random() < 0.70:
            work = cv2.dilate(work, np.ones((1, 2), np.uint8), iterations=1)
        work = _apply_paper_texture(work, rng, textures, prob=0.55, alpha_range=(0.25, 0.60))
        arr = cv2.GaussianBlur(work, (3, 3), rng.uniform(0.35, 0.80)).astype(np.float32)
        arr += rng_np.normal(0, rng.uniform(6.0, 13.0), arr.shape).astype(np.float32)
        if rng.random() < 0.65:
            out = np.where(arr < rng.uniform(125, 165), 0, 255).astype(np.uint8)
        else:
            out = np.clip(arr, 0, 255).astype(np.uint8)
        out[rng_np.random(out.shape) < rng.uniform(0.0002, 0.0008)] = 0
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    # ---- 4. Heavy dense Soviet ink bleed (k0002 / 2-Etyud) ----
    if style == "dense_filled_ink":
        work = _micro_ink_wobble(work, rng, rng_np, amp=rng.uniform(0.4, 0.75))
        black = (work < rng.uniform(155, 205)).astype(np.uint8)
        k = max(2, int(round(unit * rng.uniform(0.18, 0.34))))
        black = cv2.morphologyEx(black, cv2.MORPH_CLOSE, np.ones((k, max(2, k - 1)), np.uint8))
        if unit > 10 and rng.random() < 0.65:
            black = cv2.dilate(black, np.ones((2, 2), np.uint8))
        arr = cv2.GaussianBlur(255.0 * (1.0 - black.astype(np.float32)), (3, 3), rng.uniform(0.55, 1.15))
        arr += rng_np.normal(0, rng.uniform(8.0, 20.0), arr.shape).astype(np.float32)
        out = np.where(arr < rng.uniform(120, 175), 0, 255).astype(np.uint8)
        out[rng_np.random(out.shape) < rng.uniform(0.0003, 0.0012)] = 0
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    # ---- 5 & 6. Faded toner / broken staff lines (Sarzhaylau / Anama) + healed variant ----
    if style in ("faded_broken_lines", "broken_then_healed"):
        work = _apply_paper_texture(work, rng, textures, prob=0.50, alpha_range=(0.35, 0.75))
        arr = cv2.GaussianBlur(work, (3, 3), rng.uniform(0.45, 0.95)).astype(np.float32)
        gx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        gy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        wave = (
            rng.uniform(18, 46) * np.sin(2 * np.pi * (rng.uniform(1.0, 3.5) * gx + rng.random()))
            + rng.uniform(10, 28) * np.cos(2 * np.pi * (rng.uniform(0.8, 2.4) * gy + rng.random()))
        )
        arr = arr + wave + rng_np.normal(0, rng.uniform(12.0, 22.0), arr.shape).astype(np.float32)
        thr = rng.uniform(112, 155)
        out = np.where(arr < thr, 0, 255).astype(np.uint8)
        # Dotted/broken mimeograph dropouts (like Akkugay k1829 / Uzaq Aqzheleng k2150)
        if style == "faded_broken_lines" and rng.random() < 0.45:
            drop_field = _smooth_field(rng_np, (h, w), cell=max(4, int(round(unit * 0.45))))
            out[drop_field > rng.uniform(0.76, 0.86)] = 255
        out[rng_np.random(out.shape) < rng.uniform(0.0004, 0.0016)] = 0
        if style == "broken_then_healed":
            # Simulates `staff_finder.py` `--heal-lines` cleanly redrawing broken staff lines
            out[line_mask > 100] = np.minimum(out[line_mask > 100], rng.randint(0, 55))
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    # ---- 7. Aged yellow/sepia vintage book scan ----
    if style == "aged_yellow_paper":
        work = _micro_ink_wobble(work, rng, rng_np, amp=rng.uniform(0.3, 0.6))
        ink_d = (1.0 - work.astype(np.float32) / 255.0) * rng.uniform(0.82, 0.96)
        pap = _aged_paper_field((h, w), rng, rng_np, stains=rng.randint(0, 2), fold=False, scratches=rng.randint(1, 4))
        d = 1.0 - (1.0 - ink_d) * (1.0 - pap)
        d = cv2.GaussianBlur(d, (0, 0), rng.uniform(0.5, 1.1))
        d = np.clip(d + rng_np.normal(0, rng.uniform(0.02, 0.045), (h, w)).astype(np.float32), 0.0, 1.0)
        # Warm yellowed vintage book paper (BGR!) and dark charcoal/sepia ink
        paper_bgr = np.array([rng.uniform(182, 212), rng.uniform(218, 236), rng.uniform(234, 248)], np.float32)
        ink_bgr = np.array([rng.uniform(22, 42), rng.uniform(26, 46), rng.uniform(30, 52)], np.float32)
        bgr = np.clip(paper_bgr * (1.0 - d[..., None]) + ink_bgr * d[..., None], 0, 255).astype(np.uint8)
        return _jpeg_roundtrip(bgr, rng.randint(52, 82))

    # ---- 8. Aged book with reverse-page bleed-through (ghosting) ----
    if style == "aged_bleedthrough_ghost":
        work = _micro_ink_wobble(work, rng, rng_np, amp=rng.uniform(0.3, 0.6))
        ink_d = (1.0 - work.astype(np.float32) / 255.0) * rng.uniform(0.84, 0.96)
        ghost = _compose_ghost(work, rng, ghost_bank)
        pap = _aged_paper_field((h, w), rng, rng_np, stains=rng.randint(0, 2), fold=rng.random() < 0.3, scratches=2)
        d = 1.0 - (1.0 - np.maximum(ink_d, ghost)) * (1.0 - pap)
        d = cv2.GaussianBlur(d, (0, 0), rng.uniform(0.55, 1.15))
        d = np.clip(d + rng_np.normal(0, rng.uniform(0.02, 0.045), (h, w)).astype(np.float32), 0.0, 1.0)
        paper_bgr = np.array([rng.uniform(190, 224), rng.uniform(222, 240), rng.uniform(234, 248)], np.float32)
        ink_bgr = np.array([rng.uniform(20, 40), rng.uniform(24, 44), rng.uniform(28, 48)], np.float32)
        bgr = np.clip(paper_bgr * (1.0 - d[..., None]) + ink_bgr * d[..., None], 0, 255).astype(np.uint8)
        return _jpeg_roundtrip(bgr, rng.randint(55, 85))

    # ---- 9. Aged stained book: tea/water rings, foxing dots, fold crease, scratches ----
    if style == "aged_stains_foxing":
        work = _micro_ink_wobble(work, rng, rng_np, amp=rng.uniform(0.35, 0.65))
        ink_d = (1.0 - work.astype(np.float32) / 255.0) * rng.uniform(0.80, 0.95)
        pap = _aged_paper_field((h, w), rng, rng_np, stains=rng.randint(2, 5), fold=True, scratches=rng.randint(3, 8))
        d = 1.0 - (1.0 - ink_d) * (1.0 - pap)
        d = cv2.GaussianBlur(d, (0, 0), rng.uniform(0.5, 1.05))
        d = np.clip(d + rng_np.normal(0, rng.uniform(0.025, 0.05), (h, w)).astype(np.float32), 0.0, 1.0)
        paper_bgr = np.array([rng.uniform(172, 206), rng.uniform(210, 232), rng.uniform(228, 244)], np.float32)
        ink_bgr = np.array([rng.uniform(25, 48), rng.uniform(30, 52), rng.uniform(34, 58)], np.float32)
        bgr = np.clip(paper_bgr * (1.0 - d[..., None]) + ink_bgr * d[..., None], 0, 255).astype(np.uint8)
        return _jpeg_roundtrip(bgr, rng.randint(48, 78))

    # ---- 10. Open-book gutter bend + binding spine shadow ----
    if style == "book_gutter_bend":
        work = _apply_paper_texture(work, rng, textures, prob=0.70, alpha_range=(0.45, 0.85))
        work = _bend_gutter(work, rng, strength=rng.uniform(0.7, 1.15))
        arr = cv2.GaussianBlur(work, (3, 3), rng.uniform(0.45, 1.0)).astype(np.float32)
        arr = np.clip(arr + rng_np.normal(0, rng.uniform(5.0, 11.0), arr.shape), 0, 255).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

    # ---- 11. 2nd-generation xerox photocopy (1273_02) ----
    if style == "xerox_gen2":
        scale = rng.uniform(0.52, 0.72)
        small = cv2.resize(work, (max(80, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        up += rng_np.normal(0, rng.uniform(6.0, 13.0), (h, w)).astype(np.float32)
        out = np.where(up < rng.uniform(162, 202), 0, 255).astype(np.uint8)
        # Authentic copier pepper specks (1-2px clumps)
        specks = (rng_np.random(out.shape) < rng.uniform(0.0004, 0.0014)).astype(np.uint8)
        specks = cv2.dilate(specks, np.ones((2, 2), np.uint8))
        out[specks > 0] = 0
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    # ---- 12. 3rd-generation xerox + dark copier roller streaks & margin bar (2571_01) ----
    if style == "xerox_gen3_streaks":
        work = _micro_ink_wobble(work, rng, rng_np, amp=rng.uniform(0.45, 0.85))
        scale = rng.uniform(0.45, 0.62)
        small = cv2.resize(work, (max(80, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        up += rng_np.normal(0, rng.uniform(8.0, 16.0), (h, w)).astype(np.float32)
        out = np.where(up < rng.uniform(168, 210), 0, 255).astype(np.uint8)
        # Vertical dark roller streaks across the page
        for _ in range(rng.randint(1, 3)):
            sx = rng.randint(20, w - 20)
            sw = rng.choice([1, 1, 2])
            if rng.random() < 0.5:
                # Dashed faint streak
                ys = np.arange(h)
                mask_s = ((ys // rng.randint(4, 14)) % 2 == 0) & (rng_np.random(h) < 0.7)
                out[mask_s, sx:min(w, sx + sw)] = 0
            else:
                out[:, sx:min(w, sx + sw)] = np.minimum(out[:, sx:min(w, sx + sw)], rng.randint(0, 60))
        out = _add_margin_streak(out, rng, heavy=True)
        out[rng_np.random(out.shape) < rng.uniform(0.0005, 0.0016)] = 0
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    # ---- 13. Low-DPI chunky archive / fax scan (3259 / 1703_01) ----
    if style == "low_dpi_fax":
        scale = min(0.72, max(rng.uniform(0.36, 0.50), rng.uniform(4.8, 6.2) / max(6.0, unit)))
        small = cv2.resize(work, (max(80, int(w * scale)), max(28, int(h * scale))), interpolation=cv2.INTER_AREA).astype(np.float32)
        small += rng_np.normal(0, rng.uniform(3.5, 9.5), small.shape).astype(np.float32)
        bit = np.where(small < rng.uniform(168, 212), 0, 255).astype(np.uint8)
        out = cv2.resize(bit, (w, h), interpolation=cv2.INTER_NEAREST)
        out[rng_np.random(out.shape) < rng.uniform(0.0002, 0.0010)] = 0
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    # ---- 14. Soft grayscale flatbed scan + authentic book texture ----
    if style == "soft_gray_flatbed":
        work = _apply_paper_texture(work, rng, textures, prob=0.80, alpha_range=(0.55, 1.0))
        arr = cv2.GaussianBlur(work, (3, 3), rng.uniform(0.45, 1.1)).astype(np.float32)
        arr = np.clip(
            arr * rng.uniform(0.88, 1.04) + rng.uniform(-12, 4) + rng_np.normal(0, rng.uniform(5.0, 10.0), arr.shape),
            0, 255,
        ).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

    # ---- 15. Overexposed / washed-out scanner lamp (gray ink, faint lines) ----
    if style == "overexposed_washed":
        work = _apply_paper_texture(work, rng, textures, prob=0.45, alpha_range=(0.25, 0.60))
        arr = cv2.GaussianBlur(work, (3, 3), rng.uniform(0.5, 1.2)).astype(np.float32)
        # Lift darks so black ink becomes mid-dark gray (55..110), blowing out bright paper
        lift = rng.uniform(50.0, 105.0)
        arr = lift + (255.0 - lift) * (arr / 255.0)
        # Slight uneven lamp brightness gradient across x
        gx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        arr += rng.uniform(10.0, 28.0) * (gx if rng.random() < 0.5 else (1.0 - gx))
        arr = np.clip(arr + rng_np.normal(0, rng.uniform(4.0, 9.0), arr.shape), 0, 255).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

    # ---- 16. Underexposed dark gray/brown aged paper (low ink-to-paper contrast) ----
    if style == "underexposed_dark_paper":
        work = _apply_paper_texture(work, rng, textures, prob=0.75, alpha_range=(0.65, 1.0))
        ink_d = (1.0 - work.astype(np.float32) / 255.0)
        pap = _aged_paper_field((h, w), rng, rng_np, stains=rng.randint(1, 3), fold=False, scratches=2)
        d = np.clip(0.22 + 0.58 * ink_d + 0.35 * pap, 0.0, 0.96)
        d = cv2.GaussianBlur(d, (0, 0), rng.uniform(0.5, 1.1))
        d = np.clip(d + rng_np.normal(0, rng.uniform(0.025, 0.05), (h, w)).astype(np.float32), 0.0, 1.0)
        paper_bgr = np.array([rng.uniform(165, 195), rng.uniform(182, 208), rng.uniform(192, 218)], np.float32)
        ink_bgr = np.array([rng.uniform(18, 42), rng.uniform(22, 46), rng.uniform(26, 50)], np.float32)
        bgr = np.clip(paper_bgr * (1.0 - d[..., None]) + ink_bgr * d[..., None], 0, 255).astype(np.uint8)
        return _jpeg_roundtrip(bgr, rng.randint(50, 80))

    # ---- 17. Pencil-annotated vintage book ----
    if style == "pencil_annotated_book":
        top_y_p, _, unit_p, _, _, _ = detect_staff_geometry(work)
        work = _draw_pencil_mark(work, rng, top_y_p, unit_p)
        work = _micro_ink_wobble(work, rng, rng_np, amp=rng.uniform(0.3, 0.55))
        work = _apply_paper_texture(work, rng, textures, prob=0.75, alpha_range=(0.50, 0.90))
        arr = cv2.GaussianBlur(work, (3, 3), rng.uniform(0.4, 0.9)).astype(np.float32)
        arr = np.clip(arr * rng.uniform(0.88, 1.02) + rng.uniform(-10, 6) + rng_np.normal(0, 7.0, arr.shape), 0, 255).astype(np.uint8)
        if rng.random() < 0.45:
            arr = _add_margin_streak(arr, rng, heavy=False)
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

    # ---- 18. Clean modern engraved digital PDF ----
    if style == "clean_modern_engraved":
        if rng.random() < 0.40:
            work = cv2.GaussianBlur(work, (3, 3), rng.uniform(0.2, 0.45))
        return cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)

    # ---- 19. Handwritten: blue-black ballpoint pen on notebook / manuscript paper ----
    if style == "handwritten_ballpoint_notebook":
        work = _handwritten_elastic_warp(work, rng, rng_np, strength=rng.uniform(0.85, 1.25))
        # Ballpoint pen pressure variation: slightly uneven stroke density + tiny dry-ink skips
        ink_d = 1.0 - work.astype(np.float32) / 255.0
        pressure = 0.65 + 0.45 * _smooth_field(rng_np, (h, w), max(18, int(unit * 2)))
        skips = (rng_np.random((h, w)) > rng.uniform(0.03, 0.08)).astype(np.float32)
        ink_d = np.clip(ink_d * pressure * (0.75 + 0.25 * skips), 0.0, 1.0)
        ink_d = cv2.GaussianBlur(ink_d, (3, 3), rng.uniform(0.35, 0.75))
        bg = _notebook_background((h, w), rng, rng_np, grid=rng.random() < 0.65).astype(np.float32)
        # Authentic blue-black or dark navy ballpoint pen ink (BGR)
        if rng.random() < 0.65:
            pen_bgr = np.array([rng.uniform(85, 145), rng.uniform(35, 65), rng.uniform(18, 42)], np.float32)
        else:
            pen_bgr = np.array([rng.uniform(28, 52), rng.uniform(28, 52), rng.uniform(30, 56)], np.float32)
        bgr = np.clip(bg * (1.0 - ink_d[..., None]) + pen_bgr * ink_d[..., None], 0, 255).astype(np.uint8)
        return _jpeg_roundtrip(bgr, rng.randint(62, 88))

    # ---- 20. Handwritten: graphite pencil on cream music manuscript paper ----
    if style == "handwritten_pencil_sketch":
        work = _handwritten_elastic_warp(work, rng, rng_np, strength=rng.uniform(0.90, 1.30))
        if rng.random() < 0.55:
            work = cv2.erode(work, np.ones((2, 2), np.uint8), iterations=1)  # softer broader pencil tip
        ink_d = 1.0 - work.astype(np.float32) / 255.0
        # Graphite paper-tooth grain inside strokes (never solid jet black)
        tooth = 0.58 + 0.42 * _smooth_field(rng_np, (h, w), 6)
        ink_d = np.clip(ink_d * tooth * rng.uniform(0.62, 0.84), 0.0, 0.85)
        # Faint eraser smudge patch occasionally
        if rng.random() < 0.45:
            sx = rng.randint(int(w * 0.15), int(w * 0.80))
            sy = rng.randint(int(h * 0.20), int(h * 0.75))
            smudge = np.zeros((h, w), np.float32)
            cv2.ellipse(smudge, (sx, sy), (rng.randint(24, 70), rng.randint(12, 28)), rng.uniform(-15, 15), 0, 360, 1.0, -1)
            ink_d = np.clip(ink_d + cv2.GaussianBlur(smudge, (0, 0), 9.0) * rng.uniform(0.08, 0.18), 0.0, 0.90)
        ink_d = cv2.GaussianBlur(ink_d, (3, 3), rng.uniform(0.4, 0.85))
        bg = _notebook_background((h, w), rng, rng_np, grid=False).astype(np.float32)
        graphite_bgr = np.array([rng.uniform(55, 88), rng.uniform(56, 89), rng.uniform(58, 92)], np.float32)
        bgr = np.clip(bg * (1.0 - ink_d[..., None]) + graphite_bgr * ink_d[..., None], 0, 255).astype(np.uint8)
        return _jpeg_roundtrip(bgr, rng.randint(58, 85))

    # ---- 21. Handwritten: vintage calligraphic / fountain-pen manuscript (like Saltanat!) ----
    if style == "handwritten_fountain_ink":
        work = _handwritten_elastic_warp(work, rng, rng_np, strength=rng.uniform(0.95, 1.35))
        # Variable nib weight (directional erosion along diagonal nib angle)
        nib = np.array([[0, 1], [1, 1]], np.uint8) if rng.random() < 0.5 else np.array([[1, 0], [1, 1]], np.uint8)
        work = cv2.erode(work, nib, iterations=1)
        ink_d = (1.0 - work.astype(np.float32) / 255.0) * (0.78 + 0.22 * _smooth_field(rng_np, (h, w), 28))
        pap = _aged_paper_field((h, w), rng, rng_np, stains=rng.randint(1, 2), fold=rng.random() < 0.4, scratches=2)
        d = 1.0 - (1.0 - np.clip(ink_d, 0, 1)) * (1.0 - pap * 0.8)
        d = cv2.GaussianBlur(d, (0, 0), rng.uniform(0.45, 0.95))
        d = np.clip(d + rng_np.normal(0, 0.025, (h, w)).astype(np.float32), 0.0, 1.0)
        paper_bgr = np.array([rng.uniform(186, 218), rng.uniform(216, 238), rng.uniform(232, 246)], np.float32)
        ink_bgr = np.array([rng.uniform(22, 45), rng.uniform(28, 52), rng.uniform(38, 66)], np.float32)
        bgr = np.clip(paper_bgr * (1.0 - d[..., None]) + ink_bgr * d[..., None], 0, 255).astype(np.uint8)
        return _jpeg_roundtrip(bgr, rng.randint(50, 80))

    # ---- 22. Mobile phone photo: angled perspective + warm indoor light + JPEG ----
    if style == "phone_photo_angled":
        work = _apply_paper_texture(work, rng, textures, prob=0.65, alpha_range=(0.35, 0.75))
        ink_d = (1.0 - work.astype(np.float32) / 255.0) * rng.uniform(0.84, 0.96)
        # Warm indoor bulb color cast + gentle vignette
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        vig = 0.08 * (((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2)
        d = np.clip(ink_d + vig + rng_np.normal(0, 0.018, (h, w)).astype(np.float32), 0.0, 1.0)
        paper_bgr = np.array([rng.uniform(195, 228), rng.uniform(216, 240), rng.uniform(228, 248)], np.float32)
        ink_bgr = np.array([rng.uniform(20, 42), rng.uniform(22, 44), rng.uniform(26, 48)], np.float32)
        bgr = np.clip(paper_bgr * (1.0 - d[..., None]) + ink_bgr * d[..., None], 0, 255).astype(np.uint8)
        bg_col = tuple(int(c) for c in (paper_bgr * 0.90))
        bgr = _perspective_phone_warp(bgr, rng, bg=bg_col)
        bgr = cv2.GaussianBlur(bgr, (3, 3), rng.uniform(0.5, 1.15))
        return _jpeg_roundtrip(bgr, rng.randint(45, 76))

    # ---- 23. Mobile phone photo: uneven directional lamp / hand shadow + ISO noise ----
    if style == "phone_photo_shadow_lamp":
        work = _apply_paper_texture(work, rng, textures, prob=0.55, alpha_range=(0.30, 0.70))
        ink_d = (1.0 - work.astype(np.float32) / 255.0) * rng.uniform(0.82, 0.95)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # Diagonal soft shadow cast by hand or phone body across 35-65% of the line
        ang = rng.uniform(-0.8, 0.8)
        proj = (xx / max(1, w)) * np.cos(ang) + (yy / max(1, h)) * np.sin(ang)
        cut = rng.uniform(0.32, 0.68)
        side = rng.choice([-1.0, 1.0])
        shadow = 1.0 / (1.0 + np.exp(-side * (proj - cut) * rng.uniform(7.0, 16.0)))
        illum = 1.0 - rng.uniform(0.26, 0.48) * shadow
        paper_bgr = np.array([rng.uniform(212, 242), rng.uniform(224, 246), rng.uniform(232, 250)], np.float32)
        ink_bgr = np.array([rng.uniform(18, 42), rng.uniform(20, 44), rng.uniform(22, 48)], np.float32)
        bgr = (paper_bgr * (1.0 - ink_d[..., None]) + ink_bgr * ink_d[..., None]) * illum[..., None]
        # Slight motion/defocus blur + smartphone low-light ISO sensor grain
        bgr = cv2.GaussianBlur(bgr.astype(np.float32), (3, 3), rng.uniform(0.55, 1.25))
        bgr += rng_np.normal(0, rng.uniform(4.5, 11.0), bgr.shape).astype(np.float32)
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)
        if rng.random() < 0.65:
            bgr = _perspective_phone_warp(bgr, rng, bg=(180, 185, 190))
        return _jpeg_roundtrip(bgr, rng.randint(42, 74))

    # ---- 24. Mobile document scanner app (CamScanner / OfficeLens local adaptive contrast) ----
    # Simulates taking a phone photo then running a "Magic Color / Crisp Document" filter while keeping all 5 staff lines intact!
    work = _perspective_phone_warp(work, rng, bg=255)
    # Slight ink darkening before phone blur so thin staff lines survive adaptive normalization cleanly
    work = cv2.erode(work, np.ones((2, 2), np.uint8), iterations=1) if rng.random() < 0.70 else work
    # Simulate uneven room lighting BEFORE CamScanner removes the background shadow
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shadow = 1.0 - rng.uniform(0.15, 0.35) * (xx / max(1, w) if rng.random() < 0.5 else (1.0 - xx / max(1, w)))
    arr = cv2.GaussianBlur(work.astype(np.float32) * shadow, (3, 3), rng.uniform(0.45, 0.90))
    arr += rng_np.normal(0, rng.uniform(3.0, 7.5), (h, w)).astype(np.float32)
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    # Large-window morphological background estimation (classic CamScanner illumination removal)
    bg_est = cv2.GaussianBlur(cv2.dilate(arr_u8, np.ones((11, 11), np.uint8)), (51, 51), 0).astype(np.float32)
    norm = np.clip((arr_u8.astype(np.float32) / np.maximum(bg_est, 40.0)) * 255.0, 0, 255)
    # Crisp high-contrast S-curve anchored around 195-218 so thin staff lines stay dark & crisp while paper turns pure white
    mid_pt = rng.uniform(195.0, 218.0)
    out = np.clip((norm - mid_pt) * rng.uniform(2.2, 3.6) + 128.0, 0, 255).astype(np.uint8)
    out[rng_np.random(out.shape) < rng.uniform(0.0001, 0.0005)] = 0
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def apply_real_scan_style_aug(
    img: np.ndarray,
    rng: random.Random,
    rng_np: np.random.Generator,
    textures: list[np.ndarray] | None = None,
    ghost_bank: list[np.ndarray] | None = None,
) -> np.ndarray:
    """
    Safe multi-domain visual augmentation for ALREADY-SCANNED real Kazakh book staves
    (and spliced real bars). Preserves real printed glyph integrity while exposing the
    model to realistic aging, paper tones, lighting, bleed-through, and page bends.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    h, w = gray.shape[:2]

    # Mild rotation (-1.2 to +1.2 deg)
    if rng.random() < 0.55:
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rng.uniform(-1.2, 1.2), 1.0)
        gray = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=int(np.percentile(gray, 92)))

    # Padding jitter matching crop-height variation
    if rng.random() < 0.30:
        bg = int(np.percentile(gray, 92))
        gray = cv2.copyMakeBorder(
            gray, rng.randint(0, 12), rng.randint(0, 12), rng.randint(0, 16), rng.randint(0, 16),
            cv2.BORDER_CONSTANT, value=bg,
        )
        h, w = gray.shape[:2]

    # Pick a gentle real-safe domain shift (45% stay near-original with light contrast/blur)
    r = rng.random()
    if r < 0.45:
        if rng.random() < 0.45:
            gray = np.clip(gray.astype(np.float32) * rng.uniform(0.88, 1.12) + rng.uniform(-12, 12), 0, 255).astype(np.uint8)
        if rng.random() < 0.25:
            gray = cv2.GaussianBlur(gray, (3, 3), rng.uniform(0.3, 0.7))
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if r < 0.62:
        # Subtle gutter bend
        gray = _bend_gutter(gray, rng, strength=rng.uniform(0.45, 0.85))
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if r < 0.76:
        # Real book paper texture / aged yellow tone
        gray = _apply_paper_texture(gray, rng, textures, prob=0.90, alpha_range=(0.40, 0.80))
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if r < 0.88:
        # Mild reverse-page ghost bleed-through
        ink_d = 1.0 - gray.astype(np.float32) / 255.0
        ghost = _compose_ghost(gray, rng, ghost_bank) * 0.75
        out = np.clip((1.0 - np.maximum(ink_d, ghost)) * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    if r < 0.94:
        # Mild mobile-photo shadow gradient + slight perspective
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = xx / max(1, w)
        illum = 1.0 - rng.uniform(0.15, 0.32) / (1.0 + np.exp(-(proj - rng.uniform(0.35, 0.65)) * 10.0))
        out = np.clip(gray.astype(np.float32) * illum, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    # Mild washed/overexposed or mild margin streak
    if rng.random() < 0.5:
        lift = rng.uniform(25.0, 65.0)
        out = np.clip(lift + (255.0 - lift) * (gray.astype(np.float32) / 255.0), 0, 255).astype(np.uint8)
    else:
        out = _add_margin_streak(gray, rng, heavy=False)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
