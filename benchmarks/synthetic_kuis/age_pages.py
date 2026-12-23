#!/usr/bin/env python3
"""
Turn the clean engraved PDFs into two kinds of old-book scans (test only):

  pdf/old/<id>.pdf      grey-yellow paper scan: uneven ink, broken staff lines, paper fibres, stains,
                        print showing through from the other side, page curl, blur, JPEG
  pdf/archive/<id>.pdf  the same worn page as a 1-bit CCITT G4 image at 300 dpi, the format of the
                        qazaq-kuileri archive, with the black edge streaks and specks of a photocopier

Run: uvx --python 3.12 --with numpy --with opencv-python-headless --with pillow python age_pages.py
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image

from staff_wear import survival

HERE = os.path.dirname(os.path.abspath(__file__))
DPI = 300

# ink: mean ink spread (>0 thicker, <0 thinner); fade: strength of local fading; rot in degrees;
# curl in pixels at 300 dpi; blur sigma; lines: share of the staff lines that survives the 1-bit
# threshold. Real archive pages: median .91, worst tenth .69 (see staff_wear.py).
WEAR = {
    "mid":    dict(ink=0.05, fade=0.30, rot=0.5, curl=7, blur=1.1, noise=0.050, through=0.10, stain=4, lines=0.91),
    "thick":  dict(ink=0.30, fade=0.18, rot=0.7, curl=8, blur=1.5, noise=0.050, through=0.13, stain=5, lines=0.94),
    "broken": dict(ink=-0.06, fade=0.40, rot=0.9, curl=10, blur=1.2, noise=0.075, through=0.10, stain=6, lines=0.69),
    "heavy":  dict(ink=0.10, fade=0.38, rot=1.2, curl=14, blur=1.7, noise=0.085, through=0.17, stain=9, lines=0.80),
}


def field(rng: np.random.Generator, shape: tuple[int, int], cell: int) -> np.ndarray:
    """Smooth random field in 0..1 with features of about `cell` pixels."""
    h, w = shape
    small = rng.random((max(2, h // cell + 2), max(2, w // cell + 2)), dtype=np.float32)
    f = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip((f - f.min()) / (np.ptp(f) + 1e-6), 0, 1)


def load(pdf: str) -> np.ndarray:
    """Page as darkness 0..1 at 300 dpi."""
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(["pdftoppm", "-r", str(DPI), "-gray", "-singlefile", "-png", pdf, os.path.join(t, "p")], check=True)
        g = cv2.imread(os.path.join(t, "p.png"), cv2.IMREAD_GRAYSCALE)
    return 1.0 - g.astype(np.float32) / 255.0


def wear_ink(d: np.ndarray, p: dict, rng: np.random.Generator) -> np.ndarray:
    """Uneven metal-type print: ink spreads in some places and is missing in others."""
    s = d.shape
    soft = cv2.GaussianBlur(d, (0, 0), 1.5)
    level = 0.5 - p["ink"] * 0.8 - (field(rng, s, 260) - 0.5) * 0.30 + (rng.standard_normal(s).astype(np.float32)) * 0.03
    grain = cv2.GaussianBlur(rng.standard_normal(s).astype(np.float32), (0, 0), 1.6)
    level += grain * 0.35
    ink = 1.0 / (1.0 + np.exp(-(soft - level) * 16))
    # Worn patches: low-frequency areas where thin strokes lose ink first.
    patch = np.clip((field(rng, s, 420) - 0.45) * 2.2, 0, 1) * p["fade"]
    drop = np.clip((cv2.GaussianBlur(rng.standard_normal(s).astype(np.float32), (0, 0), 3.0) * 9 - 0.6) * 0.9, 0, 1)
    ink *= 1.0 - patch * (0.45 + 0.55 * drop)
    return np.clip(ink * (0.80 + 0.15 * field(rng, s, 600)), 0, 1)


def curl_map(shape: tuple[int, int], p: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Page lifted at the binding plus a small rotation."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    side = xx / w
    amp = p["curl"] * (1 if rng.random() < .5 else -1)
    dy = amp * np.exp(-side * 5.0) * (1 + 0.4 * np.sin(yy / h * np.pi)) + amp * 0.35 * np.sin(side * np.pi * 2 + rng.random() * 6)
    dx = p["curl"] * 0.3 * np.sin(yy / h * np.pi * 2)
    a = np.deg2rad(rng.uniform(0.4, 1.0) * p["rot"] * (1 if rng.random() < .5 else -1))
    cx, cy = w / 2, h / 2
    mx = (xx - cx) * np.cos(a) - (yy - cy) * np.sin(a) + cx + dx
    my = (xx - cx) * np.sin(a) + (yy - cy) * np.cos(a) + cy + dy
    return mx.astype(np.float32), my.astype(np.float32)


def paper(shape: tuple[int, int], p: dict, rng: np.random.Generator) -> np.ndarray:
    """Paper darkness 0..1: fibres, mottling, stains, darker edges and binding shadow."""
    h, w = shape
    d = 0.10 + 0.07 * field(rng, shape, 700) + 0.05 * field(rng, shape, 90) + 0.03 * field(rng, shape, 12)
    fib = cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), sigmaX=5, sigmaY=0.8)
    fib += cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), sigmaX=0.8, sigmaY=5)
    d += fib * 0.09
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(p["stain"]):
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(40, 260)
        dist = np.hypot(xx - cx, (yy - cy) * rng.uniform(0.7, 1.4)) / r
        d += rng.uniform(0.03, 0.09) * np.exp(-dist ** 4) + rng.uniform(0.02, 0.06) * np.exp(-((dist - 1) * 9) ** 2)
    for _ in range(p["stain"] * 14):  # foxing
        c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        cv2.circle(d, c, int(rng.uniform(2, 9)), float(rng.uniform(0.18, 0.34)), -1, cv2.LINE_AA)
    edge = np.minimum.reduce([xx, w - xx, yy, h - yy])
    d += 0.16 * np.exp(-edge / 90)
    d += 0.30 * np.exp(-xx / 70)  # binding shadow
    fold = int(h * rng.uniform(0.35, 0.65))
    d += 0.10 * np.exp(-np.abs(yy - fold - 6 * np.sin(xx / 400)) / 2.5)
    return cv2.GaussianBlur(d, (0, 0), 0.8)


def add_scratches(d: np.ndarray, rng: np.random.Generator, n: int) -> None:
    h, w = d.shape
    for _ in range(n):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        pts = [(x, y)]
        ang = rng.uniform(0, np.pi)
        for _ in range(int(rng.uniform(4, 14))):
            ang += rng.uniform(-.5, .5)
            x, y = x + np.cos(ang) * 12, y + np.sin(ang) * 12
            pts.append((x, y))
        cv2.polylines(d, [np.int32(pts)], False, float(rng.uniform(0.35, 0.75)), 1, cv2.LINE_AA)


def age(front: np.ndarray, back: np.ndarray, p: dict, rng: np.random.Generator) -> tuple[Image.Image, Image.Image]:
    ink = wear_ink(front, p, rng)
    ghost = cv2.GaussianBlur(np.fliplr(back), (0, 0), 3.5) * p["through"]
    pap = paper(front.shape, p, rng)
    add_scratches(pap, rng, 10 + p["stain"] * 2)
    mx, my = curl_map(front.shape, p, rng)
    ink, ghost = (cv2.remap(np.float32(x), mx, my, cv2.INTER_LINEAR, borderValue=0) for x in (ink * 0.92, ghost))
    d = 1 - (1 - np.maximum(ink, ghost)) * (1 - pap)
    d = cv2.GaussianBlur(d, (0, 0), p["blur"])
    d += rng.standard_normal(d.shape).astype(np.float32) * p["noise"]
    d = np.clip(d, 0, 1)

    # Colour scan at 200 dpi.
    s = cv2.resize(d, None, fx=200 / DPI, fy=200 / DPI, interpolation=cv2.INTER_AREA)[..., None]
    paper_rgb, ink_rgb = np.array([244, 232, 203], np.float32), np.array([38, 32, 28], np.float32)
    old = Image.fromarray(np.uint8(np.clip(paper_rgb * (1 - s) + ink_rgb * s, 0, 255)))

    # Archive copy: real ones have a clean background, so the operator's contrast setting has already
    # removed most of the paper; what is left is worn ink, faint stains and noise. One threshold for the
    # page, chosen so that as much of the staff lines survives as on real archive pages.
    coarse = cv2.GaussianBlur(cv2.resize(pap, None, fx=.1, fy=.1, interpolation=cv2.INTER_AREA), (0, 0), 9)
    relief = pap - cv2.resize(coarse, (pap.shape[1], pap.shape[0]))
    lift = cv2.GaussianBlur(np.maximum(ink, ghost * 0.4) + relief * 0.5, (0, 0), p["blur"] * 0.8)
    lift += cv2.GaussianBlur(rng.standard_normal(lift.shape).astype(np.float32), (0, 0), 0.9) * p["noise"] * 1.1
    lo, hi = 0.10, 0.60
    for _ in range(9):  # higher cut, fewer staff-line pixels
        cut = (lo + hi) / 2
        lo, hi = (cut, hi) if survival(lift > cut) > p["lines"] else (lo, cut)
    black = lift > lo
    h, w = black.shape
    black |= cv2.dilate((rng.random((h, w)) < 0.00006).astype(np.uint8), np.ones((2, 3), np.uint8)) > 0
    if rng.random() < .6:
        x, y0, y1 = int(rng.uniform(15, 60)), int(rng.uniform(.1, .4) * h), int(rng.uniform(.6, .98) * h)
        black[y0:y1, x:x + int(rng.uniform(3, 14))] = True
    return old, Image.fromarray(np.uint8(~black) * 255).convert("1", dither=Image.Dither.NONE)


def main() -> None:
    kuis = json.load(open(os.path.join(HERE, "kuis.json"), encoding="utf-8"))
    pages = {k["id"]: load(os.path.join(HERE, "pdf", "clean", k["id"] + ".pdf")) for k in kuis}
    for d in ("old", "archive"):
        os.makedirs(os.path.join(HERE, "pdf", d), exist_ok=True)
    for i, k in enumerate(kuis):
        rng = np.random.default_rng(9000 + i)
        back = pages[kuis[(i + 1) % len(kuis)]["id"]]
        front = pages[k["id"]]
        back = cv2.resize(back, (front.shape[1], front.shape[0]))
        old, arc = age(front, back, WEAR[k["wear"]], rng)
        old.save(os.path.join(HERE, "pdf", "old", k["id"] + ".pdf"), "PDF", resolution=200, quality=58)
        with tempfile.TemporaryDirectory() as t:
            tif = os.path.join(t, "a.tif")
            arc.save(tif, compression="group4", dpi=(DPI, DPI))
            subprocess.run(["img2pdf", tif, "-o", os.path.join(HERE, "pdf", "archive", k["id"] + ".pdf")], check=True)
        print(k["id"], k["wear"], flush=True)


if __name__ == "__main__":
    main()
