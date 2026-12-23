#!/usr/bin/env python3
"""
Staff-line survival of a 300 dpi page: mean darkness along the five staff lines in 120 px strips.

Used to give the synthetic archive pages the same wear as the real archive. On 69 first pages drawn at
random from omr_pipeline/repo_cache/pdfs the percentiles 5/10/25/50/75/90 were .61/.69/.86/.91/.94/.95.

Run: python staff_wear.py page.pdf [...]
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np


def survival(black: np.ndarray) -> float:
    """`black` is a boolean page (True = ink)."""
    b = black.astype(np.float32)
    h, w = b.shape
    n = w // 120
    wob = np.maximum(np.maximum(b, np.roll(b, 1, 0)), np.roll(b, -1, 0))  # tolerate 1 px wobble
    d = wob[:, : n * 120].reshape(h, n, 120).mean(2)
    best = None
    for half in range(28, 72):  # staff space 14..36 px
        s = half / 2
        idx = [int(round(k * s)) for k in range(5)]
        rows = h - idx[-1] - 1
        lines = np.stack([d[i:i + rows] for i in idx]).mean(0)
        gaps = np.stack([d[int(round((k + .5) * s)):int(round((k + .5) * s)) + rows] for k in range(4)]).mean(0)
        score = lines - gaps
        top = np.sort(score.max(0))[-max(4, n // 2):].mean()
        if best is None or top > best[0]:
            best = (top, s, score, lines)
    _, s, score, lines = best
    vals = []
    for c in range(n):
        col = score[:, c].copy()
        for _ in range(12):
            y = int(col.argmax())
            if col[y] < .22:
                break
            vals.append(lines[y, c])
            a = int(4.6 * s)
            col[max(0, y - a):y + a] = -1
    return float(np.mean(vals)) if len(vals) >= 40 else 0.0


def main() -> None:
    for f in sys.argv[1:]:
        with tempfile.TemporaryDirectory() as t:
            subprocess.run(["pdftoppm", "-r", "300", "-gray", "-singlefile", "-png", f, t + "/p"], check=True)
            print(f"{survival(cv2.imread(t + '/p.png', 0) < 128):.3f} {os.path.basename(f)}")


if __name__ == "__main__":
    main()
