#!/usr/bin/env python3
"""
Find staves with a five-line comb instead of homr's segmentation network.

On worn scans homr 1.0.0 breaks a staff into pieces or misses it, and the whole line of music is lost. A staff is
five equally spaced lines, so a comb filter still sees it when each single line is broken: the page is cut into
vertical strips, every strip is scored for "five dark rows with light gaps", and the hits are joined across the page.
Only numpy and OpenCV; no training.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

STRIP = 48
CONTRASTS = (60.0, 25.0, 12.0)  # normal print first, then ever fainter lines


@dataclass
class FoundStaff:
    x0: float
    x1: float
    fit: np.ndarray  # polynomial: y of the top line at x
    unit: float  # distance between two lines
    score: float  # mean comb score, 0..1

    def top(self, x):
        return np.polyval(self.fit, x)


def _ink(gray: np.ndarray, unit: float, contrast: float = 60.0) -> np.ndarray:
    """Darkness relative to the surroundings (0..1), so stains and yellow paper do not matter."""
    k = int(unit * 4) | 1
    g = gray.astype(np.float32)
    return np.clip((cv2.blur(g, (k, k)) - g) / contrast, 0, 1)


def _comb(d: np.ndarray, unit: float) -> np.ndarray:
    """Score of a staff whose top line is at row y, for every row and strip."""
    idx = [int(round(k * unit)) for k in range(5)]
    rows = d.shape[0] - idx[-1] - 1
    lines = np.stack([d[i:i + rows] for i in idx])
    gaps = np.stack([d[int(round((k + .5) * unit)):int(round((k + .5) * unit)) + rows] for k in range(4)])
    # the weakest line may be nearly gone, so the second weakest decides together with the mean
    weak = np.sort(lines, axis=0)[1]
    # a sixth line right above or below means the comb sits one line off
    step = int(round(unit))
    above = np.roll(d, step, 0)[:rows]
    above[:step] = 0
    below = np.zeros_like(above)
    tail = d[idx[-1] + step:idx[-1] + step + rows]
    below[:len(tail)] = tail
    return 0.6 * lines.mean(0) + 0.4 * weak - gaps.mean(0) - 0.35 * np.maximum(above, below)


def _strips(ink: np.ndarray) -> np.ndarray:
    n = ink.shape[1] // STRIP
    d = np.maximum(np.maximum(ink, np.roll(ink, 1, 0)), np.roll(ink, -1, 0))  # tolerate one pixel of wobble
    return d[:, : n * STRIP].reshape(ink.shape[0], n, STRIP).mean(2)


def estimate_unit(gray: np.ndarray, lo: float = 9.0, hi: float = 28.0) -> float:
    d = _strips(_ink(gray, 16.0))
    units = np.arange(lo, hi, 0.25)
    tops = []
    for unit in units:
        s = _comb(d, float(unit))
        tops.append(float(np.sort(s.max(0))[-max(3, s.shape[1] // 2):].mean()))
    best = np.array(tops) >= max(tops) - 0.02 * abs(max(tops))
    return float(np.median(units[best]))  # thin lines fit several neighbouring sizes equally well


class _Page:
    """Comb scores of one page at one contrast."""

    def __init__(self, gray: np.ndarray, unit: float, contrast: float, max_slope: float):
        self.unit = unit
        self.score = np.clip(_comb(_strips(_ink(gray, unit, contrast)), unit), 0, 1)
        h, self.n = self.score.shape
        self.xs = (np.arange(self.n) + .5) * STRIP
        # Rows of staves: add the strips up along a gentle slope; widen each strip to tolerate page curl.
        reach = max(3, int(unit * .45)) | 1
        wide = cv2.dilate(np.clip(self.score, 0, .5).astype(np.float32), np.ones((reach, 1), np.uint8))
        best = (-1.0, 0.0, np.zeros(h, np.float32))
        for slope in np.linspace(-max_slope, max_slope, 71):
            acc = np.zeros(h, np.float32)
            for c in range(self.n):
                acc += np.roll(wide[:, c], -int(round(slope * (self.xs[c] - self.xs.mean()))))
            q = float(np.sort(acc)[-h // 40:].mean())
            if q > best[0]:
                best = (q, float(slope), acc / self.n)
        self.slope, self.acc = best[1], cv2.blur(best[2].reshape(-1, 1), (1, 5)).ravel()

    def follow(self, y0: float, min_hits: float) -> FoundStaff | None:
        """Follow a staff strip by strip: first around the straight line, then around its own curve."""
        score, xs, n, h = self.score, self.xs, self.n, self.score.shape[0]
        fit = np.array([0.0, self.slope, y0 - self.slope * xs.mean()])
        for window in (0.9, 0.45):
            px, py, pw = [], [], []
            for c in range(n):
                y = np.polyval(fit, xs[c])
                a, b = max(0, int(y - self.unit * window)), min(h, int(y + self.unit * window) + 1)
                if b - a < 3:
                    continue
                k = int(score[a:b, c].argmax())
                if score[a + k, c] > .12:
                    px.append(xs[c]), py.append(a + k), pw.append(score[a + k, c])
            if len(px) < max(5, n // 6):
                return None
            fit = np.polyfit(px, py, 2, w=pw)
        rows = np.clip(np.round(np.polyval(fit, xs)).astype(int), 0, h - 1)
        on = np.array([score[max(0, y - 2):y + 3, c].max() for c, y in enumerate(rows)])
        hit = np.where(on > .12)[0]
        if len(hit) < 5 or hit[-1] - hit[0] + 1 < 0.25 * n or len(hit) < min_hits * (hit[-1] - hit[0] + 1):
            return None  # text, stains or show-through, not a staff
        return FoundStaff(float(hit[0] * STRIP), float((hit[-1] + 1) * STRIP), fit, self.unit, float(on[hit[0]:hit[-1] + 1].mean()))


def find_staves(gray: np.ndarray, unit: float | None = None, max_slope: float = 0.035) -> list[FoundStaff]:
    """All staves of a page from top to bottom."""
    unit = unit or estimate_unit(gray)
    mid = gray.shape[1] / 2
    best: list[FoundStaff] = []
    for contrast in CONTRASTS:
        page = _Page(gray, unit, contrast, max_slope)
        acc, found, peaks = page.acc.copy(), [], []
        for _ in range(40):
            y = int(acc.argmax())
            if acc[y] < max(0.02, 0.20 * float(np.median(peaks[:5] or [acc[y]]))):
                break
            peaks.append(float(acc[y]))
            acc[max(0, y - int(6 * unit)):y + int(6 * unit)] = 0
            s = page.follow(y, 0.5)
            if s and all(abs(s.top(mid) - o.top(mid)) > 6 * unit for o in found):
                found.append(s)
        found = _fill_gaps(page, sorted(found, key=lambda s: s.top(mid)), mid)
        if len(found) > len(best):
            best = found
    if len(best) >= 3:  # the staves of a page share their margins
        left, right = float(np.median([s.x0 for s in best])), float(np.median([s.x1 for s in best]))
        for s in best:
            s.x0 = left if s.x0 < left + 8 * STRIP else s.x0
            s.x1 = right if s.x1 > right - 8 * STRIP else s.x1
    return best


def _fill_gaps(page: _Page, found: list[FoundStaff], mid: float) -> list[FoundStaff]:
    """Where a row is missing in an even column of staves, accept a fainter one."""
    if len(found) < 3:
        return found
    ys = [float(s.top(mid)) for s in found]
    steps = np.diff(ys)
    step = float(min(steps, key=lambda g: sum(abs(g - o) for o in steps if o < 1.5 * min(steps)) if g < 1.5 * min(steps) else 1e9))
    extra = []
    for a, b in zip(ys, ys[1:]):
        missing = int(round((b - a) / step)) - 1
        for i in range(1, missing + 1):
            want = a + (b - a) * i / (missing + 1)
            lo, hi = int(max(0, want - 4 * page.unit)), int(want + 4 * page.unit)
            s = page.follow(lo + int(page.acc[lo:hi].argmax()), 0.25)
            if s and abs(s.top(mid) - want) < 5 * page.unit:
                extra.append(s)
    return sorted(found + extra, key=lambda s: s.top(mid))


# Printed share of the faintest line. Faded real staves: 0.12 and more. Text: mostly under 0.07, ruled tables 0.12.
MIN_WEAKEST_LINE = 0.10
ALONE_WEAKEST_LINE = 0.20  # median asked for when homr itself sees no staff on the page


def weakest_line(gray: np.ndarray, staff: FoundStaff) -> float:
    """Printed share of the faintest of the five lines. Text also scores on the comb, but never has all five lines."""
    ink = _ink(gray, staff.unit, 25.0)
    xs = np.arange(int(max(0, staff.x0)), int(min(gray.shape[1] - 1, staff.x1)))
    if not len(xs):
        return 0.0
    shares = []
    for k in range(5):
        y = np.clip(np.round(staff.top(xs) + k * staff.unit).astype(int), 2, gray.shape[0] - 3)
        shares.append(float((np.max([ink[y + d, xs] for d in (-2, -1, 0, 1, 2)], axis=0) > 0.4).mean()))
    return min(shares)


def repair_staves(gray: np.ndarray, homr: list[tuple[float, float, float, float]]) -> list[int | FoundStaff]:
    """
    Merge homr's staves (x0, x1, top y at mid page, unit) with ours. Returns, from top to bottom, the index of a homr
    staff that is kept or a FoundStaff that replaces broken pieces or adds a staff homr missed.
    """
    unit = float(np.median([s[3] for s in homr])) if homr else estimate_unit(gray)
    mid = gray.shape[1] / 2
    lines = [(weakest_line(gray, s), s) for s in find_staves(gray, unit)]
    known = [w for w, s in lines if any(abs(h[2] - s.top(mid)) < 4 * unit for h in homr)]
    if homr:  # a staff that homr missed has to look like the ones it found on this page
        limit = max(MIN_WEAKEST_LINE, 0.15 * float(np.median(known)) if known else 0.0)
    else:
        limit = MIN_WEAKEST_LINE if lines and np.median([w for w, _ in lines]) >= ALONE_WEAKEST_LINE else 1.1
    ours = [s for w, s in lines if w >= limit]
    width = float(np.median([s.x1 - s.x0 for s in ours])) if ours else 0.0
    rows: list[tuple[float, int | FoundStaff]] = []
    used: set[int] = set()
    for s in ours:
        same = [i for i, h in enumerate(homr) if abs(h[2] - s.top(mid)) < 4 * unit]
        used.update(same)
        full = [i for i in same if homr[i][1] - homr[i][0] >= 0.8 * width]
        rows.append((float(s.top(mid)), full[0] if len(same) == 1 and full else s))
    rows += [(h[2], i) for i, h in enumerate(homr) if i not in used]
    rows.sort(key=lambda r: r[0])
    # Rows that both missed: look once more where an even column of staves has a hole.
    ys = [y for y, _ in rows]
    if len(ys) >= 4:
        steps = np.diff(ys)
        steps = steps[steps > 8 * unit]
        step = float(np.median(steps[steps < 1.5 * steps.min()])) if len(steps) else 0.0
        holes = [a + (b - a) * i / round((b - a) / step) for a, b in zip(ys, ys[1:]) if step for i in range(1, round((b - a) / step))]
        pages = [_Page(gray, unit, c, 0.035) for c in CONTRASTS] if holes else []
        for want in holes:
            for page in pages:
                lo, hi = int(max(0, want - 3 * unit)), int(want + 3 * unit)
                s = page.follow(lo + int(page.acc[lo:hi].argmax()), 0.35)
                if s and weakest_line(gray, s) >= limit and s.x1 - s.x0 > 0.5 * width and all(abs(s.top(mid) - y) > 6 * unit for y in ys):
                    s.x0, s.x1 = min(s.x0, float(np.median([o.x0 for o in ours]))), max(s.x1, float(np.median([o.x1 for o in ours])))
                    rows.append((float(s.top(mid)), s))
                    break
    return [r for _, r in sorted(rows, key=lambda r: r[0])]


def heal_lines(gray: np.ndarray, xs: np.ndarray, ys: np.ndarray, unit: float, below: float = 0.85) -> float:
    """
    Redraw the broken lines of one staff in place. `xs` (n,) and `ys` (n, 5) are points on the five lines. Returns the
    share of the line length that was printed before. Staves that kept at least `below` of their lines are not touched.
    """
    h, w = gray.shape
    x = np.arange(int(max(0, xs[0])), int(min(w - 1, xs[-1])))
    if len(x) < 50:
        return 1.0
    tol = max(1, int(round(unit * 0.12)))
    k = int(unit * 4) | 1
    top, bottom = int(max(0, ys.min() - 3 * unit)), int(min(h, ys.max() + 3 * unit))
    band = gray[top:bottom].astype(np.float32)
    paper = cv2.blur(band, (k, k))
    stretch = 60
    centres = np.arange(0, len(x), stretch) + stretch / 2
    base = [np.interp(x, xs, ys[:, line]) - top for line in range(5)]
    offsets = np.arange(-tol - 1, tol + 2)
    dark = []
    for y in base:
        rows = np.clip(np.round(y).astype(int)[None, :] + offsets[:, None], 0, band.shape[0] - 1)
        dark.append(paper[rows, x] - band[rows, x])
    # Where the ink really is. All five lines move together, so a line that is gone follows the ones that are left.
    together = np.minimum(np.stack(dark), 60).sum(0)
    shift = np.zeros(len(centres))
    for i in range(len(centres)):
        part = together[:, i * stretch:(i + 1) * stretch].mean(1)
        shift[i] = offsets[int(part.argmax())] if part.max() > 1.2 * np.median(part) + 4 else 0
    shift = np.array([np.median(shift[max(0, i - 1):i + 2]) for i in range(len(shift))])
    move = np.interp(np.arange(len(x)), centres, shift)
    lines = [y + move for y in base]
    seen = [d.max(0) for d in dark]
    ink = np.array(seen)
    strong = float(np.percentile(ink, 80))
    printed = float((ink > 0.45 * max(strong, 20.0)).mean())
    if printed >= below:
        return printed
    colour = float(np.clip(np.percentile(band[band < paper - 0.6 * max(strong, 20.0)], 50) if (band < paper - 0.6 * max(strong, 20.0)).any() else 60, 0, 110))
    thick = max(1.0, unit * 0.12)
    for y in lines:
        for dy in range(-2, 3):
            cover = np.clip(thick / 2 + 0.5 - np.abs(np.round(y) + dy - y), 0, 1)
            r = np.clip(np.round(y).astype(int) + dy, 0, band.shape[0] - 1)
            band[r, x] = np.minimum(band[r, x], paper[r, x] * (1 - cover) + colour * cover)
    gray[top:bottom] = np.clip(band, 0, 255).astype(gray.dtype)
    return printed


def cut_neighbour_page(image: np.ndarray) -> np.ndarray:
    """Whiten what lies beyond a black book gutter near the left or right edge of a scan of an open book."""
    gray = image if image.ndim == 2 else image[..., :3].mean(-1)
    w = gray.shape[1]
    dark = (gray < 110).mean(0) > 0.75
    left, right = np.where(dark[: int(w * .25)])[0], np.where(dark[int(w * .75):])[0] + int(w * .75)
    out = image
    if len(left) and left[-1] > 0.03 * w:
        out = out.copy()
        out[:, : left[-1] + 2] = 255
    if len(right) and right[0] < 0.97 * w:
        out = out.copy()
        out[:, right[0] - 1:] = 255
    return out
