#!/usr/bin/env python3
"""
Whole bars cut out of real book scans, and new staves put together from them (v16).

A triplet needs its digit and beam, a rest its place between two voices, handwriting its neighbours, so a bar is cut as
it is printed instead of single symbols. The label of a new staff is the labels of its bars. Bars of one staff come from
one book, so print, pen and line width match. Only numpy and OpenCV.
"""

from __future__ import annotations

import copy
import pickle
import xml.etree.ElementTree as ET
from fractions import Fraction as F

import cv2
import numpy as np

import staff_finder as sf

ABOVE = 8.0  # staff spaces kept above and below a staff


def flatten(gray: np.ndarray, staff: sf.FoundStaff, unit: float = 16.0, above: float = ABOVE, below: float = ABOVE) -> np.ndarray:
    """The staff on a straight strip: top line at `above` units, lines `unit` pixels apart, x scaled alike."""
    k = unit / staff.unit
    x0, x1 = max(0, int(staff.x0 - 2.5 * staff.unit)), min(gray.shape[1], int(staff.x1 + 1.0 * staff.unit))
    w, h = int((x1 - x0) * k), int((above + 4 + below) * unit)
    xs = x0 + np.arange(w, dtype=np.float32) / k
    tops = staff.top(xs).astype(np.float32)
    ys = tops[None, :] + (np.arange(h, dtype=np.float32)[:, None] / unit - above) * staff.unit
    return cv2.remap(gray, np.repeat(xs[None, :], h, 0), ys.astype(np.float32), cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=int(np.percentile(gray, 90)))


def barlines(strip: np.ndarray, unit: float = 16.0, above: float = ABOVE, strict: float = 0.86, clear: float = 0.22) -> list[int]:
    """
    x of the bar lines of a flattened staff: a dark column from the top to the bottom line that ends there and has no
    note head on it. Double lines and repeats count once.
    """
    paper = np.percentile(strip, 85)
    ink = (strip < 0.62 * paper).astype(np.float32)
    top, bottom, u = int(above * unit), int((above + 4) * unit), unit
    ink = np.maximum(ink, np.roll(ink, 1, 1))
    inside = ink[top:bottom + 1].mean(0)
    over = ink[int(top - 1.1 * u):int(top - 0.35 * u)].mean(0)
    under = ink[int(bottom + 0.35 * u):int(bottom + 1.1 * u)].mean(0)
    good = (inside > strict) & (over < 0.45) & (under < 0.45)
    # a stem has a head beside it; the space next to a bar line is empty apart from the staff lines
    each = np.stack([ink[int(top + (i + .3) * u):int(top + (i + .7) * u)].mean(0) for i in range(4)])
    spaces = each.mean(0)

    def digits(x: int) -> bool:
        """A time signature starts right after column x: print in all four spaces (note heads fill two at most)."""
        part = each[:, x + int(.3 * u):x + int(1.9 * u)]
        return part.shape[1] > u and bool((part.mean(1) > 0.25).all())

    out, x, w = [], 0, strip.shape[1]
    while x < w:
        if not good[x]:
            x += 1
            continue
        a = x
        while x < w and (good[x] or spaces[x] > 0.6) and x - a < u:  # a thick or double line, but no digits after it
            x += 1
        l, r = spaces[max(0, a - int(.55 * u)):max(1, a - int(.2 * u))], spaces[min(w - 1, x + int(.2 * u)):min(w, x + int(.55 * u))]
        if (len(l) == 0 or l.mean() < clear) and (len(r) == 0 or r.mean() < clear or digits(x)):
            out.append((a + x) // 2)
    joined: list[int] = []
    for b in out:
        if joined and b - joined[-1] < 1.6 * u:
            joined[-1] = b
        else:
            joined.append(b)
    return joined


def bar_edges(strip: np.ndarray, count: int, unit: float = 16.0, above: float = ABOVE) -> list[int] | None:
    """The `count` + 1 edges of the bars of a staff, or None if no setting finds just that many bar lines."""
    w = strip.shape[1]
    for strict, clear in ((0.86, 0.22), (0.92, 0.22), (0.8, 0.22), (0.86, 0.35), (0.95, 0.15), (0.72, 0.22), (0.8, 0.35), (0.65, 0.3)):
        b = [x for x in barlines(strip, unit, above, strict, clear) if x > 4.5 * unit]
        if len(b) == count - 1 and b and w - b[-1] > 4 * unit:  # the crop ends before the last bar line
            b.append(w - 1)
        if len(b) == count and w - b[-1] < 3.5 * unit and all(q - p > 2.5 * unit for p, q in zip(b, b[1:])):
            return [0, *b]
    return None


def onsets(measure: ET.Element) -> int:
    """Different onsets in a bar; a grace note counts as half a place."""
    t = last = 0
    seen, graces = set(), 0
    for e in measure:
        if e.tag in ("backup", "forward"):
            t += int(e.findtext("duration")) * (1 if e.tag == "forward" else -1)
        elif e.tag == "note":
            if e.find("grace") is not None:
                graces += 1
            elif e.find("chord") is None:
                last = t
                t += int(e.findtext("duration") or 0)
                seen.add(last)
    return len(seen) + (graces + 1) // 2


def widths_fit(edges: list[int], measures: list[ET.Element], unit: float = 16.0) -> float:
    """
    How badly the widths of the bars fit their number of onsets: the largest factor between a bar's width per onset and
    the median of its staff. The first bar is left out because of the clef; signatures count as places.
    """
    per = []
    for i, m in enumerate(measures):
        if i == 0:
            continue
        places = onsets(m) + 0.8 + 1.0 * (m.find("attributes/time") is not None) + 0.6 * (m.find("attributes/key") is not None)
        per.append((edges[i + 1] - edges[i]) / unit / places)
    if len(per) < 2:
        return 1.0
    mid = float(np.median(per))
    return max(max(p / mid, mid / p) for p in per)


DIVISIONS = 48


def _line_end(strip: np.ndarray, x: int, unit: float = 16.0) -> tuple[int, int]:
    """First and last column of the bar line at x."""
    top = int(ABOVE * unit)
    dark = (strip[top:top + int(4 * unit)] < 0.62 * np.percentile(strip, 85)).mean(0) > 0.6
    a = b = min(max(range(max(0, x - 5), min(len(dark), x + 6)), key=lambda q: (dark[q], -abs(q - x)), default=x), len(dark) - 1)
    while a > 0 and dark[a - 1]:
        a -= 1
    while b < len(dark) - 1 and dark[b + 1]:
        b += 1
    return a, b


def _last_ink(strip: np.ndarray, unit: float = 16.0) -> int:
    """Column where the staff lines end."""
    top = int(ABOVE * unit)
    dark = (strip[top - 2:top + int(4 * unit) + 3] < 0.62 * np.percentile(strip, 85)).mean(0) > 0.08
    return int(np.max(np.nonzero(dark)[0])) if dark.any() else strip.shape[1] - 1


def _note_room(m: ET.Element) -> tuple[float, float]:
    """Staff spaces above and below the staff that the notes of a bar need, with their stems."""
    ranks = [int(p.findtext("octave")) * 7 + "CDEFGAB".index(p.findtext("step")) for p in m.iter("pitch")]
    if not ranks:
        return 3.2, 3.2
    return max(3.2, (max(ranks) - 38) / 2 + 4.2), max(3.2, (30 - min(ranks)) / 2 + 4.2)


def _digit_room(strip: np.ndarray, unit: float = 16.0) -> tuple[float, float]:
    """Staff spaces above and below the staff that hold print of this bar (a triplet digit must not be cut off)."""
    rows = np.nonzero((strip < 0.62 * np.percentile(strip, 85)).sum(1) >= 3)[0]
    if not len(rows):
        return 3.2, 3.2
    return max(3.2, ABOVE - rows[0] / unit + 0.4), max(3.2, rows[-1] / unit - ABOVE - 4 + 0.4)


def bar_length(m: ET.Element) -> int:
    """Length of a bar, in the units of its durations."""
    t = end = 0
    for e in m:
        if e.tag in ("backup", "forward"):
            t += int(e.findtext("duration")) * (1 if e.tag == "forward" else -1)
        elif e.tag == "note" and e.find("grace") is None and e.find("chord") is None:
            t += int(e.findtext("duration") or 0)
        end = max(end, t)
    return end


def _balanced(m: ET.Element) -> bool:
    """No slur, tie or tuplet that starts or ends in another bar: its label would be cut in two."""
    for path in ("notations/slur", "tie", "notations/tuplet"):
        kinds = [e.get("type") for n in m.findall("note") for e in n.findall(path)]
        if kinds.count("start") != kinds.count("stop"):
            return False
    return True


def cut_staff(gray: np.ndarray, staff: sf.FoundStaff, measures: list[ET.Element], source: str, book: int, good: list[bool] | None = None,
              places: list[float] | None = None) -> list[dict]:
    """
    The bars of one staff: picture, label and key. Every staff begins with a printed clef and key, so `measures[0]` must
    name them even where the MusicXML of a page does not repeat them. `good` marks the bars whose label can be trusted; `places` are the x
    of the bar lines as a model saw them, to check the cuts. Empty list if the cuts are not certain.
    """
    if measures[0].find("attributes/clef") is None or measures[0].find("attributes/key/fifths") is None:
        raise ValueError(f"{source}: the first bar of a staff must name the printed clef and key")
    strip = flatten(gray, staff)
    edges = bar_edges(strip, len(measures))
    if edges is None or widths_fit(edges, measures) > 1.6 or edges[1] < 8 * 16:
        return []
    if places is not None:
        x0, k = max(0, int(staff.x0 - 2.5 * staff.unit)), 16.0 / staff.unit
        seen = [(p - x0) * k / 16 for p in places]
        if len(seen) not in (len(measures), len(measures) - 1):
            return []
        off = np.array([e / 16 - p for e, p in zip(edges[1:], seen)])  # models look a little to the left of a bar line
        if off.min() < -2.5 or off.max() > 6.5 or np.abs(off - np.median(off)).max() > 3.5:
            return []
    elif any(m.find("barline/repeat") is not None for m in measures):
        return []  # bar lines next to dots are cut wrongly now and then
    out, divisions, fifths = [], 1, 0
    for i, m in enumerate(measures):
        divisions = int(m.findtext("attributes/divisions") or divisions)
        fifths = int(m.findtext("attributes/key/fifths") or fifths)
        label = copy.deepcopy(m)
        exact = True
        for d in label.iter("duration"):
            v = F(int(d.text) * DIVISIONS, divisions)
            exact &= v.denominator == 1
            d.text = str(int(v))
        for a in label.findall("attributes"):
            for d in a.findall("divisions"):
                a.remove(d)
            if len(a) == 0:
                label.remove(a)
        for p in label.findall("print"):
            label.remove(p)
        if not exact or not _balanced(m) or (good is not None and not good[i]) or m.find("barline/repeat") is not None:
            continue
        length = bar_length(label)
        time = label.find("attributes/time")
        if time is not None and F(length, 4 * DIVISIONS) != F(int(time.findtext("beats")), int(time.findtext("beat-type"))):
            continue
        a = _line_end(strip, edges[i])[1] + 2 if i else 0
        b = min(_line_end(strip, edges[i + 1])[1] + 1, _last_ink(strip) + 1)
        room = _note_room(label)
        if label.find(".//time-modification") is not None:
            room = tuple(max(p) for p in zip(room, _digit_room(strip[:, a:b])))
        style = m.findtext("barline/bar-style")
        out.append({"picture": strip[:, a:b], "room": room, "last": b - a > 0 and (style not in (None, "regular") or i + 1 == len(measures)), "label": label, "fifths": fifths, "length": length, "meter": time is not None,
                    "index": i, "first": i == 0, "source": source, "book": book, "onsets": onsets(m),
                    "triplet": m.find(".//time-modification") is not None, "rest": m.find(".//rest") is not None})
    return out


def join(bars: list[dict], rng, unit: float = 14.0) -> tuple[np.ndarray, ET.Element]:
    """A new staff: `bars[0]` starts a real staff (clef, key), the others follow. Returns picture and label."""
    top = min(ABOVE, max([rng.gauss(5.0, 1.0), *(b["room"][0] for b in bars)]))
    low = min(ABOVE, max([rng.gauss(5.0, 1.0), *(b["room"][1] for b in bars)]))
    tones = [float(np.percentile(b["picture"], 90)) for b in bars]
    pieces = [np.clip(b["picture"].astype(np.float32) * (max(tones) / max(1.0, t)), 0, 255) for b, t in zip(bars, tones)]
    strip = np.hstack(pieces)[int((ABOVE - top) * 16):int((ABOVE + 4 + low) * 16)]
    k = unit / 16
    picture = cv2.resize(strip.astype(np.uint8), None, fx=k * rng.uniform(0.94, 1.06), fy=k, interpolation=cv2.INTER_AREA)
    pad = int(round(unit))
    picture = cv2.copyMakeBorder(picture, 0, 0, 0, pad, cv2.BORDER_CONSTANT, value=int(max(tones)))
    root = ET.Element("score-partwise", {"version": "4.0"})
    ET.SubElement(ET.SubElement(ET.SubElement(root, "part-list"), "score-part", {"id": "P1"}), "part-name").text = ""
    part = ET.SubElement(root, "part", {"id": "P1"})
    for i, b in enumerate(bars, 1):
        m = copy.deepcopy(b["label"])
        m.set("number", str(i))
        if i == 1:
            a = m.find("attributes")
            if a is None:
                a = ET.Element("attributes")
                m.insert(0, a)
            d = ET.Element("divisions")
            d.text = str(DIVISIONS)
            a.insert(0, d)
            a[:] = sorted(a, key=lambda e: ("divisions", "key", "time", "clef").index(e.tag))
        part.append(m)
    return picture, root


def save_bars(bars: list[dict], path: str) -> None:
    """Pictures as PNG, so that a thousand bars take a few megabytes."""
    with open(path, "wb") as f:
        pickle.dump([{**b, "picture": cv2.imencode(".png", b["picture"])[1].tobytes(), "label": ET.tostring(b["label"])} for b in bars], f)


def load_bars(path: str) -> list[dict]:
    with open(path, "rb") as f:
        return [{**b, "picture": cv2.imdecode(np.frombuffer(b["picture"], np.uint8), cv2.IMREAD_GRAYSCALE), "label": ET.fromstring(b["label"])}
                for b in pickle.load(f)]
