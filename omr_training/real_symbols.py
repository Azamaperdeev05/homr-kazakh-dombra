#!/usr/bin/env python3
"""
Grace notes cut out of real Kazakh book scans, and pasting them into staves (v15).

Engraving programs draw grace notes far cleaner than old print, so synthetic ones taught the model nothing: v13 reads 94%
of those and a fifth of the real ones. Here the printed shapes themselves are reused. Pages of the locked test and of
the hard exam are never a source. Only numpy and OpenCV.
"""

from __future__ import annotations

import glob
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CUTOUT_DIR = os.path.join(HERE, "real_symbols", "grace")
TOP_LINE_RANK = 5 * 7 + 3  # F5 lies on the top line of a treble staff
STEPS = "CDEFGAB"


def pitch_rank(name: str) -> int:
    """C4 -> 28; accidentals do not matter."""
    return int(name[-1]) * 7 + STEPS.index(name[0])


def without_staff_lines(ink: np.ndarray, tops: np.ndarray, unit: float) -> np.ndarray:
    """`ink` is boolean, `tops[x]` the y of the top line. Erases line pixels where nothing else crosses the line."""
    out, h = ink.copy(), ink.shape[0]
    thick = max(2, int(round(unit * 0.30)))
    for x in range(ink.shape[1]):
        col = ink[:, x]
        for k in range(5):
            y = int(round(tops[x] + k * unit))
            near = [q for q in range(max(0, y - 2), min(h, y + 3)) if col[q]]
            if not near:
                continue
            a = b = near[len(near) // 2]
            while a > 0 and col[a - 1]:
                a -= 1
            while b < h - 1 and col[b + 1]:
                b += 1
            if b - a + 1 <= thick:
                out[a:b + 1, x] = False
    return out


def cut_grace(gray: np.ndarray, x: float, y: float, tops: np.ndarray, unit: float, rank: int) -> dict | None:
    """
    The printed grace note near (x, y) as an ink picture (255 = full ink) with the centre of its head, or None if it
    touches other print. `rank` is its pitch, which fixes the height of the head.
    """
    paper = cv2.blur(gray, (int(unit * 4) | 1,) * 2).astype(np.float32)
    dark = np.clip((paper - gray) / np.maximum(paper, 1), 0, 1)
    ink = without_staff_lines(gray < np.minimum(paper * 0.72, 150), tops, unit)
    joined = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, label, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    head_y = tops[int(np.clip(x, 0, len(tops) - 1))] + (TOP_LINE_RANK - rank) * unit / 2
    r = int(unit * 0.9)
    y0, x0 = max(0, int(head_y) - r), max(0, int(x) - int(1.4 * unit))
    window = label[y0:int(head_y) + r, x0:int(x) + int(1.4 * unit)]
    best = None
    for i in set(np.unique(window)) - {0}:
        left, top, w, hh, area = stats[i]
        if not (0.7 * unit <= w <= 2.3 * unit and 1.3 * unit <= hh <= 4.2 * unit and area >= 0.35 * unit * unit):
            continue
        low = top + hh  # the head hangs at the lower end of a stem-up grace note
        if abs(low - (head_y + 0.35 * unit)) > 0.8 * unit:
            continue
        score = abs(left + w / 2 - x) + abs(low - head_y)
        if best is None or score < best[0]:
            best = (score, i, left, top, w, hh)
    if best is None:
        return None
    _, i, left, top, w, hh = best
    mask = (label[top:top + hh, left:left + w] == i)
    alpha = (np.clip(dark[top:top + hh, left:left + w] * 1.6, 0, 1) * mask * 255).astype(np.uint8)
    part = np.argwhere(mask & (np.arange(top, top + hh)[:, None] > head_y - 0.5 * unit))
    if len(part) < 0.1 * unit * unit:
        return None
    return {"alpha": alpha, "head": (float(np.median(part[:, 1])), float(head_y - top)), "unit": float(unit)}


def save_cutouts(items: list[dict], folder: str = CUTOUT_DIR) -> None:
    os.makedirs(folder, exist_ok=True)
    index = []
    for i, it in enumerate(items):
        name = f"g{i:03d}.png"
        cv2.imwrite(os.path.join(folder, name), 255 - it["alpha"])
        index.append({"file": name, "head": [round(v, 2) for v in it["head"]], "unit": round(it["unit"], 2), "page": it["page"]})
    with open(os.path.join(folder, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=0)


def load_cutouts(folder: str = CUTOUT_DIR) -> list[dict]:
    with open(os.path.join(folder, "index.json"), encoding="utf-8") as f:
        index = json.load(f)
    return [{**it, "alpha": 255 - cv2.imread(os.path.join(folder, it["file"]), cv2.IMREAD_GRAYSCALE)} for it in index]


# --- pasting -----------------------------------------------------------------------------------------------------

def vary(cut: dict, unit: float, rng) -> tuple[np.ndarray, float, float]:
    """A cut-out scaled to the staff, a little thinner, thicker, narrower or broken. Returns ink (0..1) and head x, y."""
    k = unit / cut["unit"] * rng.uniform(0.85, 1.15)
    kx = k * rng.uniform(0.9, 1.1)
    a = cv2.resize(cut["alpha"], None, fx=kx, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC).astype(np.float32) / 255
    r = rng.random()
    if r < 0.15:
        a = cv2.dilate(a, np.ones((2, 2), np.uint8))
    elif r < 0.3 and unit > 11:
        a = cv2.erode(a, np.ones((2, 1), np.uint8))
    if rng.random() < 0.2:  # worn print
        a = a * (cv2.resize(np.array([[rng.random() for _ in range(6)] for _ in range(8)], np.float32), a.shape[::-1]) > 0.18)
    return np.clip(a, 0, 1), cut["head"][0] * kx, cut["head"][1] * k


def paste(gray: np.ndarray, ink: np.ndarray, x: int, y: int) -> None:
    """Print `ink` (0..1) with its top left corner at (x, y), in the tone of the picture, in place."""
    h, w = gray.shape
    y0, x0, y1, x1 = max(0, y), max(0, x), min(h, y + ink.shape[0]), min(w, x + ink.shape[1])
    if y1 <= y0 or x1 <= x0:
        return
    part, a = gray[y0:y1, x0:x1].astype(np.float32), ink[y0 - y:y1 - y, x0 - x:x1 - x]
    tone = float(np.percentile(gray, 1.5))
    if float(((gray > 40) & (gray < 215)).mean()) < 0.03:  # a black and white scan stays black and white
        a = (a > 0.45).astype(np.float32)
    gray[y0:y1, x0:x1] = np.clip(np.minimum(part, part * (1 - a) + tone * a), 0, 255).astype(np.uint8)


def draw_slur(gray: np.ndarray, x0: float, y0: float, x1: float, y1: float, unit: float, rng) -> None:
    """A small slur under two note heads."""
    t = np.linspace(0, 1, 40)
    sag = unit * rng.uniform(0.35, 0.8)
    xs, ys = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t + 4 * sag * t * (1 - t)
    layer = np.zeros(gray.shape, np.float32)
    thick = max(1.0, unit * rng.uniform(0.1, 0.2))
    for i in range(39):
        w = max(1, int(round(thick * (0.4 + 2.4 * t[i] * (1 - t[i])))))
        cv2.line(layer, (int(xs[i]), int(ys[i])), (int(xs[i + 1]), int(ys[i + 1])), 1.0, w, cv2.LINE_AA)
    top, bottom = int(max(0, min(ys) - 4)), int(min(gray.shape[0], max(ys) + 5))
    left, right = int(max(0, x0 - 4)), int(min(gray.shape[1], x1 + 5))
    if bottom > top and right > left:
        paste(gray, layer[top:bottom, left:right], left, top)


def token_chords(symbols: list) -> list[list[dict]]:
    """Bars of [{rank set, x, y of the top note}] from homr's symbols; grace notes and rests are left out."""
    bars, joined = [[]], False
    for rhythm, pitch, _lift, _art, _slur, _pos, xy in symbols:
        if rhythm == "chord":
            joined = True
            continue
        if "barline" in rhythm or "repeat" in rhythm:
            bars[-1].append({"bar": True, "x": xy[0] if xy else None})
            bars.append([])
        elif rhythm.startswith("note") and "G" not in rhythm and len(pitch) > 1 and xy:
            r = pitch_rank(pitch)
            if joined and bars[-1] and "ranks" in bars[-1][-1]:
                bars[-1][-1]["ranks"].add(r)
                bars[-1][-1]["xs"].append(xy[0])
            else:
                bars[-1].append({"ranks": {r}, "xs": [xy[0]]})
        elif rhythm.startswith("rest") and xy and not joined:
            bars[-1].append({"rest": True, "xs": [xy[0]]})
        joined = False
    return [b for b in bars if b]


def score_onsets(part) -> list[dict]:
    """For every bar of a MusicXML part: onset -> {ranks, note elements}. Grace notes are left out."""
    out = []
    for m in part.findall("measure"):
        t = last = 0
        onsets: dict[int, dict] = {}
        for el in m:
            if el.tag in ("backup", "forward"):
                t += int(el.findtext("duration")) * (1 if el.tag == "forward" else -1)
            elif el.tag == "note" and el.find("grace") is None:
                if el.find("chord") is None:
                    last = t
                    t += int(el.findtext("duration") or 0)
                p = el.find("pitch")
                o = onsets.setdefault(last, {"ranks": set(), "els": []})
                o["els"].append(el)
                if p is not None:
                    o["ranks"].add(int(p.findtext("octave")) * 7 + STEPS.index(p.findtext("step")))
        out.append({"measure": m, "onsets": [onsets[k] for k in sorted(onsets)], "graces": sum(1 for _ in m.iter("grace"))})
    return out


def _grace_element(rank: int, alter: int, voice: str, slur: bool):
    import xml.etree.ElementTree as ET

    n = ET.Element("note")
    ET.SubElement(n, "grace", {"slash": "yes"})
    p = ET.SubElement(n, "pitch")
    ET.SubElement(p, "step").text = STEPS[rank % 7]
    if alter:
        ET.SubElement(p, "alter").text = str(alter)
    ET.SubElement(p, "octave").text = str(rank // 7)
    ET.SubElement(n, "voice").text = voice
    ET.SubElement(n, "type").text = "eighth"
    ET.SubElement(n, "stem").text = "up"
    if slur:
        ET.SubElement(ET.SubElement(n, "notations"), "slur", {"type": "stop", "number": "5"})
    return n


def add_real_graces(gray: np.ndarray, part, symbols: list, cuts: list[dict], tops: np.ndarray, unit: float, rng, key_alters, share: float) -> int:
    """
    Paste grace notes between the notes of a staff and write them into its label, both in place. `share` is the chance
    per gap that is wide enough. Bars whose reading does not match the label are left alone. Returns how many.
    """
    import xml.etree.ElementTree as ET

    bars, read = score_onsets(part), token_chords(symbols)
    if len(bars) != len(read):
        return 0
    ink = without_staff_lines(gray < np.minimum(cv2.blur(gray, (int(unit * 4) | 1,) * 2) * 0.72, 150), tops, unit)
    added, fifths, style = 0, 0, rng.sample(cuts, min(len(cuts), rng.choice([1, 1, 2, 3])))
    for bar, chords in zip(bars, read):
        fifths = int(bar["measure"].findtext("attributes/key/fifths") or fifths)
        notes = [c for c in chords if "xs" in c]
        if len(notes) != len(bar["onsets"]) or any(c.get("ranks", set()) != o["ranks"] for c, o in zip(notes, bar["onsets"])):
            continue
        end = next((c["x"] for c in chords if c.get("bar")), None)
        for i, (chord, onset) in enumerate(zip(notes, bar["onsets"])):
            after = min(notes[i + 1]["xs"]) if i + 1 < len(notes) else end
            if after is None or not onset["ranks"] or rng.random() > share:
                continue
            x_here, gap = max(chord["xs"]), after - max(chord["xs"])
            if gap < 2.7 * unit:
                continue
            rank = max(onset["ranks"]) + rng.choice([0, 1, 1, 1, 2, -1])
            shape, hx, hy = vary(rng.choice(style), unit, rng)
            for _try in range(4):
                x = x_here + gap * rng.uniform(0.42, 0.66)
                x = min(x, after - 1.0 * unit - (shape.shape[1] - hx))
                x = max(x, x_here + 1.15 * unit + hx)
                y = tops[int(np.clip(x, 0, len(tops) - 1))] + (TOP_LINE_RANK - rank) * unit / 2
                left, top = int(round(x - hx)), int(round(y - hy))
                under = ink[max(0, top):top + shape.shape[0], max(0, left):left + shape.shape[1]]
                fits = top >= 0 and top + shape.shape[0] < gray.shape[0] and x + shape.shape[1] - hx < after - 0.5 * unit
                if fits and under.size and float(under.mean()) < 0.10:
                    break
            else:
                continue
            first = next((e for e in onset["els"] if e.find("chord") is None and (e.findtext("voice") or "1") == "1"), onset["els"][0])
            voice = first.findtext("voice") or "1"
            nxt = bar["onsets"][i + 1]["els"] if i + 1 < len(bar["onsets"]) else []
            target = next((e for e in nxt if e.find("chord") is None and (e.findtext("voice") or "1") == voice), None)
            if nxt and target is None:
                continue
            slur = rng.random() < 0.6 and first.find("notations/slur") is None and first.find("rest") is None
            paste(gray, shape, left, top)
            if slur:
                y_here = tops[int(np.clip(x_here, 0, len(tops) - 1))] + (TOP_LINE_RANK - max(onset["ranks"])) * unit / 2
                draw_slur(gray, x_here + 0.3 * unit, y_here + 0.7 * unit, x - 0.1 * unit, y + 0.6 * unit, unit, rng)
                notations = first.find("notations")
                if notations is None:
                    notations = ET.SubElement(first, "notations")
                ET.SubElement(notations, "slur", {"type": "start", "number": "5"})
            alter = key_alters.get(fifths, {}).get(STEPS[rank % 7], 0)
            grace, m = _grace_element(rank, alter, voice, slur), bar["measure"]
            if target is not None:
                m.insert(list(m).index(target), grace)
            else:  # after the last note of its voice
                last = [e for e in m if e.tag == "note" and (e.findtext("voice") or "1") == voice][-1]
                m.insert(list(m).index(last) + 1, grace)
            added += 1
    return added
