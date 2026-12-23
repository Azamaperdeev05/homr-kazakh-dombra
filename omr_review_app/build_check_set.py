#!/usr/bin/env python3
"""
Pick hard staves from real archive pages for the bar-by-bar check page (/check).

Every bar is stored as a picture cut from the scan, the reading of the model drawn as notes, and the different
readings of older models. A musician only marks the bars that are wrong. Half of the pages become a test set of hard
real staves ("exam"), the other half may be used for training ("train"); a page is never in both.

Run from the repository root (reads saved predictions, no model and no GPU needed):
  DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib uvx --python 3.12 --with verovio --with pillow --with numpy \\
      python omr_review_app/build_check_set.py
"""

from __future__ import annotations

import copy
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
BENCH = os.path.join(REPO, "benchmarks", "synthetic_kuis")
OUT = os.path.join(HERE, "check")
MAIN, OTHERS = "real_v13_heal", ("real_v8", "real_v13", "real_v7", "real_homr_flags")
SKIP_PAGES = {"k3053": "voice and dombra", "k0533": "not a plain staff"}
STAVES = 40
sys.path.insert(0, BENCH)
import score_kuis as sk  # noqa: E402


def systems(path: str) -> list[list[tuple[ET.Element, dict]]]:
    """Bars grouped by printed line; every bar with the clef, key, divisions and meter it needs to stand alone."""
    part = ET.parse(path).getroot().find("part")
    state: dict[str, ET.Element | None] = {"divisions": None, "key": None, "clef": None}
    out: list[list[tuple[ET.Element, dict]]] = []
    for m in part.findall("measure"):
        p = m.find("print")
        if not out or (p is not None and "yes" in (p.get("new-system"), p.get("new-page"))):
            out.append([])
        time = None
        for a in m.findall("attributes"):
            for tag in state:
                if a.find(tag) is not None:
                    state[tag] = a.find(tag)
            time = a.find("time") if a.find("time") is not None else time
        out[-1].append((m, {**state, "time": time}))
    return out


def alone(measure: ET.Element, state: dict) -> str:
    root = ET.Element("score-partwise", {"version": "4.0"})
    ET.SubElement(ET.SubElement(ET.SubElement(root, "part-list"), "score-part", {"id": "P1"}), "part-name").text = ""
    m = copy.deepcopy(measure)
    for tag in ("attributes", "print"):
        for el in m.findall(tag):
            m.remove(el)
    m.set("number", "1")
    a = ET.Element("attributes")
    for tag in ("divisions", "key", "time", "clef"):
        if state.get(tag) is not None:
            a.append(copy.deepcopy(state[tag]))
    m.insert(0, a)
    ET.SubElement(root, "part", {"id": "P1"}).append(m)
    return ET.tostring(root, encoding="unicode")


def draw(tk, xml: str) -> str:
    tk.loadData(xml)
    svg = tk.renderToSVG(1)
    return re.sub(r"<\?xml[^>]*>|<!--.*?-->|<desc>.*?</desc>", "", svg, flags=re.S).strip()


def sound(bar: dict) -> list[list[float]]:
    return [[round(float(o), 4), m, round(float(d), 4)] for (o, m, d), n in sorted(bar["notes"].items(), key=lambda x: (x[0][0], x[0][1])) for _ in range(n)]


def staff_marks(tokens: list) -> list[dict]:
    """Per printed line: x of the bar lines and the y range of the notes on the scan."""
    out = [{"bars": [], "x": [], "y": []}]
    for rhythm, pitch, *_rest, xy in tokens:
        if rhythm == "newline":
            out.append({"bars": [], "x": [], "y": []})
        elif xy:
            if "barline" in rhythm or "repeat" in rhythm:
                out[-1]["bars"].append(xy[0])
            elif rhythm.startswith(("note", "rest", "clef")):
                out[-1]["x"].append(xy[0])
                out[-1]["y"].append(xy[1])
    return [s for s in out if s["x"]]


def main() -> None:
    import verovio

    tk = verovio.toolkit()
    tk.setOptions({"breaks": "none", "scale": 45, "adjustPageHeight": True, "adjustPageWidth": True, "svgViewBox": True, "svgRemoveXlink": True,
                   "header": "none", "footer": "none", "pageMarginTop": 20, "pageMarginBottom": 20, "pageMarginLeft": 10, "pageMarginRight": 10})
    with open(os.path.join(BENCH, "pred", MAIN, "tokens.json"), encoding="utf-8") as f:
        dump = json.load(f)
    per_page = Counter(os.path.basename(t["image"]) for t in dump)
    with open(os.path.join(REPO, "omr_pipeline", "repo_cache", "data.json"), encoding="utf-8") as f:
        info = {i["id"]: i for i in json.load(f)["items"]}

    found = []
    for t in dump:
        page = re.search(r"real_(k\d+)", t["image"])[1]
        if per_page[os.path.basename(t["image"])] != 1 or page in SKIP_PAGES:
            continue
        path = os.path.join(BENCH, "pred", MAIN, f"real_{page}.musicxml")
        lines, bars, marks = systems(path), sk.read_bars(path), staff_marks(t["symbols"])
        if len(lines) != len(marks) or sum(map(len, lines)) != len(bars):
            continue
        others = []
        for v in OTHERS:
            p = os.path.join(BENCH, "pred", v, f"real_{page}.musicxml")
            if os.path.isfile(p):
                ob = sk.read_bars(p)
                flat = [b for line in systems(p) for b in line]
                others.append((dict((a, b) for a, b in sk.align(bars, ob) if a is not None and b is not None), ob, flat))
        first = 0
        for k, (line, mark) in enumerate(zip(lines, marks)):
            ids = range(first, first + len(line))
            first += len(line)
            if not 2 <= len(line) <= 8 or len(mark["bars"]) not in (len(line), len(line) - 1):
                continue
            items, hard, agree = [], 0, 0
            for i, (m, state) in zip(ids, line):
                readings, votes = {}, Counter()
                for pair, ob, flat in others:
                    j = pair.get(i)
                    if j is None or len(flat) != len(ob):
                        continue
                    key = frozenset(ob[j]["notes"].items())
                    votes[key] += 1
                    readings.setdefault(key, (ob[j], flat[j][0]))
                own = frozenset(bars[i]["notes"].items())
                alts = sorted((x for x in readings if x != own and x), key=lambda x: (-readings[x][0]["fits"], -votes[x]))[:3]
                doubt = (2 + (not bars[i]["fits"])) if alts else 0  # where every model agrees there is little to learn
                hard += doubt
                agree += votes[own] > 0
                items.append((i, m, state, [readings[x] for x in alts], doubt))
            if hard and agree >= 0.4 * len(line):  # a staff read as garbage teaches nothing
                found.append({"page": page, "line": k, "bars": items, "mark": mark, "hard": hard / len(line), "all": bars})
    found.sort(key=lambda s: -s["hard"])
    chosen, used = [], Counter()
    for limit in (1, 2):
        for s in found:
            if len(chosen) < STAVES and used[s["page"]] < limit and s not in chosen:
                chosen.append(s)
                used[s["page"]] += 1
    pages = sorted(used)
    role = {p: ("exam" if n % 2 == 0 else "train") for n, p in enumerate(sorted(pages, key=lambda p: (-used[p], p)))}

    os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
    for old in glob.glob(os.path.join(OUT, "img", "*.png")):
        os.remove(old)
    queue = []
    with tempfile.TemporaryDirectory() as tmp:
        scans = {}
        for p in pages:
            pdf = glob.glob(os.path.join(REPO, "omr_pipeline", "repo_cache", "pdfs", f"{p[1:]}_*.pdf"))[0]
            subprocess.run(["pdftoppm", "-r", "300", "-f", "1", "-l", "1", "-singlefile", "-gray", "-png", pdf, os.path.join(tmp, p)], check=True)
            scans[p] = Image.open(os.path.join(tmp, p + ".png")).convert("L")
        for s in sorted(chosen, key=lambda s: (s["hard"] < 0.5, s["page"], s["line"])):
            im, mark = scans[s["page"]], s["mark"]
            sid = f"{s['page']}_s{s['line'] + 1:02d}"
            pad = min(105, max(80, int((max(mark["y"]) - min(mark["y"])) * 0.5)))
            top, bottom = max(0, int(min(mark["y"]) - pad)), min(im.height, int(max(mark["y"]) + pad))
            left, right = max(0, int(min(mark["x"]) - 70)), min(im.width, int(max(mark["x"] + mark["bars"]) + 70))
            im.crop((left, top, right, bottom)).save(os.path.join(OUT, "img", f"{sid}.png"), optimize=True)
            edges = [left, *[int(x) for x in mark["bars"]]]
            if len(edges) == len(s["bars"]):
                edges.append(right)
            out_bars = []
            for n, (i, m, state, alts, doubt) in enumerate(s["bars"]):
                a, b = max(left, edges[n] - (0 if n == 0 else 26)), min(right, edges[n + 1] + 26)
                name = f"{sid}_b{n + 1:02d}.png"
                im.crop((a, top, b, bottom)).save(os.path.join(OUT, "img", name), optimize=True)
                xml = alone(m, state)
                out_bars.append({
                    "img": name, "x": [a - left, b - left], "doubt": doubt, "svg": draw(tk, xml), "xml": xml, "sound": sound(s["all"][i]),
                    "alts": [{"svg": draw(tk, x), "xml": x, "sound": sound(bar)} for bar, el in alts for x in [alone(el, state)]],
                })
            it = info.get(int(s["page"][1:]), {})
            queue.append({"id": sid, "role": role[s["page"]], "title": it.get("t", s["page"]), "author": it.get("a", ""), "book": it.get("c", ""),
                          "line": s["line"] + 1, "img": f"{sid}.png", "bars": out_bars})
    with open(os.path.join(OUT, "queue.json"), "w", encoding="utf-8") as f:
        json.dump(queue, f, ensure_ascii=False)
    print(len(found), "candidate staves on", len({s["page"] for s in found}), "pages; chosen", len(queue), Counter(q["role"] for q in queue),
          "bars", sum(len(q["bars"]) for q in queue), "with another reading", sum(bool(b["alts"]) for q in queue for b in q["bars"]))


if __name__ == "__main__":
    main()
