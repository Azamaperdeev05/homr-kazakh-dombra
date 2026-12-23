#!/usr/bin/env python3
"""
Score models on the 20 hard real staves of the exam half (82 readable bars from pages no model was trained on), and
export the training half as gold staves.

  python3 omr_review_app/check/exam.py real_v13 real_v13_fixed ...     folders in benchmarks/synthetic_kuis/pred
  uvx --with pillow python omr_review_app/check/exam.py --export       writes train_gold/ (images, musicxml, manifest)
"""
from __future__ import annotations

import copy
import json
import os
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PRED = os.path.join(REPO, "benchmarks", "synthetic_kuis", "pred")
BASE = "real_v13_heal"  # the reading shown on the check page
sys.path[:0] = [HERE, os.path.join(REPO, "benchmarks", "synthetic_kuis")]
import score_kuis as sk  # noqa: E402
import truth  # noqa: E402
from second_look import errors  # noqa: E402

DIVISIONS = 24
METER_FIX = {("k2286_s01", 4): (5, 8), ("k0229_s04", 2): (7, 8)}
# all bars legible and either read right or corrected in truth.py
TRAIN = ("k1801_s05", "k1801_s08", "k0229_s04", "k0229_s07", "k0309_s02", "k0309_s09", "k1214_s02", "k1580_s01", "k1580_s02",
         "k2263_s05", "k2263_s07", "k3259_s06", "k3259_s07", "k2286_s01")


def lines(root: ET.Element) -> list[list[tuple[int, ET.Element]]]:
    out: list[list[tuple[int, ET.Element]]] = []
    for i, m in enumerate(root.find("part").findall("measure")):
        p = m.find("print")
        if not out or (p is not None and "yes" in (p.get("new-system"), p.get("new-page"))):
            out.append([])
        out[-1].append((i, m))
    return out


def queue() -> list[dict]:
    with open(os.path.join(HERE, "queue.json"), encoding="utf-8") as f:
        return json.load(f)


def exam_pages() -> dict[str, tuple[list[dict], list[tuple[int, str, int | None]]]]:
    """page -> (true bars of the whole page for alignment, [(bar index, key, grace count or None)])"""
    wrong, out = errors(), {}
    for x in queue():
        if x["role"] != "exam":
            continue
        page = x["id"][:5]
        path = os.path.join(PRED, BASE, f"real_{page}.musicxml")
        if page not in out:
            bars = sk.read_bars(path)
            for b in bars:
                b["notes"] = Counter(set(b["notes"]))
            out[page] = (bars, [])
        bars, wanted = out[page]
        for k, (i, _) in enumerate(lines(ET.parse(path).getroot())[x["line"] - 1], 1):
            key = f"{x['id']}:{k}"
            if key in truth.UNREADABLE:
                continue
            assert (x["id"], k) not in wrong or key in truth.TRUTH, key
            if key in truth.TRUTH:
                bars[i]["notes"], graces = truth.notes(truth.TRUTH[key])
            else:
                graces = sum(bars[i]["grace"].values())
            wanted.append((i, key, graces))
    return out


def score(folder: str) -> dict:
    r, rows = Counter(), {}
    for page, (gold, wanted) in exam_pages().items():
        path = os.path.join(PRED, folder, f"real_{page}.musicxml")
        pred = sk.read_bars(path) if os.path.isfile(path) else []
        for b in pred:
            b["notes"] = Counter(set(b["notes"]))
        pair = {g: p for g, p in sk.align(gold, pred) if g is not None}
        for i, key, graces in wanted:
            p = pred[pair[i]] if pair.get(i) is not None else None
            ok = p is not None and p["notes"] == gold[i]["notes"]
            r["bars"] += 1
            r["ok"] += ok
            r["gold"] += sum(gold[i]["notes"].values())
            r["pred"] += sum(p["notes"].values()) if p else 0
            r["hit"] += sum((gold[i]["notes"] & p["notes"]).values()) if p else 0
            r["graces"] += graces
            r["graces_read"] += min(graces, sum(p["grace"].values())) if p else 0
            rows[key] = ok
    return {"bars": r["bars"], "bars_ok": r["ok"], "bars_ok_pct": round(100 * r["ok"] / r["bars"], 1),
            "note_f1": round(200 * r["hit"] / (r["gold"] + r["pred"]), 1), "graces": f"{r['graces_read']}/{r['graces']}", "rows": rows}


def compare(a: dict, b: dict, n: int = 10000) -> str:
    """Bootstrap over pages of the difference in bars read right (b - a), percentage points."""
    pages = sorted({k[:5] for k in a["rows"]})
    per = {p: [(a["rows"][k], b["rows"][k]) for k in a["rows"] if k[:5] == p] for p in pages}
    rng, out = random.Random(0), []
    for _ in range(n):
        s = [z for p in (rng.choice(pages) for _ in pages) for z in per[p]]
        out.append(100 * sum(y - x for x, y in s) / len(s))
    out.sort()
    return f"{b['bars_ok_pct'] - a['bars_ok_pct']:+.1f} [{out[int(.025 * n)]:+.1f}; {out[int(.975 * n)]:+.1f}]"


def export() -> None:
    from PIL import Image

    wrong, out = errors(), os.path.join(HERE, "train_gold")
    for d in ("images", "musicxml"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    rows = []
    for x in queue():
        if x["id"] not in TRAIN:
            continue
        assert x["role"] == "train"
        root = ET.parse(os.path.join(PRED, BASE, f"real_{x['id'][:5]}.musicxml")).getroot()
        state = {"divisions": None, "key": None, "clef": None}
        new = ET.Element("score-partwise", {"version": "4.0"})
        ET.SubElement(ET.SubElement(ET.SubElement(new, "part-list"), "score-part", {"id": "P1"}), "part-name").text = ""
        part = ET.SubElement(new, "part", {"id": "P1"})
        for n, line in enumerate(lines(root), 1):
            for k, (_, m) in enumerate(line, 1):
                for a in m.findall("attributes"):
                    for tag in state:
                        state[tag] = a.find(tag) if a.find(tag) is not None else state[tag]
                if n != x["line"]:
                    continue
                key, m = f"{x['id']}:{k}", copy.deepcopy(m)
                for d in m.iter("duration"):  # one scale for the whole staff, fine enough for triplets
                    d.text = str(int(d.text) * DIVISIONS // int(state["divisions"].text))
                for a in m.findall("attributes"):
                    for d in a.findall("divisions"):
                        a.remove(d)
                for p in m.findall("print"):
                    m.remove(p)
                if key in truth.TRUTH:
                    fixed = truth.measure(truth.TRUTH[key], DIVISIONS)
                    at = min([i for i, e in enumerate(m) if e.tag in ("note", "backup", "forward")], default=len(m))
                    for e in [e for e in m if e.tag in ("note", "backup", "forward")]:
                        m.remove(e)
                    for i, e in enumerate(fixed):
                        m.insert(at + i, e)
                else:
                    assert (x["id"], k) not in wrong, key
                a = m.find("attributes")
                if k == 1:
                    time = a.find("time") if a is not None else None
                    if a is not None:
                        m.remove(a)
                    a = ET.Element("attributes")
                    ET.SubElement(a, "divisions").text = str(DIVISIONS)
                    a.append(copy.deepcopy(state["key"]))
                    if time is not None:
                        a.append(time)
                    a.append(copy.deepcopy(state["clef"]))
                    m.insert(0, a)
                if (x["id"], k) in METER_FIX:
                    b, t = METER_FIX[x["id"], k]
                    a.find("time/beats").text, a.find("time/beat-type").text = str(b), str(t)
                m.set("number", str(k))
                part.append(m)
        ET.ElementTree(new).write(os.path.join(out, "musicxml", x["id"] + ".musicxml"), encoding="utf-8", xml_declaration=True)
        with Image.open(os.path.join(HERE, "img", x["img"])) as im:
            im.convert("RGB").resize((1400, round(im.height * 1400 / im.width)), Image.LANCZOS).save(os.path.join(out, "images", x["id"] + ".png"))
        rows.append({"sampleId": "chk_" + x["id"], "pieceId": "chk_" + x["id"][:5], "title": x["title"],
                     "imageRelPath": f"images/{x['id']}.png", "musicxmlRelPath": f"musicxml/{x['id']}.musicxml"})
    with open(os.path.join(out, "manifest.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print("exported", len(rows), "gold staves")


if __name__ == "__main__":
    if sys.argv[1:] == ["--export"]:
        export()
    else:
        res = {v: score(v) for v in sys.argv[1:]}
        for v, z in res.items():
            print(f"{v:18s} bars right {z['bars_ok']}/{z['bars']} = {z['bars_ok_pct']}%  note F1 {z['note_f1']}  grace notes {z['graces']}"
                  + (f"  vs {sys.argv[1]}: {compare(res[sys.argv[1]], z)}" if v != sys.argv[1] else ""))
