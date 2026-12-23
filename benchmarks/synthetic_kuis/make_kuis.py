#!/usr/bin/env python3
"""
Compose 10 invented dombra kuis and engrave them as clean one-page PDFs (test only, never training).

Each kui stresses features seen in the scanned archive: two voices with opposed stems, double stops,
grace notes, triplets with an inner rest, dotted gallops, asymmetric meters, dynamics, repeated bars.
The motifs are written from scratch here, not taken from omr_training/generate_synthetic_dombra.py,
so the test does not favour models trained on that generator.

Outputs next to this file:
  gold/<id>.musicxml    what a perfect reading should return
  print/<id>.musicxml   the same notes plus bowing, fingering, tempo words and title (engraver input)
  pdf/clean/<id>.pdf    engraved page (five by MuseScore, five by Verovio)

Run: DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib uvx --python 3.12 --with verovio python make_kuis.py
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
DIV = 24  # ticks per quarter
STEPS = "CDEFGAB"
SHARPS, FLATS = "FCGDAEB", "BEADGCF"
D4, G4 = 29, 32  # open strings, counted in diatonic steps from C0

# Rhythm cells: (ticks, type, dots, tuplet, rest)
E, S, Q, H = (12, "eighth", 0, None, 0), (6, "16th", 0, None, 0), (24, "quarter", 0, None, 0), (48, "half", 0, None, 0)
ED, QD = (18, "eighth", 1, None, 0), (36, "quarter", 1, None, 0)
T8, T8R = (8, "eighth", 0, (3, 2), 0), (8, "eighth", 0, (3, 2), 1)
T16 = (4, "16th", 0, (3, 2), 0)
X16 = (4, "16th", 0, (6, 4), 0)
CELLS2 = {
    "q": [Q], "ee": [E, E], "ess": [E, S, S], "sse": [S, S, E], "ses": [S, E, S], "ssss": [S] * 4,
    "ds": [ED, S], "sd": [S, ED], "t3": [T8] * 3, "t3r": [T8, T8R, T8], "tt": [T16] * 3 + [S, S], "sx": [X16] * 6,
}
CELLS3 = {"eee": [E] * 3, "qe": [Q, E], "eq": [E, Q], "esse": [E, S, S, E], "s6": [S] * 6, "qd": [QD]}

KUIS = [
    dict(id="k01", title="ЖЕЛ ҚАНАТ", tempo="Шапшаң, шалқыта", seed=101, key=1, engraver="mscore", font="Finale Maestro",
         meters=["2/4"] * 40, cells2={"ess": 5, "ee": 4, "ssss": 2, "sse": 2}, tex={"dbl": 9, "two": 1}, center=35,
         per=5, dyn=.22, bow=.30, finger=.12, accent=.08, wear="thick"),
    dict(id="k02", title="ҚОҢЫР ДАЛА", tempo="Асықпай, салмақты", seed=102, key=-1, engraver="mscore", font="Emmentaler",
         meters=["2/4", "2/4", "2/4", "7/8", "2/4", "3/4", "2/4", "2/4"] * 4, cells2={"ee": 4, "ess": 2, "sse": 3, "sd": 2},
         cells3={"eee": 3, "esse": 2}, tex={"two": 9, "dbl": 1}, center=34, per=4, dyn=.16, bow=.25, slur=.45, grace=.10, wear="mid"),
    dict(id="k03", title="КӨК ТҰМАН", tempo="Орташа, салмақты", seed=103, key=0, engraver="verovio", font="Leipzig",
         meters=["11/8", "7/8", "5/8", "2/4", "5/8", "3/4", "9/8", "2/4"] * 4, cells2={"q": 3, "ee": 4, "ds": 1},
         cells3={"qe": 3, "eee": 3, "eq": 1}, tex={"dbl": 5, "mono": 4, "two": 2}, center=35, per=4, dyn=.10, bow=.5, slur=.2, wear="mid"),
    dict(id="k04", title="ТҰЛПАР ДҮБІРІ", tempo="Жүрдек", seed=104, key=0, engraver="mscore", font="Finale Maestro",
         meters=["2/4", "2/4", "2/4", "2/4", "3/4", "2/4", "2/4", "3/8"] * 5, cells2={"ds": 5, "sd": 4, "ee": 2, "ess": 1},
         cells3={"eee": 2, "esse": 2}, tex={"dbl": 9, "two": 2}, center=36, per=5, dyn=.10, bow=.2, wear="broken"),
    dict(id="k05", title="САРЫ САМАЛ", tempo="Асықпай, ұстамды", seed=105, key=0, engraver="verovio", font="Bravura",
         meters=["3/4", "3/4", "3/4", "2/4"] * 6, cells2={"t3": 5, "t3r": 5, "q": 2, "ee": 1}, tex={"two": 5, "dbl": 5}, center=35,
         per=3, dyn=.12, bow=.35, slur=.15, wear="thick"),
    dict(id="k06", title="АЙДЫН КӨЛ", tempo="Баяу, әнді", seed=106, key=1, engraver="mscore", font="Leland",
         meters=["4/4", "3/4", "4/4", "2/4"] * 8, cells2={"q": 5, "ee": 4, "t3": 2, "ds": 1}, tex={"mono": 5, "dbl": 5, "two": 1},
         center=36, per=4, dyn=.18, bow=.4, slur=.35, grace=.35, fermata=.05, wear="mid"),
    dict(id="k07", title="АЙ АСТЫНДА", tempo="Тез, екпінді", seed=107, key=0, engraver="verovio", font="Bravura",
         meters=["4/4", "4/4", "2/4", "4/4"] * 6, cells2={"ssss": 6, "sse": 3, "ess": 3, "ee": 2}, tex={"dbl": 8, "mono": 3}, center=39,
         per=3, dyn=.12, bow=.12, finger=.15, wear="heavy"),
    dict(id="k08", title="ЖЕЗ ҚОҢЫРАУ", tempo="Жылдам", seed=108, key=2, engraver="mscore", font="Emmentaler",
         meters=["2/4", "3/8", "2/4", "2/4", "5/8", "2/4"] * 6, cells2={"ee": 4, "ess": 3, "ssss": 2, "ses": 2},
         cells3={"eee": 3, "esse": 2, "s6": 2}, tex={"dbl": 6, "two": 3, "mono": 2}, center=36, per=5, dyn=.10, bow=.2, chroma=.22, wear="broken"),
    dict(id="k09", title="ҚЫРДАҒЫ ОТ", tempo="Екпінді, жігерлі", seed=109, key=-2, engraver="verovio", font="Leipzig",
         meters=["2/4", "2/4", "3/4", "2/4"] * 8, cells2={"ee": 5, "ess": 3, "q": 2, "sse": 2}, tex={"dbl": 7, "two": 3}, center=35,
         per=4, dyn=.55, bow=.15, accent=.18, chroma=.08, wear="heavy"),
    dict(id="k10", title="БЕС БЕЛЕС", tempo="Орташа жылдам", seed=110, key=1, engraver="verovio", font="Leipzig",
         meters=["2/4", "2/4", "5/8", "3/4", "2/4", "6/8"] * 5, cells2={"ee": 3, "ess": 2, "t3": 2, "tt": 2, "sx": 2, "ds": 1, "ssss": 1},
         cells3={"eee": 3, "esse": 2, "s6": 1, "qd": 1}, tex={"dbl": 6, "two": 4, "mono": 1}, center=36, per=4, dyn=.18, bow=.2,
         slur=.2, grace=.10, accent=.06, repeats=True, wear="heavy"),
]


def meter_groups(meter: str) -> list[int]:
    beats, unit = map(int, meter.split("/"))
    if unit == 4:
        return [2] * beats
    if beats == 6:
        return [3, 3]
    return [2] * ((beats - 3) // 2) + [3]


def key_alter(step: str, fifths: int) -> int:
    if fifths > 0 and step in SHARPS[:fifths]:
        return 1
    if fifths < 0 and step in FLATS[:-fifths]:
        return -1
    return 0


def pick(rng: random.Random, weights: dict[str, float]) -> str:
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def compose(k: dict) -> list[dict]:
    """Return measures; each holds voices of events {ticks,type,dots,tup,rest,pitches,cell,...}."""
    rng = random.Random(k["seed"])
    pos = k["center"]
    measures: list[dict] = []
    for mi, meter in enumerate(k["meters"]):
        # Kuis return to earlier bars: some measures repeat a previous one of the same meter exactly.
        same = [m for m in measures[-8:] if m["meter"] == meter]
        if same and rng.random() < .28:
            src = rng.choice(same)
            measures.append({"meter": meter, "voices": [[dict(e, marks={}) for e in v] for v in src["voices"]]})
            continue
        v1: list[dict] = []
        v2: list[dict] = []
        tex = pick(rng, k["tex"])  # one texture per bar, as printed books do
        for gi, g in enumerate(meter_groups(meter)):
            cell = CELLS2[pick(rng, k["cells2"])] if g == 2 else CELLS3[pick(rng, k.get("cells3", {"eee": 1}))]
            bass = rng.choice([D4, G4]) if pos >= G4 + 1 else D4
            for i, (ticks, typ, dots, tup, rest) in enumerate(cell):
                if rng.random() < .55:
                    pos += rng.choice([-2, -1, -1, 1, 1, 2]) if rng.random() < .85 else rng.choice([-3, 3, 4])
                if abs(pos - k["center"]) > 4:
                    pos += 2 if pos < k["center"] else -2
                pos = max(D4 + 1, min(43, pos))
                base = dict(ticks=ticks, type=typ, dots=dots, tup=tup, rest=rest, cell=(gi, i, len(cell)))
                low = min(bass, pos - 2)
                low = max(D4, low)
                if rest:
                    v1.append(dict(base, marks={}, pitches=[]))
                    v2.append(dict(base, marks={}, pitches=[]))
                elif tex == "mono":
                    v1.append(dict(base, marks={}, pitches=[pos]))
                elif tex == "two":
                    v1.append(dict(base, marks={}, pitches=[pos]))
                    lo2 = low + (rng.choice([0, 0, 0, 1]) if low < pos - 1 else 0)
                    v2.append(dict(base, marks={}, pitches=[lo2]))
                else:
                    v1.append(dict(base, marks={}, pitches=[low, pos] if low != pos else [pos]))
        measures.append({"meter": meter, "voices": [v1, v2] if tex == "two" else [v1]})

    # Closing bar: one long double stop filling the meter's first groups, as real endings do.
    measures[-1] = {"meter": "2/4", "voices": [[dict(ticks=48, type="half", dots=0, tup=None, rest=0, pitches=[D4, G4], cell=(0, 0, 1), marks={})]]}

    dyns = ["p", "mf", "f", "mp", "pp", "ff"]
    chroma_on = k.get("chroma", 0)
    last_dyn = None
    for mi, m in enumerate(measures):
        if mi == 0 or rng.random() < k.get("dyn", 0):
            d = rng.choice([x for x in dyns if x != last_dyn])
            m["dynamic"] = last_dyn = d
        chroma: dict[int, int] = {}
        if chroma_on and rng.random() < chroma_on and mi < len(measures) - 1:
            step = rng.choice([p for v in m["voices"] for e in v for p in e["pitches"]])
            ka = key_alter(STEPS[step % 7], k["key"])
            chroma[step] = 0 if ka else rng.choice([1, -1])
            if STEPS[step % 7] in "EB" and not ka:
                chroma[step] = -1
            if STEPS[step % 7] in "FC" and not ka:
                chroma[step] = 1
        for vi, v in enumerate(m["voices"]):
            slur_open = False
            for i, e in enumerate(v):
                e["alters"] = [chroma.get(p, key_alter(STEPS[p % 7], k["key"])) for p in e["pitches"]]
                mk = e["marks"]
                if e["rest"]:
                    continue
                if slur_open:
                    mk["slur"] = "stop"
                    slur_open = False
                elif (rng.random() < k.get("slur", 0) and i + 1 < len(v) and not v[i + 1]["rest"]
                      and v[i + 1]["cell"][0] == e["cell"][0] and v[i + 1]["pitches"] != e["pitches"]):
                    mk["slur"] = "start"
                    slur_open = True
                if vi:
                    continue
                if rng.random() < k.get("grace", 0) and e["ticks"] >= 12 and not e["tup"] and "slur" not in mk:
                    mk["grace"] = min(43, e["pitches"][-1] + 1)
                if rng.random() < k.get("bow", 0):
                    mk["bow"] = "down-bow" if (e["cell"][1] % 2 == 0) else "up-bow"
                elif rng.random() < k.get("finger", 0):
                    mk["finger"] = str(rng.randint(1, 4))
                if rng.random() < k.get("accent", 0):
                    mk["accent"] = True
        if rng.random() < k.get("fermata", 0):
            m["voices"][0][-1]["marks"]["fermata"] = True
    if k.get("repeats"):
        measures[8]["repeat"] = "forward"
        measures[15]["repeat"] = "backward"
    return measures


def beam_marks(cell: list[dict]) -> list[list[tuple[int, str]]]:
    """Beams inside one rhythm cell."""
    lv = [0 if e["rest"] else {"eighth": 1, "16th": 2}.get(e["type"], 0) for e in cell]
    out: list[list[tuple[int, str]]] = [[] for _ in cell]
    idx = [i for i, x in enumerate(lv) if x]
    if len(idx) < 2:
        return out
    for n, i in enumerate(idx):
        out[i].append((1, "begin" if n == 0 else "end" if n == len(idx) - 1 else "continue"))
        if lv[i] == 2:
            prv = n > 0 and lv[idx[n - 1]] == 2
            nxt = n < len(idx) - 1 and lv[idx[n + 1]] == 2
            out[i].append((2, "continue" if prv and nxt else "end" if prv else "begin" if nxt else
                           "forward hook" if n < len(idx) - 1 and n == 0 else "backward hook"))
    return out


def sub(parent: ET.Element, tag: str, text: str | None = None, **attrs) -> ET.Element:
    el = ET.SubElement(parent, tag, {a.replace("_", "-"): v for a, v in attrs.items()})
    if text is not None:
        el.text = text
    return el


def to_xml(k: dict, measures: list[dict], gold: bool) -> ET.ElementTree:
    root = ET.Element("score-partwise", {"version": "4.0"})
    if not gold:
        sub(sub(root, "work"), "work-title", k["title"])
        ident = sub(root, "identification")
        sub(ident, "creator", "Синтетикалық тест", type="composer")
    sp = sub(sub(root, "part-list"), "score-part", id="P1")
    sub(sp, "part-name", "" if not gold else "Dombra")
    part = sub(root, "part", id="P1")
    prev_meter = None
    for mi, m in enumerate(measures):
        me = sub(part, "measure", number=str(mi + 1))
        if not gold and mi and mi % k["per"] == 0:
            sub(sub(me, "print", new_system="yes"), "measure-numbering", "none")
        if mi == 0 or m["meter"] != prev_meter:
            at = sub(me, "attributes")
            if mi == 0:
                sub(at, "divisions", str(DIV))
                sub(sub(at, "key"), "fifths", str(k["key"]))
            t = sub(at, "time")
            b, u = m["meter"].split("/")
            sub(t, "beats", b)
            sub(t, "beat-type", u)
            if mi == 0:
                c = sub(at, "clef")
                sub(c, "sign", "G")
                sub(c, "line", "2")
            prev_meter = m["meter"]
        if m.get("repeat") == "forward":
            bl = sub(me, "barline", location="left")
            sub(bl, "bar-style", "heavy-light")
            sub(bl, "repeat", direction="forward")
        if not gold and mi == 0:
            d = sub(me, "direction", placement="above")
            sub(sub(d, "direction-type"), "words", k["tempo"], font_weight="bold")
        if m.get("dynamic"):
            d = sub(me, "direction", placement="below")
            sub(sub(sub(d, "direction-type"), "dynamics"), m["dynamic"])

        # Accidentals follow time order across both voices.
        order = []
        for vi, v in enumerate(m["voices"]):
            t0 = 0
            for e in v:
                order.append((t0, vi, e))
                t0 += e["ticks"]
        state: dict[int, int] = {}
        for _, _, e in sorted(order, key=lambda x: (x[0], x[1])):
            e["accs"] = []
            g = e["marks"].get("grace")
            if g is not None:
                ga = state.get(g, key_alter(STEPS[g % 7], k["key"]))
                e["grace_alter"] = ga
            for p, a in zip(e["pitches"], e["alters"]):
                cur = state.get(p, key_alter(STEPS[p % 7], k["key"]))
                e["accs"].append({0: "natural", 1: "sharp", -1: "flat"}[a] if a != cur else None)
                state[p] = a

        total = sum(e["ticks"] for e in m["voices"][0])
        for vi, v in enumerate(m["voices"]):
            if vi:
                sub(sub(me, "backup"), "duration", str(total))
            stem = None if len(m["voices"]) == 1 else ("up" if vi == 0 else "down")
            i = 0
            while i < len(v):
                n = v[i]["cell"][2]
                cell = v[i:i + n]
                beams = beam_marks(cell)
                for ci, e in enumerate(cell):
                    write_event(me, e, vi, stem, beams[ci], ci, len(cell), cell, gold)
                i += n
        if m.get("repeat") == "backward" or mi == len(measures) - 1:
            bl = sub(me, "barline", location="right")
            sub(bl, "bar-style", "light-heavy")
            if m.get("repeat") == "backward":
                sub(bl, "repeat", direction="backward")
    tree = ET.ElementTree(root)
    ET.indent(tree)
    return tree


def write_pitch(n: ET.Element, p: int, alter: int) -> None:
    pe = sub(n, "pitch")
    sub(pe, "step", STEPS[p % 7])
    if alter:
        sub(pe, "alter", str(alter))
    sub(pe, "octave", str(p // 7))


def write_event(me, e, vi, stem, beams, ci, ncell, cell, gold) -> None:
    mk = e["marks"]
    if "grace" in mk:
        n = sub(me, "note")
        sub(n, "grace", slash="yes")
        write_pitch(n, mk["grace"], e["grace_alter"])
        sub(n, "voice", str(vi + 1))
        sub(n, "type", "eighth")
        if not gold:
            sub(n, "stem", "up")
    # A tuplet bracket spans each group of equal tuplet values inside the cell.
    tup_mark = None
    if e["tup"]:
        idx = [i for i, x in enumerate(cell) if x["tup"]]
        tup_mark = "start" if ci == idx[0] else "stop" if ci == idx[-1] else None
    for pi, p in enumerate(e["pitches"] or [None]):
        n = sub(me, "note")
        if pi:
            sub(n, "chord")
        if p is None:
            sub(n, "rest")
        else:
            write_pitch(n, p, e["alters"][pi])
        sub(n, "duration", str(e["ticks"]))
        sub(n, "voice", str(vi + 1))
        sub(n, "type", e["type"])
        for _ in range(e["dots"]):
            sub(n, "dot")
        if p is not None and e["accs"][pi]:
            sub(n, "accidental", e["accs"][pi])
        if e["tup"]:
            tm = sub(n, "time-modification")
            sub(tm, "actual-notes", str(e["tup"][0]))
            sub(tm, "normal-notes", str(e["tup"][1]))
        if p is not None and stem and not gold:
            sub(n, "stem", stem)
        if pi == 0:
            for num, val in beams:
                sub(n, "beam", val, number=str(num))
        if pi:
            continue
        nt = ET.Element("notations")
        if mk.get("slur"):
            sub(nt, "slur", type=mk["slur"], number=str(vi + 1))
        if tup_mark:
            sub(nt, "tuplet", type=tup_mark, bracket="no")
        if not gold and ("bow" in mk or "finger" in mk):
            tech = sub(nt, "technical")
            if "bow" in mk:
                sub(tech, mk["bow"], placement="above")
            else:
                sub(tech, "fingering", mk["finger"], placement="above")
        if mk.get("accent"):
            sub(sub(nt, "articulations"), "accent", placement="above")
        if mk.get("fermata"):
            sub(nt, "fermata", type="upright")
        if len(nt):
            n.append(nt)


def check_measures(path: str) -> None:
    """Every voice must fill its meter exactly; a wrong gold would corrupt the whole comparison."""
    meter = None
    for m in ET.parse(path).getroot().find("part"):
        t = m.find("attributes/time")
        if t is not None:
            meter = Fraction(int(t.findtext("beats")) * 4, int(t.findtext("beat-type")))
        sums: dict[str, Fraction] = {}
        for n in m.findall("note"):
            if n.find("chord") is None and n.find("grace") is None:
                v = n.findtext("voice")
                sums[v] = sums.get(v, Fraction(0)) + Fraction(int(n.findtext("duration")), DIV)
        for v, s in sums.items():
            assert s == meter, f"{path} m{m.get('number')} voice {v}: {s} != {meter}"


def engrave_mscore(xml: str, pdf: str, font: str) -> None:
    style = f"""<?xml version="1.0"?><museScore version="4.50"><Style>
<pageWidth>8.27</pageWidth><pageHeight>11.69</pageHeight><pagePrintableWidth>6.9</pagePrintableWidth>
<pageEvenLeftMargin>0.7</pageEvenLeftMargin><pageOddLeftMargin>0.7</pageOddLeftMargin>
<pageEvenTopMargin>0.6</pageEvenTopMargin><pageOddTopMargin>0.6</pageOddTopMargin>
<spatium>1.6</spatium><musicalSymbolFont>{font}</musicalSymbolFont><showMeasureNumber>0</showMeasureNumber>
<minSystemDistance>11</minSystemDistance><maxSystemDistance>14</maxSystemDistance>
<titleFontFace>Times New Roman</titleFontFace><titleFontSize>18</titleFontSize><titleFontStyle>1</titleFontStyle>
<composerFontFace>Times New Roman</composerFontFace><tempoFontFace>Times New Roman</tempoFontFace>
<staffTextFontFace>Times New Roman</staffTextFontFace><defaultFontFace>Times New Roman</defaultFontFace>
</Style></museScore>"""
    with tempfile.NamedTemporaryFile("w", suffix=".mss", delete=False) as f:
        f.write(style)
    subprocess.run(["mscore", "-S", f.name, "-o", pdf, xml], check=True, capture_output=True)
    os.unlink(f.name)


def engrave_verovio(xml: str, pdf: str, font: str) -> None:
    import verovio

    tk = verovio.toolkit()
    tk.setOptions({
        "breaks": "encoded", "font": font, "scale": 40, "pageHeight": 2970, "pageWidth": 2100, "header": "auto", "footer": "none",
        "pageMarginTop": 130, "pageMarginBottom": 110, "pageMarginLeft": 150, "pageMarginRight": 150, "spacingSystem": 7,
        "mnumInterval": 0, "svgViewBox": True, "justifyVertically": True, "minLastJustification": 0,
    })
    tk.loadFile(xml)
    pages = tk.getPageCount()
    assert pages == 1, f"{xml}: {pages} pages"
    svg = tk.renderToSVG(1).replace('font-family="Times,serif"', 'font-family="Times New Roman"')
    svg = re.sub(r"font-family:\s*Times,\s*serif", "font-family:Times New Roman", svg)
    with tempfile.NamedTemporaryFile("w", suffix=".svg", delete=False) as f:
        f.write(svg)
    subprocess.run(["rsvg-convert", "-f", "pdf", "--page-width", "210mm", "--page-height", "297mm", "-w", "210mm", "-h", "297mm",
                    "-o", pdf, f.name], check=True)
    os.unlink(f.name)


def main() -> None:
    for d in ("gold", "print", "pdf/clean"):
        os.makedirs(os.path.join(HERE, d), exist_ok=True)
    index = []
    for k in KUIS:
        ms = compose(k)
        gold, prt = (os.path.join(HERE, d, k["id"] + ".musicxml") for d in ("gold", "print"))
        to_xml(k, ms, True).write(gold, encoding="utf-8", xml_declaration=True)
        to_xml(k, ms, False).write(prt, encoding="utf-8", xml_declaration=True)
        check_measures(gold)
        pdf = os.path.join(HERE, "pdf", "clean", k["id"] + ".pdf")
        (engrave_mscore if k["engraver"] == "mscore" else engrave_verovio)(prt, pdf, k["font"])
        notes = sum(len(e["pitches"]) for m in ms for v in m["voices"] for e in v)
        index.append({"id": k["id"], "title": k["title"].capitalize(), "engraver": k["engraver"], "font": k["font"], "wear": k["wear"],
                      "measures": len(ms), "systems": -(-len(ms) // k["per"]), "notes": notes})
        print(index[-1])
    with open(os.path.join(HERE, "kuis.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    print("total", {x: sum(i[x] for i in index) for x in ("measures", "systems", "notes")})


if __name__ == "__main__":
    main()
