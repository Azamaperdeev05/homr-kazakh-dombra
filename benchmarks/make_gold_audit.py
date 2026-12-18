#!/usr/bin/env python3
"""
Build a gold-audit worklist: every bar where a model disagrees with the gold staff.

For each disputed staff it renders the gold and the model transcription with Verovio next to the
original scan, lists the differing notes bar by bar (in Kazakh note-value names), and writes a JSON
verdict template that a musician fills in ("gold" / "model" / "both_wrong" / "unsure").

Usage (predictions from `eval_staves.py --keep-work DIR`):
  python3 benchmarks/make_gold_audit.py --work DIR --model v7_flags --second stock_flags \\
      --out benchmarks/gold_audit
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from fractions import Fraction

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BENCH_DIR)
sys.path.insert(0, BENCH_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "omr_training"))

import dataset_split  # noqa: E402
import gold_normalize  # noqa: E402

GOLD_DIR = os.path.join(REPO_ROOT, "dombra_dataset")
STEPS_KZ = {"C": "До", "D": "Ре", "E": "Ми", "F": "Фа", "G": "Соль", "A": "Ля", "B": "Си"}
DUR_KZ = {
    Fraction(0): "форшлаг",
    Fraction(1, 6): "16-лық триоль",
    Fraction(1, 4): "16-лық",
    Fraction(1, 3): "8-лік триоль",
    Fraction(1, 2): "8-лік",
    Fraction(3, 4): "нүктелі 8-лік",
    Fraction(1): "4-тік",
    Fraction(3, 2): "нүктелі 4-тік",
    Fraction(2): "2-лік",
}


def bar_events(path: str) -> list[dict]:
    """Per measure: time signature and (onset, duration, pitch) events, voices merged."""
    part = ET.parse(path).getroot().find("part")
    div = 1
    out = []
    for m in part.findall("measure") if part is not None else []:
        info = {"time": None, "events": collections.Counter()}
        for a in m.findall("attributes"):
            if a.findtext("divisions"):
                div = int(a.findtext("divisions"))
            t = a.find("time")
            if t is not None:
                info["time"] = f"{t.findtext('beats')}/{t.findtext('beat-type')}"
        cur = last = Fraction(0)
        for el in m:
            if el.tag == "backup":
                cur -= Fraction(int(el.findtext("duration") or 0), div)
            elif el.tag == "forward":
                cur += Fraction(int(el.findtext("duration") or 0), div)
            elif el.tag == "note":
                chord = el.find("chord") is not None
                grace = el.find("grace") is not None
                on = last if chord else cur
                dur = Fraction(0) if grace else Fraction(int(el.findtext("duration") or 0), div)
                p = el.find("pitch")
                if el.find("rest") is not None:
                    pitch = "R"
                elif p is not None:
                    pitch = (p.findtext("step"), int(float(p.findtext("alter") or 0)), int(p.findtext("octave")))
                else:
                    continue
                info["events"][(on, dur, pitch)] += 1
                if not chord:
                    last = cur
                    if not grace:
                        cur += dur
        out.append(info)
    return out


def kz_note(ev: tuple) -> str:
    _, dur, pitch = ev
    d = DUR_KZ.get(dur, f"{dur}")
    if pitch == "R":
        return f"үзіліс ({d})"
    step, alter, octave = pitch
    acc = {1: "♯", -1: "♭"}.get(alter, "")
    return f"{STEPS_KZ[step]}{acc}{octave} ({d})"


def diff_bars(gold: list[dict], pred: list[dict]) -> list[dict]:
    out = []
    for i in range(max(len(gold), len(pred))):
        g = gold[i] if i < len(gold) else {"time": None, "events": collections.Counter()}
        p = pred[i] if i < len(pred) else {"time": None, "events": collections.Counter()}
        miss, extra = g["events"] - p["events"], p["events"] - g["events"]
        time_diff = g["time"] != p["time"] and not (i == 0 and g["time"] is None)
        if miss or extra or time_diff:
            out.append({
                "bar": i + 1,
                "goldTime": g["time"], "modelTime": p["time"],
                "goldOnly": sorted(miss.elements()), "modelOnly": sorted(extra.elements()),
            })
    return out


def render_pngs(xml_to_png: list[tuple[str, str]]) -> None:
    """Render MusicXML files to PNG with Verovio + CairoSVG (one uvx process)."""
    if not xml_to_png:
        return
    with tempfile.TemporaryDirectory() as tmp:
        spec = os.path.join(tmp, "spec.json")
        json.dump(xml_to_png, open(spec, "w"))
        code = (
            "import json, sys, verovio, cairosvg\n"
            "tk = verovio.toolkit()\n"
            "tk.setOptions({'pageWidth': 2100, 'pageHeight': 600, 'scale': 70, 'adjustPageHeight': True,"
            " 'breaks': 'none', 'header': 'none', 'footer': 'none'})\n"
            "for src, dst in json.load(open(sys.argv[1])):\n"
            "    tk.loadFile(src)\n"
            "    cairosvg.svg2png(bytestring=tk.renderToSVG(1).encode(), write_to=dst, background_color='white')\n"
        )
        env = dict(os.environ)
        # cairosvg loads libcairo via ctypes; Homebrew installs it outside the default macOS search path
        env["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/local/lib:" + env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
        subprocess.run(
            ["uvx", "--python", "3.12", "--with", "verovio", "--with", "cairosvg", "python", "-c", code, spec],
            check=True, env=env,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a gold-audit worklist from model/gold disagreements")
    parser.add_argument("--work", required=True, help="eval_staves.py --keep-work directory")
    parser.add_argument("--model", default="v7_flags", help="Variant whose disagreements are audited")
    parser.add_argument("--second", default="stock_flags", help="Second variant, to show whether two models agree")
    parser.add_argument("--out", default=os.path.join(BENCH_DIR, "gold_audit"))
    parser.add_argument("--notes", default=None, help="JSON {sampleId: {bar: note}} with pre-checked observations")
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(os.path.join(GOLD_DIR, "manifest.jsonl"), encoding="utf-8") if line.strip()]
    test_ids = dataset_split.locked_test_piece_ids()
    rows = [r for r in rows if r["pieceId"] in test_ids]
    meters = gold_normalize.inherited_meters(rows, GOLD_DIR)
    notes = json.load(open(args.notes, encoding="utf-8")) if args.notes else {}

    os.makedirs(os.path.join(args.out, "img"), exist_ok=True)
    norm_dir = tempfile.mkdtemp(prefix="gold_norm_")
    items, renders, md_staves = [], [], []
    for r in sorted(rows, key=lambda r: (r["pieceId"], r["systemId"])):
        sid = r["sampleId"]
        pred = os.path.join(args.work, args.model, f"{sid}.musicxml")
        if not os.path.isfile(pred):
            continue
        gold = os.path.join(norm_dir, f"{sid}.musicxml")
        gold_normalize.normalize_staff(os.path.join(GOLD_DIR, r["musicxmlRelPath"]), gold, meters.get(sid))
        g_bars, p_bars = bar_events(gold), bar_events(pred)
        diffs = diff_bars(g_bars, p_bars)
        if not diffs:
            continue
        second = os.path.join(args.work, args.second, f"{sid}.musicxml")
        s_bars = bar_events(second) if os.path.isfile(second) else []
        short = sid.replace("aman_bol_sheshem_aman_bol_kuy", "aman_bol").replace("qosalqa_homr", "qosalqa")
        shutil.copy2(os.path.join(GOLD_DIR, r["imageRelPath"]), os.path.join(args.out, "img", f"{short}_scan.png"))
        renders += [(gold, os.path.join(args.out, "img", f"{short}_gold.png")),
                    (pred, os.path.join(args.out, "img", f"{short}_{args.model}.png"))]
        lines = [
            f"### {r['title']}: жол {r['systemId']} (тактілер {r['startMeasure']}–{r['endMeasure']}, `{sid}`)",
            "",
            f"Түпнұсқа скан:\n\n![scan](img/{short}_scan.png)\n",
            f"Эталон (gold):\n\n![gold](img/{short}_gold.png)\n",
            f"Модель ({args.model}):\n\n![model](img/{short}_{args.model}.png)\n",
            "| Такт | Тек эталонда | Тек модельде | Екінші модель | Алдын ала тексеріс | Шешім |",
            "|---:|---|---|---|---|---|",
        ]
        for d in diffs:
            b = d["bar"]
            agree = ""
            if s_bars:
                same = b - 1 < len(s_bars) and b - 1 < len(p_bars) and s_bars[b - 1]["events"] == p_bars[b - 1]["events"]
                agree = "модельмен бірдей" if same else "басқаша"
            g_txt = ", ".join(kz_note(e) for e in d["goldOnly"]) or "—"
            m_txt = ", ".join(kz_note(e) for e in d["modelOnly"]) or "—"
            if d["goldTime"] != d["modelTime"]:
                g_txt = f"өлшем {d['goldTime'] or '—'}; " + g_txt
                m_txt = f"өлшем {d['modelTime'] or '—'}; " + m_txt
            pre = notes.get(sid, {}).get(str(b), "")
            lines.append(f"| {b} | {g_txt} | {m_txt} | {agree} | {pre} | ☐ эталон ☐ модель ☐ екеуі де қате ☐ күмәнді |")
            items.append({
                "sampleId": sid, "bar": b, "goldOnly": [kz_note(e) for e in d["goldOnly"]],
                "modelOnly": [kz_note(e) for e in d["modelOnly"]], "goldTime": d["goldTime"],
                "modelTime": d["modelTime"], "secondModel": agree, "precheck": pre,
                "verdict": "", "comment": "",
            })
        md_staves.append("\n".join(lines))

    render_pngs(renders)
    shutil.rmtree(norm_dir, ignore_errors=True)
    n_bars = len(items)
    header = f"""# Эталон аудиті: {args.model} пен эталон келіспейтін тактілер

Бұл тізім эталон (gold) ноталарындағы қателерді табу үшін жасалды. Төмендегі әр тактіде модель
({args.model}) эталоннан басқаша оқыған. Түпнұсқа сканға қарап, қайсысы дұрыс екенін белгілеңіз.
Модель кейде дұрыс, эталон қате болуы мүмкін: мысалы, эталонда триоль, форшлаг немесе кілттегі бемоль
жіберіліп кеткен.

- Тактілер саны: **{n_bars}**, жолдар саны: **{len(md_staves)}**.
- "Екінші модель" бағаны: {args.second} осы тактіде {args.model}-мен бірдей оқыды ма. Екі тәуелсіз модель
  бірдей оқып, эталоннан өзгеше болса, эталон қате болу ықтималдығы жоғары.
- "Алдын ала тексеріс": сканға қарап жасалған алғашқы бақылау. Бұл тек анықтама, шешімді музыкант қабылдайды.
- Шешімді `audit.json` файлындағы `verdict` өрісіне жазыңыз (`gold`, `model`, `both_wrong`, `unsure`)
  немесе осы беттегі қорапшаларды белгілеп, нәтижесін жіберіңіз. Эталон тек осы шешімдер бойынша түзетіледі.

Жол басындағы өлшем туралы: жолда өлшем басылмаса, homr оны тактінің мазмұнынан есептейді. Сондықтан
"өлшем X → Y" деген айырма көбіне не эталондағы өлшем белгісі тактінің мазмұнына сай келмейтінін (мысалы,
сегіз 8-лік тұрған тактіде 3/8), не модельдің өлшемді қате есептегенін көрсетеді. Тактідегі ноталарды
санап, қайсысы дұрыс екенін белгілеңіз.

Өлшем белгілері: бағалау енді алдыңғы жүйеден мұраланатын өлшемді ескереді
([`gold_normalize.py`](../gold_normalize.py)), сондықтан жол басындағы мұраланған өлшем бұл тізімге кірмейді.

"""
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as f:
        f.write(header + "\n\n".join(md_staves) + "\n")
    with open(os.path.join(args.out, "audit.json"), "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "secondModel": args.second, "items": items}, f, ensure_ascii=False, indent=2)
    print(f"[audit] {n_bars} disputed bars in {len(md_staves)} staves -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
