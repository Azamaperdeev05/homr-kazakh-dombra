#!/usr/bin/env python3
"""
Build a 50-staff human-in-the-loop Active Learning check set (`omr_review_app/check_v18/`)
from 16 fresh, unseen Kazakh dombra kuis (16 different books from Azamaperdeev05/qazaq-kuileri).

Runs 3 models in parallel on page 1 of each unseen PDF:
  - Main:  models/homr_dombra_v17m55 (our new blended candidate)
  - Alt 1: models/mula               (current production model)
  - Alt 2: models/homr_dombra_v17    (100% new 24-style model)

Selects 50 diverse staves across all kuis, prioritizing bars where the 3 models disagree
so every user click either confirms a 100%-gold real training bar or resolves a model
disagreement directly for v18 training.
"""

from __future__ import annotations

import copy
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
BENCH = os.path.join(REPO, "benchmarks", "synthetic_kuis")
OUT = os.path.join(HERE, "check_v18")
PAGES_DIR = os.path.join(OUT, "pages")
PREDS_DIR = os.path.join(OUT, "preds")
TARGET_STAVES = 50

sys.path.insert(0, BENCH)
import score_kuis as sk  # noqa: E402

MODELS = [
    ("v17m55", os.path.join(REPO, "models", "homr_dombra_v17m55"), True),
    ("mula", os.path.join(REPO, "models", "mula"), False),
    ("v17", os.path.join(REPO, "models", "homr_dombra_v17"), False),
]


def systems(path: str) -> list[list[tuple[ET.Element, dict]]]:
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


def _force_dombra_upward_stems(m: ET.Element) -> None:
    """Keep single-voice beamed dombra runs with stems up (top beams, matching Kazakh books)."""
    notes = m.findall("note")
    voices = {n.findtext("voice") or "1" for n in notes}
    if voices != {"1"}:
        return
    if not any(n.find("beam") is not None for n in notes):
        return
    for n in notes:
        if n.find("rest") is not None:
            continue
        st = n.find("stem")
        if st is None:
            st = ET.Element("stem")
            insert_pos = len(n)
            for idx, child in enumerate(list(n)):
                if child.tag in ("beam", "notations"):
                    insert_pos = idx
                    break
            n.insert(insert_pos, st)
            st.text = "up"


def alone(measure: ET.Element, state: dict, force_up_stems: bool = True) -> str:
    root = ET.Element("score-partwise", {"version": "4.0"})
    ET.SubElement(
        ET.SubElement(ET.SubElement(root, "part-list"), "score-part", {"id": "P1"}),
        "part-name",
    ).text = ""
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
    if force_up_stems:
        _force_dombra_upward_stems(m)
    ET.SubElement(root, "part", {"id": "P1"}).append(m)
    return ET.tostring(root, encoding="unicode")


def draw(tk, xml: str) -> str:
    tk.loadData(xml)
    svg = tk.renderToSVG(1)
    return re.sub(r"<\?xml[^>]*>|<!--.*?-->|<desc>.*?</desc>", "", svg, flags=re.S).strip()


def sound(bar: dict) -> list[list[float]]:
    return [
        [round(float(o), 4), m, round(float(d), 4)]
        for (o, m, d), n in sorted(bar["notes"].items(), key=lambda x: (x[0][0], x[0][1]))
        for _ in range(n)
    ]


def staff_marks(tokens: list) -> list[dict]:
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


def run_model(name: str, weights_dir: str, dump_tokens: bool, page_paths: list[str]) -> str:
    mdir = os.path.join(PREDS_DIR, name)
    os.makedirs(mdir, exist_ok=True)
    # Copy PNGs into mdir so homr writes sibling .musicxml without colliding
    local_imgs = []
    for p in page_paths:
        dst = os.path.join(mdir, os.path.basename(p))
        if not os.path.isfile(dst):
            shutil.copy2(p, dst)
        local_imgs.append(dst)

    tokens_path = os.path.join(mdir, "tokens.json")
    merged_xml = os.path.splitext(local_imgs[0])[0] + ".musicxml"
    if os.path.isfile(merged_xml) and (not dump_tokens or os.path.isfile(tokens_path)):
        print(f"[{name}] Cached predictions found ({os.path.basename(merged_xml)}), skipping inference.", flush=True)
        return mdir

    sys.path.insert(0, os.path.join(REPO, "omr_training"))
    from homr_pin import HOMR_CPU_SPEC

    cmd = [
        "uvx", "--offline", "--python", "3.12", "--from", HOMR_CPU_SPEC, "python",
        os.path.join(REPO, "omr_training", "run_homr_custom.py"),
        "--weights-dir", weights_dir,
        "--auto-restore",
        "--constrained-decoding",
        "--dombra-mode",
        "--meter-tuplets",
        "--staff-repair",
        "--heal-lines",
    ]
    if dump_tokens:
        cmd.extend(["--dump-tokens", tokens_path])
    cmd.extend(local_imgs)

    print(f"[{name}] Running inference on {len(local_imgs)} pages...", flush=True)
    log_path = os.path.join(mdir, "run.log")
    with open(log_path, "w", encoding="utf-8") as lf:
        res = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=REPO)
    if res.returncode != 0:
        raise RuntimeError(f"Model {name} failed (exit {res.returncode}); see {log_path}")
    print(f"[{name}] Done.", flush=True)
    return mdir


def main() -> None:
    import verovio

    with open(os.path.join(OUT, "source_pdfs.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    info = {int(it["id"]): it for it in manifest}

    os.makedirs(PAGES_DIR, exist_ok=True)
    page_paths = []
    for it in manifest:
        pid = f"k{int(it['id']):04d}"
        out_png = os.path.join(PAGES_DIR, f"real_{pid}.png")
        if not os.path.isfile(out_png):
            subprocess.run(
                ["pdftoppm", "-r", "300", "-f", "1", "-l", "1", "-singlefile", "-gray", "-png",
                 it["pdf"], os.path.join(PAGES_DIR, f"real_{pid}")],
                check=True,
            )
        page_paths.append(out_png)
    print(f"Prepared {len(page_paths)} page PNGs.", flush=True)

    # Run all 3 models in parallel
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(run_model, name, wdir, dt, page_paths) for name, wdir, dt in MODELS]
        for fut in futs:
            fut.result()

    main_dir = os.path.join(PREDS_DIR, "v17m55")
    other_dirs = [("mula", os.path.join(PREDS_DIR, "mula")), ("v17", os.path.join(PREDS_DIR, "v17"))]
    first_stem = os.path.splitext(os.path.basename(page_paths[0]))[0]
    main_xml = os.path.join(main_dir, f"{first_stem}.musicxml")

    with open(os.path.join(main_dir, "tokens.json"), encoding="utf-8") as f:
        dump = json.load(f)
    per_page = Counter(re.search(r"real_(k\d+)", t["image"]).group(1) for t in dump if re.search(r"real_(k\d+)", t["image"]))

    # Build ordered list of (page, line_idx, mark, is_single_staff, is_page_boundary)
    # Note: homr merges all input pages into one MusicXML where the last system of page i
    # and the first system of page i+1 are concatenated without a new-system break.
    page_groups: list[tuple[str, list[dict], bool]] = []
    seen_pages: set[str] = set()
    for t in dump:
        m_page = re.search(r"real_(k\d+)", t["image"])
        if not m_page:
            continue
        pid = m_page.group(1)
        if pid in seen_pages:
            continue
        seen_pages.add(pid)
        page_groups.append((pid, staff_marks(t["symbols"]), per_page[pid] == 1))

    # Map each XML system index (0..N-1) to its exact (page, line_idx, mark) for interior single-staff lines
    xml_slot_map: dict[int, tuple[str, int, dict]] = {}
    slot = 0
    for p_idx, (pid, marks, is_single) in enumerate(page_groups):
        n_m = len(marks)
        for k, mk in enumerate(marks):
            if p_idx > 0 and k == 0:
                # Concatenated onto previous page's last slot -> skip that joined slot!
                xml_slot_map.pop(slot - 1, None)
                continue
            if is_single:
                xml_slot_map[slot] = (pid, k, mk)
            slot += 1

    main_lines = systems(main_xml)
    main_bars = sk.read_bars(main_xml)
    assert sum(map(len, main_lines)) == len(main_bars), "main XML line/bar mismatch"

    others_by_sys = []
    for oname, odir in other_dirs:
        oxml = os.path.join(odir, f"{first_stem}.musicxml")
        if os.path.isfile(oxml):
            olines = systems(oxml)
            obars = sk.read_bars(oxml)
            if len(olines) == len(main_lines) and sum(map(len, olines)) == len(obars):
                # Slice obars per system
                o_slices = []
                off = 0
                for ol in olines:
                    o_slices.append((ol, obars[off : off + len(ol)]))
                    off += len(ol)
                others_by_sys.append((oname, o_slices))

    found = []
    main_off = 0
    for sys_idx, line in enumerate(main_lines):
        sys_bars = main_bars[main_off : main_off + len(line)]
        main_off += len(line)
        if sys_idx not in xml_slot_map:
            continue
        page, k, mark = xml_slot_map[sys_idx]
        if not 2 <= len(line) <= 8 or len(mark["bars"]) not in (len(line), len(line) - 1):
            continue

        # Align this system's bars with each alternative model's corresponding system
        aligned_others = []
        for oname, o_slices in others_by_sys:
            ol, ob = o_slices[sys_idx]
            pair = dict((a, b) for a, b in sk.align(sys_bars, ob) if a is not None and b is not None)
            aligned_others.append((oname, pair, ob, ol))

        items, hard, agree = [], 0, 0
        for i, (m_el, state) in enumerate(line):
            readings, votes = {}, Counter()
            for _oname, pair, ob, ol in aligned_others:
                j = pair.get(i)
                if j is None or j >= len(ol):
                    continue
                key = frozenset(ob[j]["notes"].items())
                votes[key] += 1
                readings.setdefault(key, (ob[j], ol[j][0]))
            own = frozenset(sys_bars[i]["notes"].items())
            alts = sorted(
                (x for x in readings if x != own and x),
                key=lambda x: (-readings[x][0]["fits"], -votes[x]),
            )[:2]
            doubt = (2 + (not sys_bars[i]["fits"])) if alts else (1 if not sys_bars[i]["fits"] else 0)
            hard += doubt
            agree += votes[own] > 0
            items.append((i, m_el, state, [readings[x] for x in alts], doubt))
        if agree >= 0.3 * len(line):
            found.append({
                "page": page,
                "line": k,
                "bars": items,
                "mark": mark,
                "hard": hard / len(line),
                "has_diff": any(it[3] for it in items),
                "all": sys_bars,
            })

    # Prioritize staves where models disagree, spread across ALL kuis, then fill to TARGET_STAVES
    found.sort(key=lambda s: (-int(s["has_diff"]), -s["hard"], s["page"], s["line"]))
    chosen, used = [], Counter()
    for limit in (1, 2, 3, 4, 6):
        for s in found:
            if len(chosen) < TARGET_STAVES and used[s["page"]] < limit and s not in chosen:
                chosen.append(s)
                used[s["page"]] += 1

    pages = sorted(used)
    # 70% train (~35 staves) / 30% exam (~15 staves), split strictly by whole kui/page
    role = {p: ("exam" if n % 3 == 0 else "train") for n, p in enumerate(sorted(pages, key=lambda p: (-used[p], p)))}

    tk = verovio.toolkit()
    tk.setOptions({
        "breaks": "none", "scale": 45, "adjustPageHeight": True, "adjustPageWidth": True,
        "svgViewBox": True, "svgRemoveXlink": True, "header": "none", "footer": "none",
        "pageMarginTop": 20, "pageMarginBottom": 20, "pageMarginLeft": 10, "pageMarginRight": 10,
    })

    img_dir = os.path.join(OUT, "img")
    os.makedirs(img_dir, exist_ok=True)
    for old in glob.glob(os.path.join(img_dir, "*.png")):
        os.remove(old)

    scans = {p: Image.open(os.path.join(PAGES_DIR, f"real_{p}.png")).convert("L") for p in pages}
    queue = []
    # Order: interesting disagreement staves first, interleaved by kui so reviewing feels varied!
    chosen.sort(key=lambda s: (-int(s["has_diff"]), s["line"], s["page"]))
    for s in chosen:
        im, mark = scans[s["page"]], s["mark"]
        sid = f"{s['page']}_s{s['line'] + 1:02d}"
        pad = min(105, max(80, int((max(mark["y"]) - min(mark["y"])) * 0.5)))
        top, bottom = max(0, int(min(mark["y"]) - pad)), min(im.height, int(max(mark["y"]) + pad))
        left, right = max(0, int(min(mark["x"]) - 70)), min(im.width, int(max(mark["x"] + mark["bars"]) + 70))
        im.crop((left, top, right, bottom)).save(os.path.join(img_dir, f"{sid}.png"), optimize=True)

        edges = [left, *[int(x) for x in mark["bars"]]]
        if len(edges) == len(s["bars"]):
            edges.append(right)
        out_bars = []
        for n, (i, m_el, state, alts, doubt) in enumerate(s["bars"]):
            a = max(left, edges[n] - (0 if n == 0 else 26))
            b = min(right, edges[n + 1] + 26)
            name = f"{sid}_b{n + 1:02d}.png"
            im.crop((a, top, b, bottom)).save(os.path.join(img_dir, name), optimize=True)
            xml = alone(m_el, state, force_up_stems=True)
            out_bars.append({
                "img": name,
                "x": [a - left, b - left],
                "doubt": doubt,
                "svg": draw(tk, xml),
                "xml": xml,
                "sound": sound(s["all"][i]),
                "alts": [
                    {"svg": draw(tk, x), "xml": x, "sound": sound(bar)}
                    for bar, el in alts
                    for x in [alone(el, state, force_up_stems=True)]
                ],
            })
        it = info.get(int(s["page"][1:]), {})
        queue.append({
            "id": sid,
            "role": role[s["page"]],
            "title": it.get("title", s["page"]),
            "author": it.get("author", ""),
            "book": it.get("book", ""),
            "line": s["line"] + 1,
            "img": f"{sid}.png",
            "bars": out_bars,
        })

    with open(os.path.join(OUT, "queue.json"), "w", encoding="utf-8") as f:
        json.dump(queue, f, ensure_ascii=False)

    print(
        f"DONE: {len(found)} candidate staves on {len({s['page'] for s in found})} kuis -> "
        f"chosen {len(queue)} staves across {len(pages)} kuis | "
        f"roles={dict(Counter(q['role'] for q in queue))} | "
        f"bars={sum(len(q['bars']) for q in queue)} | "
        f"bars_with_alts={sum(bool(b['alts']) for q in queue for b in q['bars'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
