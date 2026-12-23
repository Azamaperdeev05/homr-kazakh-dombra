#!/usr/bin/env python3
"""
Synthetic staves for v15: an "atlas" that covers every note value, pitch, dot, rest, accidental and interval evenly,
printed in many engraving styles, and pictures bent like the pages of an open book. `main` builds the training pack:
real staves, the same staves with real grace notes pasted in, real staves with printed grace notes, and the synthetic ones.

  uvx --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python omr_training/synthetic_v15.py
"""

from __future__ import annotations

import glob
import json
import os
import random
import shutil
import subprocess
import xml.etree.ElementTree as ET
from fractions import Fraction as F

import cv2
import numpy as np

import generate_synthetic_dombra as gen

TYPES = {F(4): "whole", F(2): "half", F(1): "quarter", F(1, 2): "eighth", F(1, 4): "16th", F(1, 8): "32nd"}
DIV = 48
METERS = [(2, 4), (3, 4), (4, 4), (5, 4), (6, 4), (3, 8), (4, 8), (5, 8), (6, 8), (7, 8), (8, 8), (9, 8), (10, 8), (11, 8), (12, 8), (2, 2), (3, 2), (5, 16), (7, 16)]
RANGE = (26, 47)  # A3 .. A6 as diatonic ranks (C4 = 28)


def _note(rank: int | None, length: F, base: F, dots: int, voice: int, stem: str, accidental: int | None, fifths: int, chord: bool = False,
          tuplet: tuple[int, int] | None = None) -> ET.Element:
    n = ET.Element("note")
    if chord:
        ET.SubElement(n, "chord")
    if rank is None:
        ET.SubElement(n, "rest")
    else:
        p = ET.SubElement(n, "pitch")
        step = "CDEFGAB"[rank % 7]
        ET.SubElement(p, "step").text = step
        alter = accidental if accidental is not None else gen.KEY_ALTERS.get(fifths, {}).get(step, 0)
        if alter:
            ET.SubElement(p, "alter").text = str(alter)
        ET.SubElement(p, "octave").text = str(rank // 7)
    d = length * DIV
    assert d.denominator == 1
    ET.SubElement(n, "duration").text = str(d.numerator)
    ET.SubElement(n, "voice").text = str(voice)
    ET.SubElement(n, "type").text = TYPES[base]
    for _ in range(dots):
        ET.SubElement(n, "dot")
    if rank is not None and accidental is not None:
        ET.SubElement(n, "accidental").text = {1: "sharp", -1: "flat", 0: "natural"}[accidental]
    if tuplet:
        tm = ET.SubElement(n, "time-modification")
        ET.SubElement(tm, "actual-notes").text = str(tuplet[0])
        ET.SubElement(tm, "normal-notes").text = str(tuplet[1])
    if rank is not None:
        ET.SubElement(n, "stem").text = stem
    return n


class _Even:
    """Draws values so that all of them come up equally often."""

    def __init__(self, values: list, rng: random.Random):
        self.values, self.rng, self.left = list(values), rng, []

    def draw(self):
        if not self.left:
            self.left = self.values[:]
            self.rng.shuffle(self.left)
        return self.left.pop()


class Atlas:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.values = _Even([(b, d) for b in TYPES for d in (0, 0, 1) if not (d and b == F(1, 8))] + [(F(1), 2), (F(1, 2), 2)], rng)
        self.pitch = _Even(range(*RANGE), rng)
        self.interval = _Even([0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10], rng)
        self.sign = _Even([None] * 14 + [1, 1, -1, -1, 0, 0], rng)
        self.meter = _Even(METERS, rng)
        self.kind = _Even(["one", "one", "two", "few", "tuplets"], rng)

    def _event(self, base: F, dots: int, voice: int, stem: str, fifths: int, used: dict, tuplet=None) -> list[ET.Element]:
        length = base * (2 - F(1, 2 ** dots)) * (F(tuplet[1], tuplet[0]) if tuplet else 1)
        if self.rng.random() < 0.16:
            return [_note(None, length, base, dots, voice, stem, None, fifths, tuplet=tuplet)]
        rank, step = self.pitch.draw(), self.interval.draw()
        ranks = [rank] + ([rank - step] if step and rank - step >= RANGE[0] else [])
        out = []
        for i, r in enumerate(sorted(ranks)):
            sign = self.sign.draw()
            key = gen.KEY_ALTERS.get(fifths, {}).get("CDEFGAB"[r % 7], 0)
            step_name = "CDEFGAB"[r % 7]
            if (sign == 1 and step_name in "EB") or (sign == -1 and step_name in "CF"):
                sign = None
            if r in used and sign is None:
                sign = None if used[r] == key else key  # cancel an accidental from earlier in the bar
            elif sign is not None and used.get(r, key) == sign:
                sign = None
            if sign is not None:
                used[r] = sign
            out.append(_note(r, length, base, dots, voice, stem, sign, fifths, chord=i > 0, tuplet=tuplet))
        return out

    def _fill(self, total: F, voice: int, stem: str, fifths: int, used: dict, tuplets: bool, shortest: F) -> list[ET.Element]:
        out, left, guard = [], total, 0
        while left > 0:
            guard += 1
            if tuplets and self.rng.random() < 0.5:
                base = self.rng.choice([F(1, 2), F(1, 4), F(1, 4), F(1)])
                if base * 2 <= left:
                    for i in range(3):
                        event = self._event(base, 0, voice, stem, fifths, used, tuplet=(3, 2))
                        if i != 1:  # homr's label reader ignores a time-modification outside of a <tuplet>
                            ET.SubElement(ET.SubElement(event[0], "notations"), "tuplet", {"type": "start" if i == 0 else "stop"})
                        out += event
                    left -= base * 2
                    continue
            base, dots = self.values.draw()
            length = base * (2 - F(1, 2 ** dots))
            if length > left or base < shortest or length.limit_denominator(64) != length or (length * DIV).denominator != 1:
                if guard < 60:
                    continue
                base = max(b for b in TYPES if b <= left)
                dots, length = 0, base
            out += self._event(base, dots, voice, stem, fifths, used)
            left -= length
        return out

    def _beams(self, notes: list[ET.Element]) -> None:
        """Beam runs of short notes inside a beat (most of the time)."""
        t, run = F(0), []

        def close():
            if len(run) > 1 and self.rng.random() < 0.8:
                for i, (n, _) in enumerate(run):
                    b = ET.Element("beam", {"number": "1"})
                    b.text = "begin" if i == 0 else "end" if i == len(run) - 1 else "continue"
                    n.append(b)
            run.clear()

        for n in notes:
            if n.find("chord") is not None:
                continue
            d = F(int(n.findtext("duration")), DIV)
            if n.find("rest") is not None or n.findtext("type") in ("whole", "half", "quarter") or t.denominator == 1:
                close()
            if n.find("rest") is None and n.findtext("type") not in ("whole", "half", "quarter"):
                run.append((n, t))
            t += d
        close()

    def system(self) -> ET.Element:
        """One line of one to four bars: single symbols, dense runs, one or two voices, tuplets."""
        rng = self.rng
        root = ET.Element("score-partwise", {"version": "4.0"})
        ET.SubElement(ET.SubElement(ET.SubElement(root, "part-list"), "score-part", {"id": "P1"}), "part-name").text = ""
        part = ET.SubElement(root, "part", {"id": "P1"})
        fifths = rng.choice([-2, -1, 0, 0, 1, 2])
        kind, meter, notes_total = self.kind.draw(), None, 0
        for i in range(1, rng.choice([1, 2, 3, 3, 4, 4, 5]) + 1):
            m = ET.SubElement(part, "measure", {"number": str(i)})
            if meter is None or rng.random() < 0.45:
                new = self.meter.draw()
                if new != meter:
                    a = ET.SubElement(m, "attributes")
                    if i == 1:
                        ET.SubElement(a, "divisions").text = str(DIV)
                        ET.SubElement(ET.SubElement(a, "key"), "fifths").text = str(fifths)
                    t = ET.SubElement(a, "time")
                    ET.SubElement(t, "beats").text, ET.SubElement(t, "beat-type").text = str(new[0]), str(new[1])
                    if i == 1:
                        c = ET.SubElement(a, "clef")
                        ET.SubElement(c, "sign").text, ET.SubElement(c, "line").text = "G", "2"
                    meter = new
            total, used = F(4 * meter[0], meter[1]), {}
            shortest = F(1, 8) if rng.random() < 0.3 else F(1, 4)
            one = self._fill(total, 1, "up" if kind == "two" or rng.random() < 0.5 else "down", fifths, used, kind == "tuplets", shortest)
            self._beams(one)
            two = []
            if kind == "two":
                two = self._fill(total, 2, "down", fifths, used, False, F(1, 2))
                self._beams(two)
            m.extend(one)
            if two:
                ET.SubElement(ET.SubElement(m, "backup"), "duration").text = str(int(total * DIV))
                m.extend(two)
            notes_total += len(one) + len(two)
            if notes_total > 46:
                break
        return root


def verovio_style(rng: random.Random) -> dict:
    return {
        "font": rng.choice(["Leipzig", "Bravura", "Leland", "Petaluma", "Gootville"]), "graceFactor": round(rng.uniform(0.5, 0.85), 2),
        "staffLineWidth": round(rng.uniform(0.10, 0.28), 2), "stemWidth": round(rng.uniform(0.10, 0.34), 2),
        "barLineWidth": round(rng.uniform(0.15, 0.6), 2), "ledgerLineThickness": round(rng.uniform(0.12, 0.4), 2),
        "ledgerLineExtension": round(rng.uniform(0.3, 0.8), 2), "beamMaxSlope": rng.randint(2, 18), "slurMidpointThickness": round(rng.uniform(0.3, 1.0), 2),
        "tupletBracketThickness": round(rng.uniform(0.1, 0.4), 2), "spacingLinear": round(rng.uniform(0.12, 0.4), 2), "spacingNonLinear": round(rng.uniform(0.4, 0.7), 2),
    }


def mscore_style(rng: random.Random) -> str:
    v = {
        "graceNoteMag": rng.uniform(0.5, 0.8), "stemWidth": rng.uniform(0.08, 0.2), "beamWidth": rng.uniform(0.4, 0.62), "staffLineWidth": rng.uniform(0.06, 0.15),
        "barWidth": rng.uniform(0.1, 0.3), "ledgerLineWidth": rng.uniform(0.1, 0.24), "ledgerLineLength": rng.uniform(0.25, 0.5),
        "stemLength": rng.uniform(2.6, 4.0), "measureSpacing": rng.uniform(1.0, 1.8), "slurMidWidth": rng.uniform(0.12, 0.28), "dotDotDistance": rng.uniform(0.4, 0.7),
    }
    return "".join(f"<{k}>{x:.3f}</{k}>" for k, x in v.items())


def render(xml_paths: list[str], png_dir: str, seed: int, mscore_share: float = 0.6, style_count: int = 28) -> dict[str, str]:
    """Like generate_synthetic_dombra.render_book_like, but every group of staves has its own engraving style."""
    rng, done = random.Random(seed), {}
    os.makedirs(png_dir, exist_ok=True)
    tmp = os.path.join(png_dir, "_tmp")
    os.makedirs(tmp, exist_ok=True)
    order = xml_paths[:]
    rng.shuffle(order)
    ms = order[: int(len(order) * mscore_share)] if shutil.which("mscore") else []
    for p in ms:  # MuseScore does not draw a slur to a grace note, so the label must not have it either
        tree = ET.parse(p)
        for notations in tree.getroot().iter("notations"):
            for sl in [x for x in notations.findall("slur") if x.get("number") == "5"]:
                notations.remove(sl)
        tree.write(p, encoding="utf-8", xml_declaration=True)
    groups = [ms[i::style_count] for i in range(style_count)]
    for group in groups:
        font, extra, level = rng.choice(gen.MSCORE_FONTS), mscore_style(rng), rng.choices(range(4), [3, 4, 3, 1])[0]
        todo = group
        while todo and level < len(gen.LINE_WIDTHS):
            line = gen.LINE_WIDTHS[level] * 1.75 / 25.4
            with open(os.path.join(tmp, "s.mss"), "w", encoding="utf-8") as f:
                f.write(gen.MSCORE_STYLE.format(page=line + 0.4, line=line, font=font).replace("</Style>", extra + "</Style>"))
            with open(os.path.join(tmp, "job.json"), "w", encoding="utf-8") as f:
                json.dump([{"in": p, "out": os.path.join(tmp, os.path.basename(p)[:-9] + ".png")} for p in todo], f)
            subprocess.run(["mscore", "-S", os.path.join(tmp, "s.mss"), "-T", "10", "-r", "300", "-j", os.path.join(tmp, "job.json")], capture_output=True, check=False)
            for p in todo:
                stem = os.path.basename(p)[:-9]
                pages = sorted(glob.glob(os.path.join(tmp, stem + "-*.png")))
                if len(pages) == 1:
                    with gen.Image.open(pages[0]) as im:
                        if im.height < 0.5 * im.width and gen._one_staff(im):
                            gen._finish_render(im, rng).save(os.path.join(png_dir, stem + ".png"))
                            done[p] = "mscore"
                for f in pages:
                    os.remove(f)
            todo, level = [p for p in todo if p not in done], level + 1
    rest = [p for p in xml_paths if p not in done]
    code = r"""
import json, sys, verovio, cairosvg
tk = verovio.toolkit()
tk.setOptions({"fontLoadAll": True})
for item in json.load(open(sys.argv[1])):
    for width in item["widths"]:
        tk.resetOptions()
        tk.setOptions({"breaks": "auto", "scale": 60, "pageWidth": int(width * 18), "pageHeight": 3000, "adjustPageHeight": True, "fontLoadAll": True,
                       "minLastJustification": 0.0, "pageMarginTop": 40, "pageMarginBottom": 40, "pageMarginLeft": 10, "pageMarginRight": 10,
                       "svgViewBox": True, "mnumInterval": 0, "header": "none", "footer": "none", **item["style"]})
        tk.loadFile(item["xml"])
        svg = tk.renderToSVG(1)
        if tk.getPageCount() == 1 and svg.count('class="system"') == 1:
            break
    cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=item["png"], background_color="white", output_width=1900)
"""
    spec = [{"xml": p, "png": os.path.join(tmp, os.path.basename(p)[:-9] + ".png"), "style": verovio_style(rng),
             "widths": list(gen.LINE_WIDTHS[rng.choices(range(4), [3, 4, 3, 1])[0]:]) + [190, 230]} for p in rest]
    if spec:
        with open(os.path.join(tmp, "v.json"), "w", encoding="utf-8") as f:
            json.dump(spec, f)
        env = dict(os.environ)
        env["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:" + env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
        r = subprocess.run(["uvx", "--python", "3.12", "--with", "verovio", "--with", "cairosvg", "python", "-c", code, os.path.join(tmp, "v.json")],
                           env=env, check=True, capture_output=True, text=True)
        if "Unsupported" in r.stderr or "nknown" in r.stderr:
            print(sorted({x for x in r.stderr.splitlines() if "nsupported" in x or "nknown" in x})[:6])
        for item in spec:
            with gen.Image.open(item["png"]) as im:
                gen._finish_render(im, rng).save(os.path.join(png_dir, os.path.basename(item["png"])))
            done[item["xml"]] = "verovio " + item["style"]["font"]
    shutil.rmtree(tmp)
    return {os.path.basename(p): v for p, v in done.items()}


def bend_page(img: np.ndarray, rng: random.Random, strength: float) -> np.ndarray:
    """
    A page of an open book as a scanner sees it: lines rise or fall towards the gutter, the print gets narrower there,
    the whole page is slightly turned and in perspective, and the fold is darker. `strength` 1 is a badly bent page.
    """
    h, w = img.shape[:2]
    side = rng.choice([-1, 1])  # gutter on the left or on the right
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    u = x / w if side < 0 else 1 - x / w  # 0 at the gutter
    lift = strength * w * rng.uniform(0.012, 0.028) * rng.choice([-1, 1])
    reach = rng.uniform(0.12, 0.3)
    tilt = y / h - rng.uniform(0.3, 0.7)  # lines near the top bend the other way than lines near the bottom
    curve = np.exp(-u / reach)
    dy = lift * curve * (0.6 + 1.4 * tilt) + strength * w * 0.004 * np.sin(2 * np.pi * (x / w * rng.uniform(0.7, 1.6) + rng.random()))
    squeeze = strength * w * rng.uniform(0.02, 0.05) * curve * (1 if side < 0 else -1)
    angle = np.deg2rad(rng.uniform(-1.2, 1.2) * strength)
    keystone = strength * rng.uniform(-0.025, 0.025)
    cx, cy = w / 2, h / 2
    sx = (x - cx) * (1 + keystone * (y - cy) / h) + cx
    mx = cx + (sx - cx) * np.cos(angle) + (y - cy) * np.sin(angle) - squeeze
    my = cy - (sx - cx) * np.sin(angle) + (y - cy) * np.cos(angle) + dy
    out = cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255 if img.ndim == 2 else (255,) * 3)
    shade = 1 - strength * rng.uniform(0.1, 0.45) * np.exp(-u / 0.06)
    return np.clip(out * (shade if img.ndim == 2 else shade[..., None]), 0, 255).astype(np.uint8)


HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
# real staves whose labels lack grace notes that are printed (found with modal_tokens.py and by eye)
UNLABELLED_GRACES = {"ns_k0397-1_s07", "ns_k1703-1_s02", "ns_k1753-2_s04", "ns_k1753-2_s05", "ns_k1953-1_s01", "ns_k2213-2_s01", "ns_k1830-2_s04",
                     "ns_k1830-1_s07", "ns_k1830-1_s03", "ns_k1753-1_s02"}


def _graft(item: tuple) -> list[tuple[str, np.ndarray, bytes]]:
    """Copies of one real staff with pasted grace notes: (name, picture, MusicXML)."""
    import real_symbols as rs
    import staff_finder as sf

    name, image, xml, symbols, copies, seed = item
    rng, out = random.Random(seed), []
    gray = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
    staves = sf.find_staves(gray)
    if not staves:
        return out
    staff = max(staves, key=lambda q: q.score)
    tops, cuts = staff.top(np.arange(gray.shape[1])), rs.load_cutouts()
    for i in range(copies):
        picture, root = gray.copy(), ET.parse(xml).getroot()
        n = rs.add_real_graces(picture, root.find("part"), symbols, cuts, tops, staff.unit, rng, gen.KEY_ALTERS, rng.choice([0.12, 0.25, 0.5, 0.8]))
        if n:
            out.append((f"{name}_g{i}", picture, ET.tostring(root, encoding="utf-8", xml_declaration=True)))
    return out


def build(out_dir: str, zip_path: str, num_hard: int, num_atlas: int, copies: int, val_only: int, val_exclude: set[int], seed: int = 1515) -> dict:
    import zipfile
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor

    import dataset_split

    r3, r4 = os.path.join(HERE, "noisy_student_real_r3"), os.path.join(HERE, "noisy_student_real_r4")
    gold = os.path.join(REPO, "omr_review_app", "check", "train_gold")
    meta = gen.build_training_pack(out_dir, num_synthetic=0, seed=seed, zip_path=None, dynamic_mode=True, noisy_student_dir=r3, recombine_ratio=0,
                                   extra_gold_dir=gold, val_only_dir=r4, val_only_count=val_only, val_only_exclude=val_exclude)
    samples = []
    for s in meta["samples"]:
        if s["sampleId"] in UNLABELLED_GRACES:
            for k in ("image", "musicxml"):
                os.remove(os.path.join(out_dir, s[k]))
        else:
            samples.append(s)
    val_kuis = {s["pieceId"] for s in samples if s["source"] == "real_val_only"}

    with open(os.path.join(HERE, "real_symbols", "tokens_v13.json"), encoding="utf-8") as f:
        tokens = json.load(f)
    jobs = [(s["sampleId"], os.path.join(out_dir, s["image"]), os.path.join(out_dir, s["musicxml"]), tokens[s["sampleId"]], copies, seed + i)
            for i, s in enumerate(samples) if s["source"] in ("noisy_student_real", "real_gold") and s["sampleId"] in tokens]
    piece = {s["sampleId"]: s["pieceId"] for s in samples}
    # printed grace notes of round 4 (labels agreed by two models, places known from modal_tokens / v13)
    with open(os.path.join(HERE, "real_symbols", "tokens_r4_graces.json"), encoding="utf-8") as f:
        r4_tokens = json.load(f)
    have = {s["sampleId"] for s in samples}
    for i, (sid, sym) in enumerate(sorted(r4_tokens.items())):
        kui = "ns_" + sid.split("_")[1].split("-")[0]
        if sid in have or sid in UNLABELLED_GRACES or kui in val_kuis:
            continue
        for k, folder, ext in (("image", "images", "png"), ("musicxml", "musicxml", "musicxml")):
            shutil.copy2(os.path.join(r4, folder, f"{sid}.{ext}"), os.path.join(out_dir, "noisy_student", folder, f"{sid}.{ext}"))
        for n in range(2):  # twice as often as other real staves
            samples.append({"sampleId": f"{sid}_r{n}", "pieceId": kui, "source": "real_variant", "image": f"noisy_student/images/{sid}.png",
                            "musicxml": f"noisy_student/musicxml/{sid}.musicxml"})
        piece[sid] = kui
        jobs.append((sid, os.path.join(r4, "images", sid + ".png"), os.path.join(r4, "musicxml", sid + ".musicxml"), sym, copies, seed + 5000 + i))
    with ProcessPoolExecutor(4) as pool:
        for job, made in zip(jobs, pool.map(_graft, jobs, chunksize=8)):
            for name, picture, xml in made:
                cv2.imwrite(os.path.join(out_dir, "noisy_student", "images", name + ".png"), picture)
                with open(os.path.join(out_dir, "noisy_student", "musicxml", name + ".musicxml"), "wb") as f:
                    f.write(xml)
                samples.append({"sampleId": name, "pieceId": piece[job[0]], "source": "real_variant", "image": f"noisy_student/images/{name}.png",
                                "musicxml": f"noisy_student/musicxml/{name}.musicxml"})
    # synthetic staves
    rng, atlas = random.Random(seed), Atlas(random.Random(seed + 1))
    pool_bars = gen.build_real_measure_pool(sorted(glob.glob(os.path.join(r3, "musicxml", "*.musicxml"))))
    exam = [os.path.join(REPO, "benchmarks", "synthetic_kuis", "pred", "real_v13_heal", f"real_{p}.musicxml") for p in exam_page_ids()]
    locked = [os.path.join(REPO, "dombra_dataset", json.loads(line)["musicxmlRelPath"]) for line in open(os.path.join(REPO, "dombra_dataset", "manifest.jsonl"), encoding="utf-8") if line.strip()]
    guard = dataset_split.LeakDetector(locked + exam + sorted(glob.glob(os.path.join(REPO, "benchmarks", "synthetic_kuis", "gold", "*.musicxml"))))
    kinds = ["hard"] * num_hard + ["atlas"] * num_atlas
    rng.shuffle(kinds)
    paths = []
    for i, kind in enumerate(kinds, 1):
        for _ in range(30):
            root = atlas.system() if kind == "atlas" else gen.generate_hard_system_xml(rng, pool_bars)
            if guard.check_root(root) is None:
                break
        paths.append(os.path.join(out_dir, "synthetic", "musicxml", f"{kind}_{i:05d}.musicxml"))
        ET.ElementTree(root).write(paths[-1], encoding="utf-8", xml_declaration=True)
    engraved = render(paths, os.path.join(out_dir, "synthetic", "images"), seed, style_count=max(8, len(paths) // 60))
    for p in paths:
        png = os.path.join(out_dir, "synthetic", "images", os.path.basename(p)[:-9] + ".png")
        with gen.Image.open(png) as im:
            marked = gen._draw_dombra_overlays(im.convert("L"), rng)
        marked.save(png, optimize=True)
        name = os.path.basename(p)[:-9]
        samples.append({"sampleId": name, "source": "synthetic", "image": f"synthetic/images/{name}.png", "musicxml": f"synthetic/musicxml/{name}.musicxml",
                        "difficulty": rng.choice([1, 1, 2]) if name.startswith("atlas") else rng.choice([1, 2, 3])})
    # nothing may overlap the locked test, the hard exam or the ten synthetic test kuis
    keep = []
    for s in samples:
        hit = guard.check(os.path.join(out_dir, s["musicxml"]))
        if hit:
            print("dropped, overlaps", os.path.basename(hit), s["sampleId"], s["source"])
        else:
            keep.append(s)
    meta.update(samples=keep, hardMix=True, bends=True, generatorVersion="v15", syntheticCount=len(paths), engravedBy=dict(Counter(v.split()[0] for v in engraved.values())),
                realVariantCount=sum(s["source"] == "real_variant" for s in keep), dynamicDegrade=True)
    with open(os.path.join(out_dir, "pack_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    used = {s[k] for s in keep for k in ("image", "musicxml")}
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder, _, files in os.walk(out_dir):
            for fn in sorted(files):
                rel = os.path.relpath(os.path.join(folder, fn), out_dir)
                if rel in used or not rel.startswith(("synthetic/", "noisy_student/", "real_gold/")):
                    zf.write(os.path.join(folder, fn), rel)
    print("samples", dict(Counter(s["source"] for s in keep)), "| zip", os.path.getsize(zip_path) // 2**20, "MB")
    return meta


def exam_page_ids() -> list[str]:
    with open(os.path.join(REPO, "omr_review_app", "check", "queue.json"), encoding="utf-8") as f:
        return sorted({x["id"][:5] for x in json.load(f) if x["role"] == "exam"})


if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out-dir", default=os.path.join(HERE, "build_pack_v15"))
    a.add_argument("--zip", default=os.path.join(HERE, "dombra_train_pack_v15.zip"))
    a.add_argument("--hard", type=int, default=3000)
    a.add_argument("--atlas", type=int, default=1800)
    a.add_argument("--copies", type=int, default=3)
    a.add_argument("--val-exclude", default="", help="kui ids that must stay out of validation, comma-separated")
    o = a.parse_args()
    build(o.out_dir, o.zip, o.hard, o.atlas, o.copies, 40, {int(x) for x in o.val_exclude.split(",") if x})
