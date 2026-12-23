#!/usr/bin/env python3
"""
Draws the pictures of README.md: the example, the animation and two charts.

  uvx --python 3.12 --with pillow --with numpy --with matplotlib python docs/make_figures.py READINGS
READINGS is a folder with the MusicXML that mula wrote for the staves in EXAMPLES (run_homr_custom.py on
dombra_dataset/images). Needs MuseScore (`mscore`) to engrave them. All scans used here are in dombra_dataset/.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(HERE, "assets")
EXAMPLES = [
    ("qosalqa_homr_sys_01", "Dina Nurpeisova, Qosalqa: 5/8, two voices, a repeat"),
    ("qosalqa_homr_sys_11", "Dina Nurpeisova, Qosalqa: a new meter in every bar, triplets"),
    ("qosalqa_homr_sys_14", "Dina Nurpeisova, Qosalqa: two voices, each with its own triplets"),
]
STYLE = """<?xml version="1.0"?><museScore version="4.50"><Style><pageWidth>%.2f</pageWidth><pageHeight>5</pageHeight>
<pagePrintableWidth>%.2f</pagePrintableWidth><pageEvenLeftMargin>0.2</pageEvenLeftMargin><pageOddLeftMargin>0.2</pageOddLeftMargin>
<pageEvenTopMargin>1</pageEvenTopMargin><pageOddTopMargin>1</pageOddTopMargin><spatium>1.75</spatium>
<showMeasureNumber>0</showMeasureNumber><lastSystemFillLimit>0</lastSystemFillLimit><showHeader>0</showHeader><showFooter>0</showFooter>
<hideInstrumentNameIfOneInstrument>1</hideInstrumentNameIfOneInstrument></Style></museScore>"""
BLUE, GRAY, INK, SOFT, LINE = "#257de0", "#b9b9b9", "#191919", "#666666", "#e6e6e6"
W = 1100


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    import matplotlib

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name), size)


def trim(im: Image.Image) -> Image.Image:
    a = np.array(im.convert("L")) < 160
    ys, xs = np.nonzero(a)
    return im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def engrave(xml: str, tmp: str) -> Image.Image:
    root = ET.parse(xml).getroot()
    for m in root.iter("measure"):
        for p in m.findall("print"):
            m.remove(p)
    for name in root.iter("part-name"):
        name.text = ""
    src, dst = os.path.join(tmp, "staff.musicxml"), os.path.join(tmp, "staff.png")
    ET.ElementTree(root).write(src, encoding="utf-8", xml_declaration=True)
    style = os.path.join(tmp, "style.mss")
    for width in np.arange(4.4, 16, 0.4):  # the narrowest page on which the staff stays on one line
        with open(style, "w", encoding="utf-8") as f:
            f.write(STYLE % (width + 0.4, width))
        for old in [f for f in os.listdir(tmp) if f.startswith("staff-")]:
            os.remove(os.path.join(tmp, old))
        subprocess.run(["mscore", "-S", style, "-T", "10", "-r", "300", "-o", dst, src], capture_output=True, check=False)
        im = Image.open(os.path.join(tmp, "staff-1.png")).convert("RGBA")
        page = Image.new("RGBA", im.size, "white")
        page.alpha_composite(im)
        out = trim(page.convert("L"))
        if out.height < 1.05 * 300:
            return out
    raise RuntimeError(f"{xml} does not fit on one line")


def panel(scan: Image.Image, score: Image.Image, caption: str, shown: float = 1.0, height: int | None = None) -> Image.Image:
    """Scan above, the reading below, uncovered from the left up to `shown`."""
    inner = W - 60
    a = scan.resize((inner, round(scan.height * inner / scan.width)), Image.LANCZOS)
    b = score.resize((inner, round(score.height * inner / score.width)), Image.LANCZOS)
    h = height or 58 + a.height + 62 + b.height + 30
    page = Image.new("L", (W, h), 255).convert("RGB")
    d = ImageDraw.Draw(page)
    d.text((30, 18), "Scan of an old book", font=font(17, True), fill=INK)
    d.text((W - 30, 20), caption, font=font(14), fill=SOFT, anchor="ra")
    page.paste(a.convert("RGB"), (30, 52))
    y = 52 + a.height + 16
    d.line((30, y, W - 30, y), fill=LINE, width=1)
    d.text((30, y + 14), "Read by mula", font=font(17, True), fill=BLUE)
    cut = int(inner * shown)
    if cut > 0:
        page.paste(b.crop((0, 0, cut, b.height)).convert("RGB"), (30, y + 50))
    if 0 < shown < 1:
        d.line((30 + cut, 52, 30 + cut, y + 50 + b.height), fill=BLUE, width=3)
    return page


def examples(readings: str) -> None:
    made = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, caption in EXAMPLES:
            scan = trim(Image.open(os.path.join(REPO, "dombra_dataset", "images", name + ".png")).convert("L"))
            made.append((scan, engrave(os.path.join(readings, name + ".musicxml"), tmp), caption))
    panel(*made[2]).save(os.path.join(OUT, "mula_example.png"), optimize=True)
    height = max(panel(*m).height for m in made)
    frames, times = [], []
    tones = Image.new("P", (1, 1))  # one palette for all frames: grays and the blue of mula
    tones.putpalette([v for k in range(20) for v in (k * 255 // 19,) * 3] + [37, 125, 224, 120, 175, 236, 185, 212, 245, 25, 25, 25])
    steps = 22
    for m in made:
        for i in range(steps + 1):
            frames.append(panel(*m, shown=i / steps, height=height).quantize(palette=tones, dither=Image.Dither.NONE))
            times.append(700 if i == 0 else 2200 if i == steps else 70)
    frames[0].save(os.path.join(OUT, "mula_demo.gif"), save_all=True, append_images=frames[1:], duration=times, loop=0, optimize=True)


def bars(path: str, title: str, subtitle: str, groups: list[tuple[str, list[tuple[str, float, str]]]], top: float, note: str) -> None:
    """Horizontal bars; mula in blue, everything it is compared with in gray."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Patch

    rows = sum(len(g[1]) for g in groups) + 0.75 * (len(groups) - 1)
    fig, ax = plt.subplots(figsize=(11, 1.75 + 0.42 * rows), dpi=160)
    fig.subplots_adjust(left=0.29, right=0.95, top=1 - 1.05 / (1.75 + 0.42 * rows), bottom=0.62 / (1.75 + 0.42 * rows))
    y, ticks = 0.0, []
    for label, items in groups:
        ys = []
        for who, value, text in items:
            color = BLUE if who == "mula" else GRAY
            r = top * 0.006
            ax.add_patch(FancyBboxPatch((r, y - 0.36 + 0.06), value - 2 * r, 0.6, boxstyle=f"round,pad=0,rounding_size={r}", mutation_aspect=8 / top * 4,
                                        color=color, linewidth=0))
            ax.add_patch(plt.Rectangle((0, y - 0.30), min(value, 3 * r), 0.6, color=color, linewidth=0))
            ax.text(value + top * 0.012, y, text, va="center", ha="left", fontsize=11.5, color=INK, fontweight="bold" if who == "mula" else "normal")
            ys.append(y)
            if len(groups) == 1:
                ticks.append((y, who))
            y += 1
        if len(groups) > 1:
            ticks.append((sum(ys) / len(ys), label))
        y += 0.75
    ax.set_xlim(0, top * 1.12)
    ax.set_ylim(y - 1.2, -0.55)
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=11.5, color=INK)
    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold" if tick.get_text() == "mula" else "normal")
    ax.set_xticks([])
    ax.tick_params(length=0)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#cfcfcf")
    total = 1.75 + 0.42 * rows
    fig.text(0.03, 1 - 0.36 / total, title, fontsize=16, fontweight="bold", color=INK)
    fig.text(0.03, 1 - 0.66 / total, subtitle, fontsize=11, color=SOFT)
    fig.text(0.03, 0.18 / total, note, fontsize=9, color=SOFT)
    if len(groups) > 1:
        fig.legend(handles=[Patch(color=GRAY, label="starting model"), Patch(color=BLUE, label="mula")], loc="upper right", bbox_to_anchor=(0.965, 1 - 0.14 / total),
                   ncol=2, frameon=False, fontsize=11, labelcolor=INK)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def charts() -> None:
    s = "starting model"
    bars(os.path.join(OUT, "mula_real_books.png"), "On real books", "Share read right, higher is better", [
        ("Bars fully right, hard lines", [(s, 65.9, "66%"), ("mula", 82.9, "83%")]),
        ("Printed grace notes found", [(s, 20.5, "21%"), ("mula", 79.5, "79%")]),
        ("Bars that fill their meter, 27 pages", [(s, 82.9, "83%"), ("mula", 90.6, "91%")]),
    ], 100, "20 hard lines (82 bars, 39 grace notes) and 27 pages, all from kuis that were not used in training.")
    bars(os.path.join(OUT, "mula_other_readers.png"), "On classical music", "Error on the first 10 pages of PRAIG/SMB, lower is better", [("", [
        ("mula", 16.2, "16.2%"), (s, 16.5, "16.5%"), ("oemer", 38.0, "38.0%"), ("Transcoda", 50.1, "50.1%"), ("SMT", 75.6, "75.6%")])], 80,
        "mula and the starting model: measured here. Others: published by the authors of the starting model, on 9 to 13 pages.")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if len(sys.argv) > 1:
        examples(sys.argv[1])
    charts()
