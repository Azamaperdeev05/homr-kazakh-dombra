#!/usr/bin/env python3
"""
Generate all publication-grade charts, real-vs-OMR comparison photos, and animated GIFs
for `README.md` directly from verified benchmark JSON and real Kazakh sheet-music assets.

Outputs into `docs/assets/`:
  1. benchmark_progression.png       (3-panel: World Classical, Kazakh Dombra, Hallucination Drop)
  2. degradation_profiles_chart.png  (2-panel: 6 PDF Scan Profiles — OMR-NED & Exact Note F1)
  3. training_efficiency.png         (2-panel: T4 Throughput v2->v3 & Validation Error Drop)
  4. real_vs_omr_comparison.png      (Real Qosalqa & Aday scans vs clean Verovio MusicXML output)
  5. hero_pipeline_demo.gif          (Animated laser-scan wipe: Archival Scan -> Digital MusicXML)
  6. pdf_twin_degradations.gif       (Animated showcase cycling all 6 Kazakh PDF degradation profiles)
  7. review_workbench.png            (Verified screenshot of the interactive OMR Review Workbench)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(REPO_ROOT, "docs", "assets")
BENCH_JSON = os.path.join(REPO_ROOT, "benchmarks", "results", "world_benchmark_results.json")
STRESS_DIR = os.path.join(REPO_ROOT, "benchmarks", "pdf_twin_stress_30")
V2_METRICS = os.path.join(REPO_ROOT, "models", "homr_dombra_v2", "metrics.json")
V3_METRICS = os.path.join(REPO_ROOT, "models", "homr_dombra_v3", "metrics.json")

# Editorial publication palette (crisp on both GitHub Light & Dark themes)
BG_CARD = "#FFFFFF"
BG_SUBTLE = "#F8FAFC"
BORDER = "#E2E8F0"
INK_DARK = "#0F172A"
INK_MID = "#475569"
INK_LIGHT = "#64748B"

C_STOCK = "#94A3B8"    # Slate gray (Stock homr baseline)
C_V2 = "#3B82F6"       # Crisp cobalt blue (v2)
C_V3 = "#0F766E"       # Deep emerald teal (v3 — hero color)
C_V3_LIGHT = "#14B8A6" # Accent teal
C_EXT = "#CBD5E1"      # Light slate (external models)
C_WARN = "#D97706"     # Amber accent

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "figure.facecolor": BG_CARD,
    "axes.facecolor": BG_CARD,
    "text.color": INK_DARK,
    "axes.labelcolor": INK_DARK,
    "xtick.color": INK_MID,
    "ytick.color": INK_MID,
})


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _style_ax(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.set_axisbelow(True)


def make_benchmark_progression(bench: dict) -> None:
    """3-panel executive chart: International Classical, Kazakh Dombra, Unseen Hallucination Drop."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=220)
    fig.patch.set_facecolor(BG_CARD)

    # --- Panel 1: International Classical OMR Benchmarks ---
    ax = axes[0]
    _style_ax(ax, "y")
    b_pol = bench["polish_scores"]
    b_smb = bench["PRAIG_SMB"]

    labels = ["Polish-Scores\n(musicdiff NED)", "PRAIG/SMB-20\n(Native NED)", "PRAIG/SMB-10\n(Native NED)"]
    stock_vals = [
        b_pol["stock_homr"]["summaryAll"]["musicdiffOmrNedPct"],
        b_smb["stock_homr"]["summaryAll"]["nativeNedPct"],
        b_smb["stock_homr"]["summaryFirst10"]["nativeNedPct"],
    ]
    v2_vals = [
        b_pol["homr_dombra_v2"]["summaryAll"]["musicdiffOmrNedPct"],
        b_smb["homr_dombra_v2"]["summaryAll"]["nativeNedPct"],
        b_smb["homr_dombra_v2"]["summaryFirst10"]["nativeNedPct"],
    ]
    v3_vals = [
        b_pol["homr_dombra_v3"]["summaryAll"]["musicdiffOmrNedPct"],
        b_smb["homr_dombra_v3"]["summaryAll"]["nativeNedPct"],
        b_smb["homr_dombra_v3"]["summaryFirst10"]["nativeNedPct"],
    ]

    x = np.arange(len(labels))
    w = 0.25
    b1 = ax.bar(x - w, stock_vals, w, label="Stock homr", color=C_STOCK, zorder=3)
    b2 = ax.bar(x, v2_vals, w, label="homr_dombra_v2", color=C_V2, zorder=3)
    b3 = ax.bar(x + w, v3_vals, w, label="homr_dombra_v3", color=C_V3, zorder=3)

    for bars, fw in [(b1, "normal"), (b2, "normal"), (b3, "bold")]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}%",
                ha="center", va="bottom", fontsize=8.3, fontweight=fw,
                color=C_V3 if fw == "bold" else INK_MID,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 25.5)
    ax.set_ylabel("Error Rate — NED % (Lower is Better)", fontsize=9.5, fontweight="bold")
    ax.set_title("A. International Classical Benchmarks\n(Beats Stock on Both European & ISMIR SMB)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor=BG_SUBTLE, edgecolor=BORDER, fontsize=8.3, loc="upper right")

    # --- Panel 2: Kazakh Dombra Accuracy (musicdiff OMR-NED) ---
    ax = axes[1]
    _style_ax(ax, "y")
    q = bench["kazakh_qosalqa_gold"]
    s30 = bench["kazakh_pdf_twin_stress_30"]

    labels2 = ["Qosalqa Gold\n(3p, 99 bars — RAW)", "Qosalqa Gold\n(+ Post-Processor)", "PDF-Twin Stress 30\n(Unseen 6 Profiles)"]
    stock2 = [
        q["stock_homr_raw"]["musicdiff"]["default"]["omrNedPct"],
        q["stock_homr_raw"]["musicdiff"]["default"]["omrNedPct"],
        s30["stock_homr_raw"]["overall"]["omrNedPct"],
    ]
    v2_2 = [
        q["homr_dombra_v2_raw"]["musicdiff"]["default"]["omrNedPct"],
        q["homr_dombra_v2_postprocessed"]["musicdiff"]["default"]["omrNedPct"],
        s30["homr_dombra_v2_postprocessed"]["overall"]["omrNedPct"],
    ]
    v3_2 = [
        q["homr_dombra_v3_raw"]["musicdiff"]["default"]["omrNedPct"],
        q["homr_dombra_v3_postprocessed"]["musicdiff"]["default"]["omrNedPct"],
        s30["homr_dombra_v3_postprocessed"]["overall"]["omrNedPct"],
    ]

    x2 = np.arange(len(labels2))
    b1 = ax.bar(x2 - w, stock2, w, label="Stock homr (raw)", color=C_STOCK, zorder=3)
    b2 = ax.bar(x2, v2_2, w, label="homr_dombra_v2", color=C_V2, zorder=3)
    b3 = ax.bar(x2 + w, v3_2, w, label="homr_dombra_v3", color=C_V3, zorder=3)

    for bars, fw in [(b1, "normal"), (b2, "normal"), (b3, "bold")]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}%",
                ha="center", va="bottom", fontsize=8.2, fontweight=fw,
                color=C_V3 if fw == "bold" else INK_MID,
            )

    ax.annotate(
        "2.64x lower error", xy=(2 + w, v3_2[2] + 1.5), xytext=(1.55, 16.0),
        arrowprops=dict(arrowstyle="->", color=C_V3, lw=1.3),
        fontsize=8.8, fontweight="bold", color=C_V3,
        bbox=dict(boxstyle="round,pad=0.25", fc="#CCFBF1", ec=C_V3, lw=0.8),
    )
    ax.set_xticks(x2)
    ax.set_xticklabels(labels2, fontsize=8.8)
    ax.set_ylim(0, 21.5)
    ax.set_ylabel("musicdiff OMR-NED % (Lower is Better)", fontsize=9.5, fontweight="bold")
    ax.set_title("B. Kazakh Dombra OMR Benchmarks\n(Real Full Score & Unseen Degraded Scans)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor=BG_SUBTLE, edgecolor=BORDER, fontsize=8.3, loc="upper right")

    # --- Panel 3: Hallucination Elimination on Unseen Real Kazakh Books ---
    ax = axes[2]
    _style_ax(ax, "y")
    ad = bench["kazakh_unseen_real_pdfs"]["aday"]
    sz = bench["kazakh_unseen_real_pdfs"]["sarzhaylau"]

    labels3 = ["Aday (3p)\nSpurious F4 Clefs\n(RAW Neural)", "Sarzhaylau (3p)\nSpurious 2-Staff\n(RAW -> +PP)", "Sarzhaylau (3p)\nStray Rests\n(RAW -> +PP)"]
    stock3 = [
        ad["stock_homr_raw"]["spuriousF4"],
        sz["stock_homr_raw"]["multiStaffTags"],
        sz["stock_homr_raw"]["rests"],
    ]
    v2_3 = [
        ad["homr_dombra_v2_raw"]["spuriousF4"],
        sz["homr_dombra_v2_raw"]["multiStaffTags"],
        sz["homr_dombra_v2_raw"]["rests"],
    ]
    v3_3 = [
        ad["homr_dombra_v3_raw"]["spuriousF4"],
        sz["homr_dombra_v3_postprocessed"]["multiStaffTags"],
        sz["homr_dombra_v3_postprocessed"]["rests"],
    ]

    x3 = np.arange(len(labels3))
    b1 = ax.bar(x3 - w, stock3, w, label="Stock homr (raw)", color=C_STOCK, zorder=3)
    b2 = ax.bar(x3, v2_3, w, label="v2 (raw)", color=C_V2, zorder=3)
    b3 = ax.bar(x3 + w, v3_3, w, label="v3 (raw / +PP)", color=C_V3, zorder=3)

    for bars, fw in [(b1, "normal"), (b2, "normal"), (b3, "bold")]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.55, f"{int(h)}",
                ha="center", va="bottom", fontsize=9.0, fontweight=fw,
                color=C_V3 if fw == "bold" else INK_MID,
            )

    ax.annotate(
        "100% eliminated\n(0 clefs RAW!)", xy=(0 + w, 2.3), xytext=(0.15, 22.0),
        arrowprops=dict(arrowstyle="->", color=C_V3, lw=1.3),
        fontsize=8.5, fontweight="bold", color=C_V3,
        bbox=dict(boxstyle="round,pad=0.25", fc="#CCFBF1", ec=C_V3, lw=0.8),
    )
    ax.set_xticks(x3)
    ax.set_xticklabels(labels3, fontsize=8.5)
    ax.set_ylim(0, 38)
    ax.set_ylabel("Hallucinated Artifact Count (Lower is Better)", fontsize=9.5, fontweight="bold")
    ax.set_title("C. Unseen Real Kazakh PDF Audits\n(Structural Hallucination Elimination)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor=BG_SUBTLE, edgecolor=BORDER, fontsize=8.3, loc="upper left")

    fig.suptitle(
        "HOMR Kazakh Dombra (v3.0.0) — World-Standard & Domain Benchmark Progression",
        fontsize=13.5, fontweight="bold", color=INK_DARK, y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(ASSETS_DIR, "benchmark_progression.png")
    fig.savefig(out, dpi=220, facecolor=BG_CARD)
    plt.close(fig)
    print("Saved:", out)


def make_degradation_profiles_chart(bench: dict) -> None:
    """2-panel horizontal breakdown across all 6 PDF scan degradation profiles."""
    s30 = bench["kazakh_pdf_twin_stress_30"]
    order = [
        ("low_res_photocopy", "Low-Res Photocopy"),
        ("clean_digital", "Clean Digital PDF"),
        ("harsh_1bit_inkbleed", "Harsh 1-Bit Ink Bleed"),
        ("soft_scan", "Soft Grayscale Scan"),
        ("thick_press", "Dense Soviet Thick Press"),
        ("broken_toner_faded", "Broken Toner / Faded"),
    ]

    names = [lbl for _, lbl in order]
    st_ned = [s30["stock_homr_raw"]["byProfile"][k]["omrNedPct"] for k, _ in order]
    v3_ned = [s30["homr_dombra_v3_postprocessed"]["byProfile"][k]["omrNedPct"] for k, _ in order]
    st_f1 = [s30["stock_homr_raw"]["byProfile"][k]["noteF1Pct"] for k, _ in order]
    v3_f1 = [s30["homr_dombra_v3_postprocessed"]["byProfile"][k]["noteF1Pct"] for k, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=220, sharey=True)
    fig.patch.set_facecolor(BG_CARD)
    y = np.arange(len(names))
    h = 0.34

    # Left: OMR-NED (Lower is better)
    _style_ax(ax1, "x")
    ax1.barh(y + h / 2, st_ned, h, label="Stock homr (raw)", color=C_STOCK, zorder=3)
    ax1.barh(y - h / 2, v3_ned, h, label="homr_dombra_v3 + PP", color=C_V3, zorder=3)

    for i, (sv, vv) in enumerate(zip(st_ned, v3_ned)):
        ax1.text(sv + 0.4, y[i] + h / 2, f"{sv:.2f}%", va="center", fontsize=8.6, color=INK_MID)
        ratio = sv / max(vv, 0.01)
        tag = f"  ({ratio:.1f}x better)" if ratio >= 2.0 else ""
        ax1.text(vv + 0.4, y[i] - h / 2, f"{vv:.2f}%{tag}", va="center", fontsize=8.6, fontweight="bold", color=C_V3)

    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.8, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 30)
    ax1.set_xlabel("musicdiff OMR-NED % (Lower is Better)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Notation Edit Distance by Scan Degradation Profile", fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(frameon=True, facecolor=BG_SUBTLE, edgecolor=BORDER, fontsize=8.8, loc="lower right")

    # Right: Exact Pitch+Rhythm Note F1 (Higher is better)
    _style_ax(ax2, "x")
    ax2.barh(y + h / 2, st_f1, h, label="Stock homr (raw)", color=C_STOCK, zorder=3)
    ax2.barh(y - h / 2, v3_f1, h, label="homr_dombra_v3 + PP", color=C_V3_LIGHT, zorder=3)

    for i, (sv, vv) in enumerate(zip(st_f1, v3_f1)):
        ax2.text(sv + 0.6, y[i] + h / 2, f"{sv:.1f}%", va="center", fontsize=8.6, color=INK_MID)
        delta = vv - sv
        dtxt = f" (+{delta:.1f} pp)" if delta >= 2.0 else ""
        ax2.text(vv + 0.6, y[i] - h / 2, f"{vv:.1f}%{dtxt}", va="center", fontsize=8.6, fontweight="bold", color=C_V3)

    ax2.set_xlim(60, 114)
    ax2.set_xlabel("Exact Pitch + Rhythm Note F1 % (Higher is Better)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Exact Note Accuracy Across All 6 Scan Profiles", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor=BG_SUBTLE, edgecolor=BORDER, fontsize=8.8, loc="lower right")

    fig.suptitle(
        "Held-Out 30-Stave PDF-Twin Kazakh Stress Test (seed=9999) — 6/6 Profiles Improved",
        fontsize=13.2, fontweight="bold", color=INK_DARK, y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(ASSETS_DIR, "degradation_profiles_chart.png")
    fig.savefig(out, dpi=220, facecolor=BG_CARD)
    plt.close(fig)
    print("Saved:", out)


def make_training_efficiency_chart() -> None:
    """2-panel chart: T4 GPU Turbo Throughput (v2 -> v3) & Validation Component Error Drop."""
    v2 = json.load(open(V2_METRICS, "r", encoding="utf-8"))
    v3 = json.load(open(V3_METRICS, "r", encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.9), dpi=220)
    fig.patch.set_facecolor(BG_CARD)

    # Panel 1: T4 Throughput & Scale (v2 vs v3 Turbo)
    _style_ax(ax1, "y")
    metrics_lbl = ["Unique Scan Views\n(thousands)", "Throughput on Free T4\n(samples / sec)", "Total Time on T4\n(minutes)"]
    v2_views = (v2["trainSamples"] * v2["epochs"]) / 1000.0
    v3_views = (v3["trainSamples"] * v3["epochs"]) / 1000.0
    v2_sps = (v2["trainSamples"] * v2["epochs"]) / v2["durationSec"]
    v3_sps = (v3["trainSamples"] * v3["epochs"]) / v3["durationSec"]
    v2_min = v2["durationSec"] / 60.0
    v3_min = v3["durationSec"] / 60.0

    vals_v2 = [v2_views, v2_sps, v2_min]
    vals_v3 = [v3_views, v3_sps, v3_min]
    x = np.arange(len(metrics_lbl))
    w = 0.34
    b1 = ax1.bar(x - w / 2, vals_v2, w, label="v2 (bs=8, static PNG)", color=C_V2, zorder=3)
    b2 = ax1.bar(x + w / 2, vals_v3, w, label="v3 Turbo (bs=12, fused AdamW, dynamic)", color=C_V3, zorder=3)

    fmts = ["{:.1f}k", "{:.1f}/s", "{:.1f}m"]
    for i in range(len(metrics_lbl)):
        ax1.text(x[i] - w / 2, vals_v2[i] + 0.5, fmts[i].format(vals_v2[i]), ha="center", va="bottom", fontsize=8.8, color=INK_MID)
        ax1.text(x[i] + w / 2, vals_v3[i] + 0.5, fmts[i].format(vals_v3[i]), ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_V3)

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_lbl, fontsize=9.2)
    ax1.set_ylim(0, 29.5)
    ax1.set_ylabel("Value", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Tesla T4 GPU Optimization (v2 -> v3 Turbo)\n3.1x More Data Trained Faster on the Same Free T4", fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(frameon=True, facecolor=BG_SUBTLE, edgecolor=BORDER, fontsize=8.4, loc="upper left")

    # Panel 2: Validation Error Rate Drop (Baseline -> v3 on 253 dynamic degraded staves)
    _style_ax(ax2, "y")
    bv = v3["baselineVal"]
    fv = v3["finetunedVal"]
    comp_lbl = ["Overall\nToken Err", "Rhythm\nErr", "Pitch\nErr", "Accidentals\n(Lift) Err", "Slur\nErr"]
    keys = ["eval_accuracy", "eval_rhythm_accuracy", "eval_pitch_accuracy", "eval_lift_accuracy", "eval_slurs_accuracy"]
    base_err = [(1.0 - bv[k]) * 100.0 for k in keys]
    ft_err = [max((1.0 - fv[k]) * 100.0, 0.001) for k in keys]  # floor at 0.001% for log plot

    x2 = np.arange(len(comp_lbl))
    b1 = ax2.bar(x2 - w / 2, base_err, w, label="Pretrained Stock homr", color=C_STOCK, zorder=3)
    b2 = ax2.bar(x2 + w / 2, ft_err, w, label="homr_dombra_v3", color=C_V3, zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylim(0.0005, 4.5)

    for i in range(len(comp_lbl)):
        ax2.text(x2[i] - w / 2, base_err[i] * 1.18, f"{base_err[i]:.2f}%", ha="center", va="bottom", fontsize=8.3, color=INK_MID)
        real_e = (1.0 - fv[keys[i]]) * 100.0
        lbl_e = "0.000%" if real_e < 1e-6 else f"{real_e:.3f}%"
        ax2.text(x2[i] + w / 2, ft_err[i] * 1.22, lbl_e, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_V3)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(comp_lbl, fontsize=9.0)
    ax2.set_ylabel("Validation Token Error Rate % (Log Scale)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Per-Component Token Error Collapse (253 Dynamic Val Staves)\n60x Overall Error Reduction | 100.0% Accidental Accuracy", fontsize=10.5, fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor=BG_SUBTLE, edgecolor=BORDER, fontsize=8.4, loc="upper right")

    fig.suptitle(
        "Colab Tesla T4 Training Efficiency & Per-Component Accuracy Gains",
        fontsize=13.0, fontweight="bold", color=INK_DARK, y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(ASSETS_DIR, "training_efficiency.png")
    fig.savefig(out, dpi=220, facecolor=BG_CARD)
    plt.close(fig)
    print("Saved:", out)


def _render_svgs_to_pngs(pairs: list[tuple[str, str, int]]) -> None:
    """Render Verovio SVGs cleanly to high-res white-background PNGs using uvx cairosvg."""
    spec = [{"svg": s, "png": p, "w": w} for s, p, w in pairs]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(spec, tf)
        spec_p = tf.name
    code = """
import json, sys, cairosvg
for it in json.load(open(sys.argv[1])):
    cairosvg.svg2png(url=it['svg'], write_to=it['png'], background_color='white', output_width=it['w'])
"""
    env = dict(os.environ)
    env["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:" + env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    subprocess.run(
        ["uvx", "--python", "3.12", "--with", "cairosvg", "python", "-c", code, spec_p],
        env=env, check=True,
    )
    os.remove(spec_p)


def _fit_panel(im: Image.Image, target_w: int, max_h: int) -> Image.Image:
    im = im.convert("RGB")
    scale = min(target_w / im.width, max_h / im.height)
    nw = max(1, int(round(im.width * scale)))
    nh = max(1, int(round(im.height * scale)))
    r = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, max_h), (255, 255, 255))
    canvas.paste(r, ((target_w - nw) // 2, (max_h - nh) // 2))
    return canvas


def make_real_comparison_and_hero_gif() -> None:
    """Create high-res Real-vs-OMR visual proof photo AND animated hero laser-scan GIF."""
    q_orig = os.path.join(REPO_ROOT, "omr_review_app", "data", "qosalqa", "orig", "sys_01.png")
    q_svg = os.path.join(REPO_ROOT, "omr_review_app", "data", "qosalqa", "svgs", "sys_01.svg")
    a_orig = os.path.join(REPO_ROOT, "omr_review_app", "data", "aday", "orig", "sys_01.png")
    a_v3_svg = os.path.join(REPO_ROOT, "docs", "assets", "_aday_v3_sys01.svg")
    a_svg = a_v3_svg if os.path.isfile(a_v3_svg) else os.path.join(REPO_ROOT, "omr_review_app", "data", "aday", "svgs", "sys_01.svg")

    with tempfile.TemporaryDirectory() as tmp:
        q_omr_p = os.path.join(tmp, "q_omr.png")
        a_omr_p = os.path.join(tmp, "a_omr.png")
        _render_svgs_to_pngs([(q_svg, q_omr_p, 1320), (a_svg, a_omr_p, 1320)])

        q_in = _fit_panel(Image.open(q_orig), 1240, 184)
        q_out = _fit_panel(Image.open(q_omr_p), 1240, 184)
        a_in = _fit_panel(Image.open(a_orig), 1240, 184)
        a_out = _fit_panel(Image.open(a_omr_p), 1240, 184)

        f_title = _load_font(22, bold=True)
        f_sub = _load_font(15, bold=False)
        f_badge = _load_font(14, bold=True)

        # --- 1. Static Real-vs-OMR Comparison Card ---
        W, H = 1320, 1110
        card = Image.new("RGB", (W, H), (248, 250, 252))
        dr = ImageDraw.Draw(card)

        dr.rectangle([0, 0, W, 76], fill=(15, 23, 42))
        dr.text((34, 16), "Real Archival Kazakh Dombra Scans  ->  Digital MusicXML (homr_dombra_v3)", font=f_title, fill=(255, 255, 255))
        dr.text((34, 48), "Original 300 DPI PDF crops directly above Verovio-engraved OMR output (multi-meter 5/8 & dense Aday double-stops)", font=f_sub, fill=(148, 163, 184))

        blocks = [
            ("1. Qosalqa — Dina Nurpeisova (5/8 meter, double-stops, bowing П/V overlays)", q_in, q_out, 96),
            ("2. Aday — Kurmangazy (Unseen Real PDF: 15 spurious F4 clefs in stock -> 0 in v3 RAW)", a_in, a_out, 604),
        ]
        for heading, im_in, im_out, y0 in blocks:
            dr.rounded_rectangle([24, y0, W - 24, y0 + 486], radius=12, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
            dr.text((42, y0 + 12), heading, font=_load_font(17, bold=True), fill=(15, 23, 42))

            # Original scan box
            dr.rounded_rectangle([40, y0 + 42, 215, y0 + 66], radius=6, fill=(226, 232, 240))
            dr.text((52, y0 + 46), "ORIGINAL PDF SCAN", font=f_badge, fill=(51, 65, 85))
            card.paste(im_in, (40, y0 + 70))
            dr.rectangle([40, y0 + 70, 40 + 1240, y0 + 70 + 184], outline=(226, 232, 240), width=1)

            # Digital OMR box (full uncropped panel!)
            dr.rounded_rectangle([40, y0 + 264, 310, y0 + 288], radius=6, fill=(204, 251, 241))
            dr.text((52, y0 + 268), "HOMR_DOMBRA_V3  MUSICXML", font=f_badge, fill=(15, 118, 110))
            card.paste(im_out, (40, y0 + 292))
            dr.rectangle([40, y0 + 292, 40 + 1240, y0 + 292 + 184], outline=(153, 246, 228), width=2)

        out_cmp = os.path.join(ASSETS_DIR, "real_vs_omr_comparison.png")
        card.save(out_cmp, optimize=True)
        print("Saved:", out_cmp)

        # --- 2. Animated Hero GIF (Smooth Left-to-Right Scan Reveal on Qosalqa & Aday) ---
        GW, GH = 1040, 355
        scenes = [
            (
                "Qosalqa (Dina Nurpeisova) — 5/8 Kazakh Dombra Scan",
                _fit_panel(Image.open(q_orig), 980, 215),
                _fit_panel(Image.open(q_omr_p), 980, 215),
                "Qosalqa Gold: OMR-NED 17.18% -> 9.63%  |  Pitch F1: 99.17%  |  Spurious Clefs: 0",
            ),
            (
                "Aday (Kurmangazy) — Unseen Vintage Kazakh Book Scan",
                _fit_panel(Image.open(a_orig), 980, 215),
                _fit_panel(Image.open(a_omr_p), 980, 215),
                "Unseen Aday (3p, 85 bars): Spurious Bass F4 Clefs 15 -> 0 RAW  |  Polish-Scores: 18.56%",
            ),
        ]

        frames: list[Image.Image] = []
        durations: list[int] = []
        fh = _load_font(18, bold=True)
        fs = _load_font(13, bold=True)
        ff = _load_font(14, bold=True)

        for title_s, img_src, img_dst, footer_s in scenes:
            # Wipe steps: hold original -> 18 smooth scan sweep steps -> hold clean digital result
            sweep_fracs = [0.0] + [i / 16.0 for i in range(1, 17)] + [1.0]
            for idx_f, frac in enumerate(sweep_fracs):
                frame = Image.new("RGB", (GW, GH), (255, 255, 255))
                d = ImageDraw.Draw(frame)

                # Top bar
                d.rectangle([0, 0, GW, 56], fill=(15, 23, 42))
                d.text((28, 10), title_s, font=fh, fill=(255, 255, 255))
                stage_txt = "INPUT: ARCHIVAL PDF SCAN" if frac == 0.0 else (
                    "OUTPUT: HOMR_DOMBRA_V3 MUSICXML" if frac == 1.0 else "TRANSCRIBING WITH HOMR_DOMBRA_V3 (ONNX FP16)..."
                )
                pill_bg = (71, 85, 105) if frac == 0.0 else ((15, 118, 110) if frac == 1.0 else (37, 99, 235))
                d.rounded_rectangle([28, 34, 430, 52], radius=4, fill=pill_bg)
                d.text((38, 36), stage_txt, font=fs, fill=(255, 255, 255))

                # Composite split scan -> digital reveal
                split_x = int(round(980 * frac))
                comp = img_src.copy()
                if split_x > 0:
                    comp.paste(img_dst.crop((0, 0, split_x, 215)), (0, 0))
                frame.paste(comp, (30, 72))
                d.rectangle([30, 72, 30 + 980, 72 + 215], outline=(203, 213, 225), width=2)

                # Glowing emerald scanner line during wipe
                if 0.0 < frac < 1.0:
                    lx = 30 + split_x
                    d.rectangle([lx - 3, 68, lx + 3, 291], fill=(20, 184, 166))
                    d.rectangle([lx - 1, 68, lx + 1, 291], fill=(204, 251, 241))

                # Bottom metrics strip
                d.rectangle([0, GH - 48, GW, GH], fill=(241, 245, 249))
                d.line([(0, GH - 48), (GW, GH - 48)], fill=(203, 213, 225), width=1)
                d.text((28, GH - 33), footer_s, font=ff, fill=(15, 118, 110))

                frames.append(frame.convert("P", palette=Image.ADAPTIVE, colors=128))
                if idx_f == 0:
                    durations.append(1350)
                elif idx_f == len(sweep_fracs) - 1:
                    durations.append(2200)
                else:
                    durations.append(70)

        out_gif = os.path.join(ASSETS_DIR, "hero_pipeline_demo.gif")
        frames[0].save(
            out_gif, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True
        )
        print(f"Saved: {out_gif} ({os.path.getsize(out_gif)//1024} KB)")


def make_pdf_twin_degradations_gif(bench: dict) -> None:
    """Animated GIF cycling through all 6 real Kazakh PDF-Twin degradation profiles with live OMR-NED stats."""
    s30 = bench["kazakh_pdf_twin_stress_30"]
    profiles = [
        ("clean_digital", "stress_027_clean_digital.png", "1/6  Clean Digital Engraving", "Modern engraved PDF baseline (4 Verovio fonts + bowing marks)"),
        ("soft_scan", "stress_021_soft_scan.png", "2/6  Soft Grayscale Scan", "Paper grain, subtle blur, uneven scanner contrast"),
        ("harsh_1bit_inkbleed", "stress_001_harsh_1bit_inkbleed.png", "3/6  Harsh 1-Bit Ink Bleed", "Classic Qosalqa / Aday stark binary print + dust specks"),
        ("low_res_photocopy", "stress_011_low_res_photocopy.png", "4/6  Low-Res Photocopy (120-160 DPI)", "Chunky downscaled vintage photocopy edges"),
        ("thick_press", "stress_016_thick_press.png", "5/6  Dense Soviet Thick Press", "Heavy ink dilation where close noteheads almost touch"),
        ("broken_toner_faded", "stress_007_broken_toner_faded.png", "6/6  Broken Toner & Faded Staff Lines", "Sarzhaylau-style uneven illumination breaking thin lines"),
    ]

    GW, GH = 1040, 385
    f_h = _load_font(19, bold=True)
    f_sub = _load_font(14, bold=False)
    f_m = _load_font(15, bold=True)

    frames: list[Image.Image] = []
    for pkey, fname, title_p, desc_p in profiles:
        img_p = os.path.join(STRESS_DIR, "images", fname)
        im = Image.open(img_p).convert("RGB")
        # Crop out excess vertical white margin of 1600x480 stress page
        arr = np.array(im.convert("L"))
        ys = np.where((arr < 220).sum(axis=1) > 8)[0]
        if len(ys):
            y1 = max(0, int(ys[0]) - 24)
            y2 = min(im.height, int(ys[-1]) + 24)
            im = im.crop((60, y1, im.width - 60, y2))
        panel = _fit_panel(im, 980, 225)

        st = s30["stock_homr_raw"]["byProfile"][pkey]
        v3 = s30["homr_dombra_v3_postprocessed"]["byProfile"][pkey]

        frame = Image.new("RGB", (GW, GH), (255, 255, 255))
        d = ImageDraw.Draw(frame)

        # Header
        d.rectangle([0, 0, GW, 68], fill=(15, 23, 42))
        d.text((28, 12), f"Dynamic PDF-Twin Engine  —  {title_p}", font=f_h, fill=(255, 255, 255))
        d.text((28, 40), desc_p, font=f_sub, fill=(148, 163, 184))

        frame.paste(panel, (30, 82))
        d.rectangle([30, 82, 30 + 980, 82 + 225], outline=(203, 213, 225), width=2)

        # Footer metric bar
        d.rectangle([0, GH - 62, GW, GH], fill=(248, 250, 252))
        d.line([(0, GH - 62), (GW, GH - 62)], fill=(203, 213, 225), width=1)
        d.text(
            (30, GH - 46),
            f"Stock homr OMR-NED:  {st['omrNedPct']:.2f}%  (Note F1: {st['noteF1Pct']:.1f}%)",
            font=f_m, fill=(100, 116, 139),
        )
        d.text(
            (515, GH - 46),
            f"homr_dombra_v3 OMR-NED:  {v3['omrNedPct']:.2f}%  (Note F1: {v3['noteF1Pct']:.1f}%)",
            font=f_m, fill=(15, 118, 110),
        )

        # Progress dots
        for j in range(len(profiles)):
            cx = GW // 2 - 45 + j * 18
            cy = GH - 15
            col = (15, 118, 110) if j == profiles.index((pkey, fname, title_p, desc_p)) else (203, 213, 225)
            d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=col)

        frames.append(frame.convert("P", palette=Image.ADAPTIVE, colors=128))

    out_gif = os.path.join(ASSETS_DIR, "pdf_twin_degradations.gif")
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=1900, loop=0, optimize=True)
    print(f"Saved: {out_gif} ({os.path.getsize(out_gif)//1024} KB)")


def copy_workbench_screenshot() -> None:
    src = os.environ.get("WORKBENCH_SCREENSHOT", "")
    dst = os.path.join(ASSETS_DIR, "review_workbench.png")
    if src and os.path.isfile(src):
        im = Image.open(src).convert("RGB")
        if im.width > 1400:
            nh = int(round(im.height * (1400 / im.width)))
            im = im.resize((1400, nh), Image.Resampling.LANCZOS)
        im.save(dst, optimize=True)
        print(f"Saved: {dst} ({os.path.getsize(dst)//1024} KB)")


def main() -> None:
    os.makedirs(ASSETS_DIR, exist_ok=True)
    bench = json.load(open(BENCH_JSON, "r", encoding="utf-8"))["benchmarks"]
    make_benchmark_progression(bench)
    make_degradation_profiles_chart(bench)
    make_training_efficiency_chart()
    make_real_comparison_and_hero_gif()
    make_pdf_twin_degradations_gif(bench)
    copy_workbench_screenshot()


if __name__ == "__main__":
    main()
