#!/usr/bin/env python3
"""
Error-Targeted Hard-Example Miner for `mula` v17+ (runs fast on Colab T4 or CPU).

Given a training pack with 100%-exact-label synthetic staves (Atlas v2) and a current
ONNX model (`models/mula/`), this script:
  1. Applies each of the 24 real-book / handwriting / phone styles to the synthetic staves.
  2. Runs current `mula` inference on every styled staff and compares predicted symbols
     against the 100%-exact ground-truth MusicXML tokens (normalized symbol edit distance).
  3. Measures EXACT error rates per visual style (1..24) and per musical mode
     (`kui_idioms`, `dombra_atlas`, `symbol_atlas`, `clefs_atlas`, `dense_complex`).
  4. Outputs `hard_mining_report.json` containing:
       - `styleWeights`: error-weighted sampling probabilities across all 24 styles
         (harder styles get up to 2.5x higher training focus, while easy styles keep a floor)
       - `hardSampleIds`: top-error synthetic sample IDs to oversample 2x-3x during T4 training
       - Detailed per-style & per-mode error tables for transparent inspection.

Usage (on Colab T4 inside `colab_finetune_worker.py` or standalone):
  python omr_training/mine_hard_synthetic_colab.py \
      --pack-dir /content/dombra_pack \
      --weights-dir /content/mula_weights \
      --homr-root /content/homr \
      --out-json /content/hard_mining_report.json
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import book_styles as bs
import train_helpers as th


def compute_targeted_weights(
    style_neds: dict[str, list[float]],
    base_weights: dict[str, float] | None = None,
    min_mult: float = 0.55,
    max_mult: float = 2.60,
) -> dict[str, float]:
    """
    Turn measured per-style mean NED into normalized training style weights.
    Styles where the current model makes more errors get higher probability (clamped to
    [min_mult, max_mult] relative to base weight so no style collapses to zero or dominates).
    """
    base = dict(base_weights or bs.STYLE_WEIGHTS_DEFAULT)
    means = {
        st: (sum(vals) / len(vals)) for st, vals in style_neds.items() if vals
    }
    if not means:
        return base
    avg = max(1e-4, sum(means.values()) / len(means))
    raw: dict[str, float] = {}
    for st in bs.BOOK_STYLES:
        bw = float(base.get(st, 1.0 / len(bs.BOOK_STYLES)))
        if st in means:
            ratio = means[st] / avg
            # Smooth square-root scaling prevents extreme spikes while clearly targeting hard styles
            mult = max(min_mult, min(max_mult, ratio ** 0.75))
            raw[st] = bw * mult
        else:
            raw[st] = bw
    total = sum(raw.values()) or 1.0
    return {k: round(v / total, 5) for k, v in raw.items()}


def select_hard_samples(
    per_sample: list[dict],
    top_fraction: float = 0.28,
    min_ned: float = 0.04,
) -> list[str]:
    """Return sample IDs of the hardest synthetic staves (above `min_ned`, capped at `top_fraction`)."""
    ranked = sorted(
        (s for s in per_sample if float(s["ned"]) >= min_ned),
        key=lambda x: float(x["ned"]),
        reverse=True,
    )
    cap = max(1, int(round(len(per_sample) * top_fraction)))
    return [s["sampleId"] for s in ranked[:cap]]


def _load_onnx_tromr(weights_dir: str, homr_root: str):
    """Load `homr` TrOMR ONNX Staff2Score from `weights_dir` (CUDA on Colab T4, CPU locally)."""
    if homr_root not in sys.path:
        sys.path.insert(0, homr_root)
    import onnxruntime as ort
    from homr.transformer.configs import Config
    from homr.transformer.staff2score import Staff2Score

    enc = sorted(glob.glob(os.path.join(weights_dir, "encoder*.onnx")))
    dec = sorted(glob.glob(os.path.join(weights_dir, "decoder*.onnx")))
    if not enc or not dec:
        raise FileNotFoundError(f"Expected encoder*.onnx and decoder*.onnx in {weights_dir}")
    cfg = Config()
    is_fp16 = "_fp16" in os.path.basename(enc[0]) or "_fp16" in os.path.basename(dec[0])
    # In homr, Encoder/get_decoder pick fp16 paths + fp16 casting when use_gpu_inference=True
    # (and automatically fall back to CPUExecutionProvider if CUDA is absent).
    cfg.use_gpu_inference = is_fp16 or ("CUDAExecutionProvider" in ort.get_available_providers())
    cfg.filepaths.encoder_path_fp16 = enc[0]
    cfg.filepaths.decoder_path_fp16 = dec[0]
    cfg.filepaths.encoder_path = enc[0]
    cfg.filepaths.decoder_path = dec[0]
    print(f"[hard-mine] Loading Staff2Score ONNX from {weights_dir} (fp16={is_fp16}, providers={ort.get_available_providers()})", flush=True)
    return Staff2Score(cfg)


def mine_pack(
    pack_dir: str,
    weights_dir: str,
    homr_root: str,
    out_json: str,
    max_samples: int = 1200,
    seed: int = 1717,
) -> dict:
    t0 = time.time()
    if homr_root not in sys.path:
        sys.path.insert(0, homr_root)
    from homr.circle_of_fifths import strip_naturals
    from homr.staff_parsing import add_image_into_tr_omr_canvas
    from training.omr_datasets.music_xml_parser import (
        music_xml_file_to_tokens,
        normalize_barlines_and_repeats,
    )
    from training.transformer.training_vocabulary import read_token_lines, token_lines_to_str

    manifest_path = os.path.join(pack_dir, "pack_manifest.json")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    synth_items = [s for s in manifest.get("samples", []) if s.get("source") == "synthetic"]
    rng = random.Random(seed)
    if max_samples > 0 and len(synth_items) > max_samples:
        synth_items = rng.sample(synth_items, max_samples)

    textures = []
    for rel in manifest.get("textures", []):
        im = cv2.imread(os.path.join(pack_dir, rel), cv2.IMREAD_GRAYSCALE)
        if im is not None:
            textures.append(im)

    ghost_bank = []
    for s in synth_items[:40]:
        im = cv2.imread(os.path.join(pack_dir, s["image"]), cv2.IMREAD_GRAYSCALE)
        if im is not None:
            ghost_bank.append(im)

    model = _load_onnx_tromr(weights_dir, homr_root)

    style_neds: dict[str, list[float]] = collections.defaultdict(list)
    mode_neds: dict[str, list[float]] = collections.defaultdict(list)
    per_sample: list[dict] = []

    for idx, item in enumerate(synth_items):
        style = bs.BOOK_STYLES[idx % len(bs.BOOK_STYLES)]
        img_p = os.path.join(pack_dir, item["image"])
        xml_p = os.path.join(pack_dir, item["musicxml"])
        gray = cv2.imread(img_p, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        try:
            parts = music_xml_file_to_tokens(xml_p)
            raw_gt = strip_naturals(normalize_barlines_and_repeats(parts[0]))
            gt_syms = read_token_lines(token_lines_to_str(raw_gt).splitlines())
        except Exception:
            continue

        s_rng = random.Random(seed + idx * 17)
        s_np = np.random.default_rng(seed + idx * 17)
        styled = bs.apply_book_style(gray, style, s_rng, s_np, textures=textures, ghost_bank=ghost_bank)
        canvas = add_image_into_tr_omr_canvas(styled)
        gray_in = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) if canvas.ndim == 3 else canvas
        try:
            pred_syms = model.predict(gray_in)
        except Exception:
            continue

        ned = th.normalized_symbol_edit_distance(pred_syms, gt_syms)
        mode = item.get("mode", "synthetic")
        style_neds[style].append(ned)
        mode_neds[mode].append(ned)
        per_sample.append({
            "sampleId": item["sampleId"],
            "mode": mode,
            "style": style,
            "ned": round(float(ned), 5),
        })
        if (idx + 1) % 100 == 0 or (idx + 1) == len(synth_items):
            mean_so_far = sum(x["ned"] for x in per_sample) / max(1, len(per_sample))
            print(f"[hard-mine] {idx + 1}/{len(synth_items)} | running mean NED={mean_so_far*100:.2f}% ({time.time()-t0:.1f}s)", flush=True)

    style_weights = compute_targeted_weights(style_neds)
    hard_ids = select_hard_samples(per_sample)
    report = {
        "numEvaluated": len(per_sample),
        "overallMeanNed": round(sum(x["ned"] for x in per_sample) / max(1, len(per_sample)), 5),
        "durationSec": round(time.time() - t0, 1),
        "byStyle": {
            st: {"count": len(vals), "meanNed": round(sum(vals) / len(vals), 5), "newWeight": style_weights[st]}
            for st, vals in sorted(style_neds.items(), key=lambda kv: -(sum(kv[1]) / max(1, len(kv[1]))))
        },
        "byMode": {
            m: {"count": len(vals), "meanNed": round(sum(vals) / len(vals), 5)}
            for m, vals in sorted(mode_neds.items(), key=lambda kv: -(sum(kv[1]) / max(1, len(kv[1]))))
        },
        "styleWeights": style_weights,
        "hardSampleIds": hard_ids,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[hard-mine] Saved report -> {out_json} | overall NED={report['overallMeanNed']*100:.2f}% | hard_ids={len(hard_ids)}", flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pack-dir", required=True)
    p.add_argument("--weights-dir", required=True)
    p.add_argument("--homr-root", default="/content/homr")
    p.add_argument("--out-json", required=True)
    p.add_argument("--max-samples", type=int, default=1200)
    p.add_argument("--seed", type=int, default=1717)
    a = p.parse_args()
    mine_pack(a.pack_dir, a.weights_dir, a.homr_root, a.out_json, max_samples=a.max_samples, seed=a.seed)
