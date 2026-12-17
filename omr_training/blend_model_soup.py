#!/usr/bin/env python3
"""
Cross-Generation Diverse Weight Averaging (DiWA / Model Soup) for fine-tuned `homr` ONNX models.

Because all generations (`v2`, `v3`, `v4`, `v5_r2`) fine-tune from the identical pretrained
`pytorch_model_617` initialization with small LR (Linear Mode Connectivity), blending two
complementary Noisy-Student rounds cancels independent pseudo-label variance while preserving
both classical grand-staff accuracy and multi-book Kazakh dombra generalization.

Usage:
  python3 omr_training/blend_model_soup.py \
    --inputs models/homr_dombra_v4:0.65 models/homr_dombra_v5_r2:0.35 \
    --out-dir models/homr_dombra_v5 \
    --zip models/homr_dombra_v5/homr_dombra_v5_bundle.zip
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import zipfile

import numpy as np
import onnx
from onnx import numpy_helper


def blend_onnx_models(
    weighted_dirs: list[tuple[str, float]],
    out_dir: str,
    zip_out: str | None = None,
) -> dict:
    total_w = sum(w for _, w in weighted_dirs)
    if total_w <= 0:
        raise ValueError("Sum of blend weights must be > 0")
    norm_dirs = [(os.path.abspath(d), w / total_w) for d, w in weighted_dirs]

    os.makedirs(out_dir, exist_ok=True)
    onnx_names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(norm_dirs[0][0], "*.onnx")))
    if not onnx_names:
        raise RuntimeError(f"No .onnx files found in {norm_dirs[0][0]}")

    summary = {"inputs": [{os.path.basename(d): round(w, 4)} for d, w in norm_dirs], "files": {}}
    for fn in onnx_names:
        models = [onnx.load(os.path.join(d, fn)) for d, _ in norm_dirs]
        init_maps = [{t.name: numpy_helper.to_array(t) for t in m.graph.initializer} for m in models]
        base = models[0]
        blended_count = 0
        for idx, t in enumerate(base.graph.initializer):
            if all(t.name in mp for mp in init_maps):
                a0 = init_maps[0][t.name]
                if np.issubdtype(a0.dtype, np.floating) and all(mp[t.name].shape == a0.shape for mp in init_maps):
                    mix = sum(
                        w * mp[t.name].astype(np.float32)
                        for (_, w), mp in zip(norm_dirs, init_maps)
                    ).astype(a0.dtype)
                    base.graph.initializer[idx].CopyFrom(numpy_helper.from_array(mix, name=t.name))
                    blended_count += 1
        dst = os.path.join(out_dir, fn)
        onnx.save(base, dst)
        summary["files"][fn] = {"blendedFloatTensors": blended_count, "sizeMB": round(os.path.getsize(dst) / (1024 * 1024), 2)}

    if zip_out:
        with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
            for fn in onnx_names:
                zf.write(os.path.join(out_dir, fn), fn)
            metrics_p = os.path.join(out_dir, "metrics.json")
            if os.path.isfile(metrics_p):
                zf.write(metrics_p, "metrics.json")
        summary["zipPath"] = zip_out
        summary["zipSizeMB"] = round(os.path.getsize(zip_out) / (1024 * 1024), 2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Blend fine-tuned homr ONNX checkpoints via Model Soup")
    parser.add_argument("--inputs", nargs="+", required=True, help="List of dir:weight pairs (e.g. models/homr_dombra_v4:0.65 models/homr_dombra_v5_r2:0.35)")
    parser.add_argument("--out-dir", required=True, help="Output directory for blended ONNX weights")
    parser.add_argument("--zip", dest="zip_out", default=None, help="Optional output bundle zip path")
    args = parser.parse_args()

    pairs: list[tuple[str, float]] = []
    for item in args.inputs:
        d, w_str = item.rsplit(":", 1)
        pairs.append((d, float(w_str)))

    res = blend_onnx_models(pairs, args.out_dir, args.zip_out)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
