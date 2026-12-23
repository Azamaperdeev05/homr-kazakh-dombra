#!/usr/bin/env python3
"""
Weight-space interpolation (Model Soup / WiSE-FT) directly on compatible ONNX models
(`encoder*.onnx` and `decoder*.onnx` exported from the same `homr` architecture).

Computes `out = (1 - alpha) * dir_a + alpha * dir_b` in float32 for every floating-point
initializer tensor, casts back to each initializer's original dtype (FP16/FP32), saves,
and verifies every exported ONNX loads cleanly in `onnxruntime.InferenceSession`.

Usage:
  omr_training/_train_venv/bin/python omr_training/blend_onnx.py \
      --dir-a models/mula --dir-b models/homr_dombra_v17 --alpha 0.40 \
      --out-dir models/homr_dombra_v17m40
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime as ort


FLOAT_DTYPES = {TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.DOUBLE}


def _find_onnx(folder: str, prefix: str) -> str:
    cands = sorted(glob.glob(os.path.join(folder, f"{prefix}*.onnx")))
    if not cands:
        raise FileNotFoundError(f"No {prefix}*.onnx found in {folder}")
    fp16 = [c for c in cands if "_fp16" in os.path.basename(c)]
    return fp16[0] if fp16 else cands[0]


def blend_onnx_file(path_a: str, path_b: str, out_path: str, alpha: float) -> dict:
    """Linearly interpolate floating-point initializers of `path_a` and `path_b`: (1-a)*A + a*B."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    ma = onnx.load(path_a)
    mb = onnx.load(path_b)
    init_b = {t.name: t for t in mb.graph.initializer}

    blended, skipped, mismatched = 0, 0, 0
    for ta in ma.graph.initializer:
        tb = init_b.get(ta.name)
        if tb is None:
            mismatched += 1
            continue
        if ta.data_type not in FLOAT_DTYPES or tb.data_type not in FLOAT_DTYPES:
            skipped += 1
            continue
        arr_a = numpy_helper.to_array(ta)
        arr_b = numpy_helper.to_array(tb)
        if arr_a.shape != arr_b.shape:
            mismatched += 1
            continue
        mix = ((1.0 - alpha) * arr_a.astype(np.float32) + alpha * arr_b.astype(np.float32)).astype(arr_a.dtype)
        new_t = numpy_helper.from_array(mix, name=ta.name)
        ta.CopyFrom(new_t)
        blended += 1

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    onnx.save(ma, out_path)
    # Smoke-test ONNX validity with ORT
    ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    return {"blended": blended, "skipped": skipped, "mismatched": mismatched, "out": out_path}


def blend_model_dirs(dir_a: str, dir_b: str, out_dir: str, alpha: float) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    stats = {}
    for prefix in ("encoder", "decoder"):
        pa = _find_onnx(dir_a, prefix)
        pb = _find_onnx(dir_b, prefix)
        out_p = os.path.join(out_dir, f"{prefix}_mula_v17_a{int(round(alpha * 100)):02d}_fp16.onnx")
        stats[prefix] = blend_onnx_file(pa, pb, out_p, alpha)
        print(f"[blend] {prefix} (alpha={alpha:.2f}): {stats[prefix]}", flush=True)
    meta = {
        "dirA": dir_a,
        "dirB": dir_b,
        "alpha": alpha,
        "formula": f"{1.0 - alpha:.2f} * A + {alpha:.2f} * B",
        "stats": stats,
    }
    with open(os.path.join(out_dir, "blend_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir-a", required=True)
    p.add_argument("--dir-b", required=True)
    p.add_argument("--alpha", type=float, required=True, help="Weight on dir-b (0.0 = dir-a, 1.0 = dir-b)")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    blend_model_dirs(a.dir_a, a.dir_b, a.out_dir, a.alpha)
