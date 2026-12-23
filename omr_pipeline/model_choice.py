#!/usr/bin/env python3
"""Which model ingest_kui.py runs. `mula` is the model of this project; earlier experiments are described in docs/HISTORY.md."""

from __future__ import annotations

import argparse
import glob
import os

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MODEL = "mula"


def resolve_model(args: argparse.Namespace, models_dir: str | None = None) -> tuple[str | None, bool]:
    """
    Pick the weights directory and whether the full set of steps around the model is on: (weights or None, full).
    None stands for the original upstream weights, which run bare (`--stock`).
    """
    if args.stock:
        if args.custom_weights:
            raise SystemExit("--stock cannot be combined with --custom-weights")
        return None, False
    weights = args.custom_weights or os.path.join(models_dir or MODELS_DIR, MODEL)
    if not glob.glob(os.path.join(weights, "*.onnx")):
        raise SystemExit(f"No ONNX weights in {weights}. See README.md, 'Get the model'.")
    return weights, True


def uses_fixes(args: argparse.Namespace) -> bool:
    """The fixes of omr_training/homr_fixes.py: tuplets and meters checked against the bars, broken staves redrawn."""
    return not args.no_fixes and not args.stock


def second_weights(args: argparse.Namespace, models_dir: str | None = None) -> str | None:
    """
    The original upstream model, which reads doubtful staves a second time: from models/homr_617 or, if that is missing or
    the pages are read in Colab, "stock" (downloaded then). Goes with the fixes; --one-model turns it off.
    """
    if args.one_model or not uses_fixes(args):
        return None
    local = os.path.join(models_dir or MODELS_DIR, "homr_617")
    return local if args.backend == "local" and glob.glob(os.path.join(local, "*.onnx")) else "stock"
