#!/usr/bin/env python3
"""
Local CPU staff-level evaluation (no Colab needed).

Runs several model/flag variants on single-staff images with ground-truth MusicXML and scores each
staff with benchmarks/metrics.py. The output JSON has the same layout as
results/world_benchmark_results.json, so benchmarks/paired_bootstrap.py works on it directly.

Variants are `name=WEIGHTS[:flag,flag,...]`, where WEIGHTS is `stock` (homr's own weights) or a
directory with encoder_/decoder_ ONNX files. A variant without flags on stock weights runs plain
`homr`, exactly like the stock baseline in the Colab benchmark.

Default staves: gold staves of the locked test pieces (benchmarks/eval_split.json).

Usage (homr pinned in omr_training/homr_pin.py):
  uvx --python 3.12 --from 'homr[cpu]==1.0.0' --with music21 --with musicdiff --with converter21 \\
      --with editdistance python benchmarks/eval_staves.py \\
      --variant stock=stock \\
      --variant stock_flags=stock:--auto-restore,--constrained-decoding,--dombra-mode \\
      --variant v5_flags=models/homr_dombra_v5:--auto-restore,--constrained-decoding,--dombra-mode \\
      --out benchmarks/results/staff_eval_locked.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from PIL import Image

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BENCH_DIR)
sys.path.insert(0, BENCH_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "omr_training"))

import dataset_split  # noqa: E402
import gold_normalize  # noqa: E402

RUN_CUSTOM = os.path.join(REPO_ROOT, "omr_training", "run_homr_custom.py")
GOLD_DIR = os.path.join(REPO_ROOT, "dombra_dataset")


def parse_variant(spec: str) -> tuple[str, str, list[str]]:
    """`name=WEIGHTS[:flag,flag]` -> (name, weights, flags)."""
    if "=" not in spec:
        raise ValueError(f"variant must look like name=WEIGHTS[:flags], got {spec!r}")
    name, rest = spec.split("=", 1)
    weights, _, flag_str = rest.partition(":")
    flags = [f for f in flag_str.split(",") if f]
    if not name or not weights:
        raise ValueError(f"bad variant {spec!r}")
    return name, weights, flags


def load_staves(manifest: str, base_dir: str, pieces: set[str] | None) -> list[dict]:
    rows = []
    with open(manifest, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if pieces is not None and rec.get("pieceId") not in pieces:
                continue
            rows.append({
                "id": rec["sampleId"],
                "rec": rec,
                "pieceId": rec.get("pieceId"),
                "image": os.path.join(base_dir, rec["imageRelPath"]),
                "musicxml": os.path.join(base_dir, rec["musicxmlRelPath"]),
            })
    return rows


def pad_to_page(src: str, dst: str) -> None:
    """Place a staff crop on a white page margin so homr's staff detection finds it reliably."""
    img = Image.open(src).convert("RGB")
    tw = 1360
    nh = max(120, int(round(img.height * (tw / img.width))))
    resized = img.resize((tw, nh), Image.Resampling.LANCZOS)
    page = Image.new("RGB", (1600, max(480, nh + 240)), (255, 255, 255))
    page.paste(resized, ((1600 - tw) // 2, (page.height - nh) // 2))
    page.save(dst)


def stock_weights_dir() -> str:
    """homr's own ONNX directory; downloads the stock weights on first use (`homr --init`)."""
    import glob as _glob

    import homr.transformer.configs as homr_cfg

    wdir = os.path.dirname(homr_cfg.__file__)
    if not _glob.glob(os.path.join(wdir, "encoder_*.onnx")):
        subprocess.run([sys.executable, "-m", "homr.main", "--init"], capture_output=True, check=True)
    return wdir


def run_variant(staves: list[dict], weights: str, flags: list[str], work: str) -> dict[str, str]:
    """Transcribe every staff with one variant; returns {staff_id: predicted MusicXML path}."""
    os.makedirs(work, exist_ok=True)
    for s in staves:
        pad_to_page(s["image"], os.path.join(work, f"{s['id']}.png"))
    if weights == "stock" and not flags:
        stock_weights_dir()
        cmd = [sys.executable, "-m", "homr.main", "--no-title", work]
    else:
        wdir = stock_weights_dir() if weights == "stock" else os.path.abspath(weights)
        cmd = [sys.executable, RUN_CUSTOM, "--weights-dir", wdir, *flags, "--no-title", work]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(f"[warn] {' '.join(cmd[:4])} exited rc={proc.returncode}: {proc.stderr[-300:]}", flush=True)
    out = {}
    for s in staves:
        xp = os.path.join(work, f"{s['id']}.musicxml")
        if os.path.isfile(xp):
            out[s["id"]] = xp
    return out


def score_staff(gt: str, pred: str | None) -> dict:
    from metrics import evaluate_musicxml_pair

    row: dict = {"ok": False}
    if not pred:
        return row
    try:
        ev = evaluate_musicxml_pair(gt, pred)
    except Exception as e:  # unparsable prediction counts as a failure, not a crash
        row["err"] = str(e)[:160]
        return row
    md = ev.get("musicdiff", {})
    row.update({
        "ok": "default" in md,
        "omrNedPct": md.get("default", {}).get("omrNedPct"),
        "notesNedPct": md.get("notesAndRests", {}).get("omrNedPct"),
        "serPct": ev.get("ser", {}).get("serPct"),
        "noteF1Pct": ev.get("noteF1", {}).get("exactPitchRhythm", {}).get("f1"),
        "pitchF1Pct": ev.get("noteF1", {}).get("pitchInMeasure", {}).get("f1"),
        "spuriousClefs": ev.get("predAudit", {}).get("spuriousClefs"),
    })
    return row


def _mean(vals: list) -> float | None:
    clean = [v for v in vals if isinstance(v, (int, float))]
    return round(statistics.fmean(clean), 2) if clean else None


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("ok")]
    return {
        "total": len(rows),
        "coverage": len(ok),
        **{k: _mean([r.get(k) for r in ok]) for k in ("omrNedPct", "notesNedPct", "serPct", "noteF1Pct", "pitchF1Pct")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Local CPU staff-level evaluation of model/flag variants")
    parser.add_argument("--variant", action="append", required=True, help="name=WEIGHTS[:flag,flag] (repeatable)")
    parser.add_argument("--manifest", default=os.path.join(GOLD_DIR, "manifest.jsonl"))
    parser.add_argument("--base-dir", default=GOLD_DIR)
    parser.add_argument("--pieces", nargs="*", default=None, help="pieceIds to evaluate (default: locked test pieces)")
    parser.add_argument("--suite", default="locked_test_staves")
    parser.add_argument("--out", default=os.path.join(BENCH_DIR, "results", "staff_eval_locked.json"))
    parser.add_argument("--keep-work", default=None, help="Keep predictions in this directory")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N staves (smoke tests)")
    parser.add_argument(
        "--raw-gold", action="store_true",
        help="Score against gold staves as stored (no inherited-meter normalization; reproduces older numbers)",
    )
    args = parser.parse_args()

    pieces = set(args.pieces) if args.pieces else dataset_split.locked_test_piece_ids()
    staves = load_staves(args.manifest, args.base_dir, pieces)[: args.limit]
    if not staves:
        raise SystemExit(f"No staves with ground truth for pieces {sorted(pieces)}")
    variants = [parse_variant(v) for v in args.variant]
    print(f"[eval] {len(staves)} staves from {sorted({s['pieceId'] for s in staves})}, {len(variants)} variants", flush=True)

    try:
        import homr

        homr_version = getattr(homr, "__version__", None)
    except Exception:
        homr_version = None

    suite: dict = {"dataset": args.suite, "pieces": sorted(pieces), "goldNormalization": not args.raw_gold}
    work_root = args.keep_work or tempfile.mkdtemp(prefix="staff_eval_")
    undetermined: set[str] = set()
    if not args.raw_gold:
        # Gold staves omit a meter inherited from the previous system; homr always states it.
        gold_paths, norm_report = gold_normalize.normalize_gold_set(
            [s["rec"] for s in staves], args.base_dir, os.path.join(work_root, "_gold_normalized")
        )
        for s in staves:
            s["musicxml"] = gold_paths[s["id"]]
        undetermined = set(norm_report["undetermined"])
        suite["goldNormalizationReport"] = norm_report
        print(
            f"[eval] gold normalization: inherited meter added to {len(norm_report['inserted'])} staves, "
            f"undetermined for {len(undetermined)} (their staff-initial predicted meter is ignored)",
            flush=True,
        )
    try:
        for name, weights, flags in variants:
            t0 = time.time()
            preds = run_variant(staves, weights, flags, os.path.join(work_root, name))
            rows = []
            for s in staves:
                pred = preds.get(s["id"])
                if pred and s["id"] in undetermined:
                    neutral = pred.replace(".musicxml", "_nometer.musicxml")
                    gold_normalize.strip_initial_meter(pred, neutral)
                    pred = neutral
                row = {"id": s["id"], "pieceId": s["pieceId"], **score_staff(s["musicxml"], pred)}
                rows.append(row)
            suite[name] = {
                "weights": weights,
                "flags": flags,
                "summary": summarize(rows),
                "samples": rows,
                "runtimeSec": round(time.time() - t0, 1),
            }
            print(f"[eval] {name}: {suite[name]['summary']} ({suite[name]['runtimeSec']} s)", flush=True)
    finally:
        if not args.keep_work:
            shutil.rmtree(work_root, ignore_errors=True)

    report = {
        "startedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
        "homrVersion": homr_version,
        "note": "Staff-level evaluation on locked test gold staves (gold normalized for inherited meters unless --raw-gold). Models trained on a test piece are contaminated on it.",
        "benchmarks": {args.suite: suite},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[eval] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
