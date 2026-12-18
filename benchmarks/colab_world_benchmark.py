#!/usr/bin/env python3
"""
Colab T4 GPU World + Kazakh Dombra OMR Benchmark Worker.

Evaluates BOTH:
  - Stock `homr` (`pytorch_model_617` baseline)
  - `homr_dombra_v2` (our PDF-twin fine-tuned ONNX model)
  - `homr_dombra_v2 + Dombra Post-Processor` (full enhanced pipeline on Kazakh scores)

Across 5 benchmarks:
  1. PRAIG/SMB (Sheet Music Benchmark — ISMIR 2025, first 20 pages + SMB-10 exact leaderboard split)
  2. btrkeks/polish-scores (Historical Polish Classical Scores, first 20 pages)
  3. Kazakh Dombra Full-Score Gold (`Қосалқа` — Dina Nurpeisova, 3 pages, 99 measures)
  4. Unseen Real Kazakh Multi-Book Scans (`Адай` 3 pages + `Саржайлау` 3 pages)
  5. Held-out 30-Stave PDF-Twin Degraded Stress Test (`seed=9999`, 6 scan degradation profiles)

Runs inside `/content/homr` using the Python 3.12 homr_venv with `homr[cuda]`,
`datasets`, `musicdiff`, `converter21`, `editdistance`, and `music21`.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"


def _run_homr_batch(
    image_paths: list[str],
    out_dir: str,
    weights_dir: str | None,
    run_custom_script: str,
    homr_python: str,
    merge_pages: bool = False,
    custom_flags: list[str] | None = None,
) -> dict[str, str]:
    """Run homr (stock or custom ONNX) on a list of images using CUDA T4 GPU."""
    os.makedirs(out_dir, exist_ok=True)
    results: dict[str, str] = {}
    cflags = custom_flags or []

    if merge_pages:
        work_imgs = []
        for idx, src in enumerate(image_paths, 1):
            dst = os.path.join(out_dir, f"page-{idx:02d}.png")
            shutil.copy2(src, dst)
            work_imgs.append(dst)
        if weights_dir:
            cmd = [homr_python, run_custom_script, "--weights-dir", weights_dir, *cflags, "--no-title", *work_imgs]
        else:
            cmd = [homr_python, "-m", "homr.main", "--no-title", *work_imgs]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        for line in proc.stdout.splitlines():
            if "[homr-custom]" in line:
                print(line, flush=True)
        merged_xml = os.path.splitext(work_imgs[0])[0] + ".musicxml"
        if proc.returncode == 0 and os.path.isfile(merged_xml):
            results["__merged__"] = merged_xml
        else:
            print(f"[warn] merged homr failed rc={proc.returncode}: {proc.stderr[-400:]}", flush=True)
        return results

    # Directory mode: homr processes all PNGs in one warm CUDA process without merging them
    src_by_dst: dict[str, str] = {}
    for idx, src in enumerate(image_paths):
        dst = os.path.join(out_dir, f"s_{idx:03d}.png")
        shutil.copy2(src, dst)
        src_by_dst[dst] = src

    if weights_dir:
        cmd = [homr_python, run_custom_script, "--weights-dir", weights_dir, *cflags, "--no-title", out_dir]
    else:
        cmd = [homr_python, "-m", "homr.main", "--no-title", out_dir]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    for line in proc.stdout.splitlines():
        if "[homr-custom]" in line:
            print(line, flush=True)
    if proc.returncode != 0:
        print(f"[warn] dir homr exited rc={proc.returncode}: {proc.stderr[-500:]}", flush=True)

    for dst, src in src_by_dst.items():
        xml_path = os.path.splitext(dst)[0] + ".musicxml"
        if os.path.isfile(xml_path):
            results[src] = xml_path
    return results


def _mean(vals: list[float]) -> float | None:
    clean = [v for v in vals if v is not None and not math.isnan(v)]
    return round(statistics.mean(clean), 2) if clean else None


def benchmark_hf_kern_dataset(
    name: str,
    samples: list[tuple[str, str, str]],
    work_root: str,
    weights_dir: str,
    run_custom_script: str,
    homr_python: str,
    ignore_unreliable_art: bool = False,
    ignore_dynamic: bool = False,
    skip_stock: bool = False,
    model_key: str = "homr_dombra_v2",
    custom_flags: list[str] | None = None,
    stock_weights_dir: str | None = None,
) -> dict:
    """Evaluate stock homr vs custom homr model on a HuggingFace **kern dataset (SMB / polish-scores)."""
    from validation.ned_score import ScoreConfig, score_sample

    print(f"\n=== WORLD BENCHMARK: {name} ({len(samples)} samples, model={model_key}, skip_stock={skip_stock}) ===", flush=True)
    imgs = [s[2] for s in samples]

    stock_xmls = {}
    t_stock = 0.0
    if not skip_stock:
        t0 = time.time()
        stock_xmls = _run_homr_batch(imgs, os.path.join(work_root, f"{name}_stock"), None, run_custom_script, homr_python)
        t_stock = round(time.time() - t0, 1)

    t1 = time.time()
    v2_xmls = _run_homr_batch(
        imgs, os.path.join(work_root, f"{name}_{model_key}"), weights_dir, run_custom_script, homr_python,
        custom_flags=custom_flags,
    )
    t_v2 = round(time.time() - t1, 1)

    # Ablation: stock weights + the same inference flags, so model gains and flag gains separate.
    stock_flag_xmls: dict[str, str] = {}
    if stock_weights_dir:
        stock_flag_xmls = _run_homr_batch(
            imgs, os.path.join(work_root, f"{name}_stock_flags"), stock_weights_dir, run_custom_script, homr_python,
            custom_flags=custom_flags,
        )

    cfg_native = ScoreConfig(
        kern_parser="native",
        xml_parser="native",
        ignore_unreliable_articulation=ignore_unreliable_art,
        ignore_dynamic=ignore_dynamic,
    )
    cfg_mdiff = ScoreConfig(
        kern_parser="native",
        xml_parser="musicdiff",
        ignore_unreliable_articulation=ignore_unreliable_art,
        ignore_dynamic=ignore_dynamic,
    )

    def _score_model(xml_map: dict[str, str]) -> dict:
        per_sample = []
        for sid, kern_text, img_path in samples:
            xp = xml_map.get(img_path)
            entry = {"id": sid, "ok": False}
            if xp and os.path.isfile(xp):
                raw_xml = open(xp, "r", encoding="utf-8").read()
                try:
                    nat, _ = score_sample(kern_text, raw_xml, cfg_native)
                    entry["nativeNedPct"] = round(nat.ned * 100.0, 2)
                    entry["rhythmNedPct"] = round(nat.rhythm_ned * 100.0, 2)
                    entry["pitchNedPct"] = round(nat.pitch_ned * 100.0, 2)
                    entry["liftNedPct"] = round(nat.lift_ned * 100.0, 2)
                    entry["articulationNedPct"] = round(nat.articulation_ned * 100.0, 2)
                    entry["slurNedPct"] = round(nat.slur_ned * 100.0, 2)
                    entry["ok"] = True
                except Exception as e:
                    entry["nativeErr"] = str(e)[:120]
                try:
                    md, _ = score_sample(kern_text, raw_xml, cfg_mdiff)
                    entry["musicdiffOmrNedPct"] = round(md.ned * 100.0, 2)
                except Exception as e:
                    entry["musicdiffErr"] = str(e)[:120]
            per_sample.append(entry)

        def _agg(subset: list[dict]) -> dict:
            ok_nat = [x for x in subset if "nativeNedPct" in x]
            ok_md = [x for x in subset if "musicdiffOmrNedPct" in x]
            return {
                "total": len(subset),
                "nativeCoverage": len(ok_nat),
                "musicdiffCoverage": len(ok_md),
                "nativeNedPct": _mean([x["nativeNedPct"] for x in ok_nat]),
                "rhythmNedPct": _mean([x["rhythmNedPct"] for x in ok_nat]),
                "pitchNedPct": _mean([x["pitchNedPct"] for x in ok_nat]),
                "liftNedPct": _mean([x["liftNedPct"] for x in ok_nat]),
                "articulationNedPct": _mean([x["articulationNedPct"] for x in ok_nat]),
                "slurNedPct": _mean([x["slurNedPct"] for x in ok_nat]),
                "musicdiffOmrNedPct": _mean([x["musicdiffOmrNedPct"] for x in ok_md]),
            }

        out = {"summaryAll": _agg(per_sample), "samples": per_sample}
        if len(per_sample) >= 10:
            out["summaryFirst10"] = _agg(per_sample[:10])
        return out

    out_d: dict = {"dataset": name}
    if not skip_stock:
        stock_res = _score_model(stock_xmls)
        stock_res["runtimeSec"] = t_stock
        print(f"[{name}] Stock homr: {stock_res['summaryAll']}", flush=True)
        out_d["stock_homr"] = stock_res
    if stock_weights_dir:
        sf_res = _score_model(stock_flag_xmls)
        print(f"[{name}] Stock homr + same flags: {sf_res['summaryAll']}", flush=True)
        out_d["stock_homr_flags"] = sf_res
    v2_res = _score_model(v2_xmls)
    v2_res["runtimeSec"] = t_v2
    print(f"[{name}] {model_key}: {v2_res['summaryAll']}", flush=True)
    out_d[model_key] = v2_res
    return out_d


def main() -> None:
    parser = argparse.ArgumentParser(description="Run World + Kazakh Dombra OMR Benchmarks on Colab T4")
    parser.add_argument("--homr-root", default="/content/homr")
    parser.add_argument("--bench-pack", default="/content/bench_pack")
    parser.add_argument("--weights-dir", default="/content/homr_dombra_v2")
    parser.add_argument("--model-key", default="homr_dombra_v2", help="JSON key name for custom model (e.g. homr_dombra_v3)")
    parser.add_argument("--skip-stock", action="store_true", help="Skip re-running stock homr baseline")
    parser.add_argument("--out-json", default="/content/world_benchmark_results.json")
    parser.add_argument("--smb-limit", type=int, default=20)
    parser.add_argument("--polish-limit", type=int, default=20)
    parser.add_argument("--only-world", action="store_true", help="Run only PRAIG/SMB and polish-scores")
    parser.add_argument("--v4-inference", action="store_true", help="Use v4 inference flags (constrained decoding on all; auto-restore + dombra-mode on Kazakh suites)")
    parser.add_argument("--beam-size", type=int, default=1, help="Beam width for Beat-Aware Beam Search (v5)")
    parser.add_argument(
        "--stock-ablation", action="store_true",
        help="Also run stock homr weights with the custom model's inference flags (key: stock_homr_flags)",
    )
    args = parser.parse_args()
    mk = args.model_key
    beam_flags = ["--beam-size", str(args.beam_size)] if args.beam_size > 1 else []
    world_flags = (["--constrained-decoding"] if args.v4_inference else []) + beam_flags
    kazakh_flags = (["--auto-restore", "--constrained-decoding", "--dombra-mode"] if args.v4_inference else []) + beam_flags

    os.chdir(args.homr_root)
    if args.homr_root not in sys.path:
        sys.path.insert(0, args.homr_root)
    sys.path.insert(0, args.bench_pack)

    from datasets import Image as HFImage, load_dataset
    from dombra_postprocess import postprocess_musicxml
    from metrics import audit_musicxml_structure, evaluate_musicxml_pair

    homr_python = sys.executable
    run_custom_script = os.path.join(args.bench_pack, "run_homr_custom.py")
    work_root = "/content/bench_work"
    os.makedirs(work_root, exist_ok=True)

    report: dict = {"startedAt": time.strftime("%Y-%m-%d %H:%M:%S"), "benchmarks": {}}
    try:
        import homr

        report["homrVersion"] = getattr(homr, "__version__", None)
    except Exception:
        pass
    report["inferenceFlags"] = {"world": world_flags, "kazakh": kazakh_flags}

    stock_weights_dir = None
    if args.stock_ablation:
        # Resolve the *installed* homr package (where `homr --init` put the ONNX weights), not the cloned
        # source tree that is first on sys.path because of --homr-root.
        stock_weights_dir = subprocess.check_output(
            [sys.executable, "-I", "-c", "import homr.transformer.configs as c, os; print(os.path.dirname(c.__file__))"],
            text=True, cwd="/",
        ).strip()
        print(f"[ablation] Stock weights + flags from {stock_weights_dir}", flush=True)

    # ------------------------------------------------------------------
    # 1. PRAIG/SMB (Sheet Music Benchmark — ISMIR 2025)
    # ------------------------------------------------------------------
    try:
        smb_dir = os.path.join(work_root, "smb_imgs")
        os.makedirs(smb_dir, exist_ok=True)
        print(f"[load] Streaming first {args.smb_limit} samples from PRAIG/SMB (test)...", flush=True)
        ds_smb = load_dataset("PRAIG/SMB", split="test", streaming=True)
        ds_smb = ds_smb.cast_column("image", HFImage(decode=False))
        smb_samples = []
        for i, row in enumerate(ds_smb):
            if i >= args.smb_limit:
                break
            parts = [r["kern"] for r in row["regions"] if r.get("kern")]
            kern = "\n".join(parts)
            img_p = os.path.join(smb_dir, f"smb_{i:03d}.png")
            with open(img_p, "wb") as f:
                f.write(row["image"]["bytes"])
            smb_samples.append((str(i), kern, img_p))
        report["benchmarks"]["PRAIG_SMB"] = benchmark_hf_kern_dataset(
            "PRAIG_SMB", smb_samples, work_root, args.weights_dir, run_custom_script, homr_python,
            skip_stock=args.skip_stock, model_key=mk, custom_flags=world_flags,
            stock_weights_dir=stock_weights_dir,
        )
    except Exception as e:
        print(f"[error] PRAIG/SMB failed: {e}", flush=True)
        report["benchmarks"]["PRAIG_SMB"] = {"error": str(e)}

    # ------------------------------------------------------------------
    # 2. btrkeks/polish-scores (Historical Polish Chamber/Piano Scores)
    # ------------------------------------------------------------------
    try:
        pol_dir = os.path.join(work_root, "polish_imgs")
        os.makedirs(pol_dir, exist_ok=True)
        print(f"[load] Streaming first {args.polish_limit} samples from btrkeks/polish-scores...", flush=True)
        ds_pol = load_dataset("btrkeks/polish-scores", split="train", streaming=True)
        ds_pol = ds_pol.cast_column("image", HFImage(decode=False))
        pol_samples = []
        for i, row in enumerate(ds_pol):
            if i >= args.polish_limit:
                break
            kern = row["transcription_kern"]
            # Prepend **kern header if stripped (same as validation/polish-scores.py)
            for line in kern.split("\n"):
                s = line.strip()
                if not s or s.startswith("!"):
                    continue
                if not s.startswith("**"):
                    n_spines = len(line.split("\t"))
                    kern = "\t".join(["**kern"] * n_spines) + "\n" + kern
                break
            img_p = os.path.join(pol_dir, f"polish_{i:03d}.png")
            with open(img_p, "wb") as f:
                f.write(row["image"]["bytes"])
            pol_samples.append((str(i), kern, img_p))
        report["benchmarks"]["polish_scores"] = benchmark_hf_kern_dataset(
            "polish_scores",
            pol_samples,
            work_root,
            args.weights_dir,
            run_custom_script,
            homr_python,
            ignore_unreliable_art=True,
            ignore_dynamic=True,
            skip_stock=args.skip_stock,
            model_key=mk,
            custom_flags=world_flags,
            stock_weights_dir=stock_weights_dir,
        )
    except Exception as e:
        print(f"[error] polish-scores failed: {e}", flush=True)
        report["benchmarks"]["polish_scores"] = {"error": str(e)}

    if args.only_world:
        report["finishedAt"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\nWORLD BENCHMARKS DONE -> {args.out_json}", flush=True)
        return

    # ------------------------------------------------------------------
    # 3. Real Kazakh Dombra Full-Score Gold: Қосалқа (3 pages, 99 measures)
    # ------------------------------------------------------------------
    print("\n=== KAZAKH BENCHMARK 3: Qosalqa Full-Score Gold (3 pages, 99 measures) ===", flush=True)
    q_pages = sorted(glob.glob(os.path.join(args.bench_pack, "qosalqa", "page-*.png")))
    q_gt = os.path.join(args.bench_pack, "qosalqa", "qosalqa_gold.musicxml")
    if q_pages and os.path.isfile(q_gt):
        q_stock = None
        if not args.skip_stock:
            q_stock = _run_homr_batch(
                q_pages, os.path.join(work_root, "qosalqa_stock"), None, run_custom_script, homr_python, merge_pages=True
            ).get("__merged__")
        q_v2 = _run_homr_batch(
            q_pages, os.path.join(work_root, f"qosalqa_{mk}"), args.weights_dir, run_custom_script, homr_python,
            merge_pages=True, custom_flags=kazakh_flags,
        ).get("__merged__")

        q_report = {}
        if stock_weights_dir:
            q_sf = _run_homr_batch(
                q_pages, os.path.join(work_root, "qosalqa_stock_flags"), stock_weights_dir, run_custom_script, homr_python,
                merge_pages=True, custom_flags=kazakh_flags,
            ).get("__merged__")
            if q_sf:
                q_report["stock_homr_flags_raw"] = evaluate_musicxml_pair(q_gt, q_sf)
        if q_stock:
            q_report["stock_homr_raw"] = evaluate_musicxml_pair(q_gt, q_stock)
            q_stock_pp = os.path.join(work_root, "qosalqa_stock_pp.musicxml")
            postprocess_musicxml(q_stock, q_stock_pp, title="Қосалқа", composer="Дина Нұрпейісова")
            q_report["stock_homr_postprocessed"] = evaluate_musicxml_pair(q_gt, q_stock_pp)
        if q_v2:
            q_report[f"{mk}_raw"] = evaluate_musicxml_pair(q_gt, q_v2)
            q_v2_pp = os.path.join(work_root, f"qosalqa_{mk}_pp.musicxml")
            postprocess_musicxml(q_v2, q_v2_pp, title="Қосалқа", composer="Дина Нұрпейісова")
            q_report[f"{mk}_postprocessed"] = evaluate_musicxml_pair(q_gt, q_v2_pp)
        report["benchmarks"]["kazakh_qosalqa_gold"] = q_report
        print("[Qosalqa] Results:", json.dumps({
            k: {
                "omrNed": v.get("musicdiff", {}).get("default", {}).get("omrNedPct"),
                "notesNed": v.get("musicdiff", {}).get("notesAndRests", {}).get("omrNedPct"),
                "ser": v.get("ser", {}).get("serPct"),
                "noteF1": v.get("noteF1", {}).get("exactPitchRhythm", {}).get("f1"),
                "spuriousClefs": v.get("predAudit", {}).get("spuriousClefs"),
            }
            for k, v in q_report.items()
        }, indent=2), flush=True)

    # ------------------------------------------------------------------
    # 4. Unseen Real Kazakh Multi-Book PDF Scans: Адай (3p) & Саржайлау (3p)
    # ------------------------------------------------------------------
    print("\n=== KAZAKH BENCHMARK 4: Unseen Real Kazakh PDF Audits (Aday & Sarzhaylau) ===", flush=True)
    unseen_audit = {}
    for slug, title, composer in [
        ("aday", "Адай", "Құрманғазы"),
        ("sarzhaylau", "Саржайлау", "Тәттімбет"),
    ]:
        pgs = sorted(glob.glob(os.path.join(args.bench_pack, slug, "page-*.png")))
        if not pgs:
            continue
        st_xml = None
        if not args.skip_stock:
            st_xml = _run_homr_batch(
                pgs, os.path.join(work_root, f"{slug}_stock"), None, run_custom_script, homr_python, merge_pages=True
            ).get("__merged__")
        v2_xml = _run_homr_batch(
            pgs, os.path.join(work_root, f"{slug}_{mk}"), args.weights_dir, run_custom_script, homr_python,
            merge_pages=True, custom_flags=kazakh_flags,
        ).get("__merged__")
        entry = {}
        if st_xml:
            entry["stock_homr_raw"] = audit_musicxml_structure(st_xml)
        if stock_weights_dir:
            sf_xml = _run_homr_batch(
                pgs, os.path.join(work_root, f"{slug}_stock_flags"), stock_weights_dir, run_custom_script, homr_python,
                merge_pages=True, custom_flags=kazakh_flags,
            ).get("__merged__")
            if sf_xml:
                entry["stock_homr_flags_raw"] = audit_musicxml_structure(sf_xml)
        if v2_xml:
            entry[f"{mk}_raw"] = audit_musicxml_structure(v2_xml)
            v2_pp = os.path.join(work_root, f"{slug}_{mk}_pp.musicxml")
            pp_log = postprocess_musicxml(v2_xml, v2_pp, title=title, composer=composer)
            entry[f"{mk}_postprocessed"] = audit_musicxml_structure(v2_pp)
            entry[f"{mk}_postprocessLog"] = pp_log.to_dict()
        unseen_audit[slug] = entry
        print(f"[{slug}]", json.dumps(entry, ensure_ascii=False), flush=True)
    report["benchmarks"]["kazakh_unseen_real_pdfs"] = unseen_audit

    # ------------------------------------------------------------------
    # 5. Held-out 30-Stave PDF-Twin Degraded Kazakh Dombra Stress Test
    # ------------------------------------------------------------------
    stress_manifest_p = os.path.join(args.bench_pack, "pdf_twin_stress", "manifest.json")
    if os.path.isfile(stress_manifest_p):
        print("\n=== KAZAKH BENCHMARK 5: 30-Stave Held-out PDF-Twin Degraded Stress Test ===", flush=True)
        stress_items = json.load(open(stress_manifest_p, "r", encoding="utf-8"))
        stress_imgs = [os.path.join(args.bench_pack, "pdf_twin_stress", it["image"]) for it in stress_items]

        st_map = {}
        if not args.skip_stock:
            st_map = _run_homr_batch(
                stress_imgs, os.path.join(work_root, "stress_stock"), None, run_custom_script, homr_python
            )
        v2_map = _run_homr_batch(
            stress_imgs, os.path.join(work_root, f"stress_{mk}"), args.weights_dir, run_custom_script, homr_python,
            custom_flags=kazakh_flags,
        )

        def _eval_stress(xml_map: dict[str, str], apply_pp: bool = False) -> dict:
            rows = []
            by_prof: dict[str, list[dict]] = {}
            for it, img_p in zip(stress_items, stress_imgs):
                gt_p = os.path.join(args.bench_pack, "pdf_twin_stress", it["musicxml"])
                xp = xml_map.get(img_p)
                row = {"id": it["id"], "profile": it["profile"], "ok": False}
                if xp and os.path.isfile(xp):
                    eval_xml = xp
                    if apply_pp:
                        pp_out = xp.replace(".musicxml", "_pp.musicxml")
                        try:
                            postprocess_musicxml(xp, pp_out)
                            eval_xml = pp_out
                        except Exception:
                            pass
                    try:
                        ev = evaluate_musicxml_pair(gt_p, eval_xml)
                        row["ok"] = True
                        row["omrNedPct"] = ev.get("musicdiff", {}).get("default", {}).get("omrNedPct")
                        row["notesNedPct"] = ev.get("musicdiff", {}).get("notesAndRests", {}).get("omrNedPct")
                        row["serPct"] = ev.get("ser", {}).get("serPct")
                        row["noteF1Pct"] = ev.get("noteF1", {}).get("exactPitchRhythm", {}).get("f1")
                        row["pitchF1Pct"] = ev.get("noteF1", {}).get("pitchInMeasure", {}).get("f1")
                        row["spuriousClefs"] = ev.get("predAudit", {}).get("spuriousClefs", 0)
                    except Exception as e:
                        row["err"] = str(e)[:120]
                rows.append(row)
                by_prof.setdefault(it["profile"], []).append(row)

            def _agg_rows(rs: list[dict]) -> dict:
                ok = [r for r in rs if r.get("ok")]
                return {
                    "total": len(rs),
                    "coverage": len(ok),
                    "omrNedPct": _mean([r.get("omrNedPct") for r in ok]),
                    "notesNedPct": _mean([r.get("notesNedPct") for r in ok]),
                    "serPct": _mean([r.get("serPct") for r in ok]),
                    "noteF1Pct": _mean([r.get("noteF1Pct") for r in ok]),
                    "pitchF1Pct": _mean([r.get("pitchF1Pct") for r in ok]),
                    "spuriousClefsTotal": sum(r.get("spuriousClefs", 0) for r in ok),
                }

            return {
                "overall": _agg_rows(rows),
                "byProfile": {k: _agg_rows(v) for k, v in sorted(by_prof.items())},
                "samples": rows,
            }

        stress_res = {}
        if not args.skip_stock:
            stress_res["stock_homr_raw"] = _eval_stress(st_map, apply_pp=False)
        if stock_weights_dir:
            sf_map = _run_homr_batch(
                stress_imgs, os.path.join(work_root, "stress_stock_flags"), stock_weights_dir, run_custom_script, homr_python,
                custom_flags=kazakh_flags,
            )
            stress_res["stock_homr_flags_raw"] = _eval_stress(sf_map, apply_pp=False)
        stress_res[f"{mk}_raw"] = _eval_stress(v2_map, apply_pp=False)
        stress_res[f"{mk}_postprocessed"] = _eval_stress(v2_map, apply_pp=True)
        report["benchmarks"]["kazakh_pdf_twin_stress_30"] = stress_res
        print("[PDF-Twin Stress 30]", json.dumps({k: v["overall"] for k, v in stress_res.items()}, indent=2), flush=True)

    report["finishedAt"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nALL BENCHMARKS DONE -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
