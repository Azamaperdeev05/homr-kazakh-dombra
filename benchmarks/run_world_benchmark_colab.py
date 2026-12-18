#!/usr/bin/env python3
"""
One-command World + Kazakh Dombra OMR Benchmark orchestrator on Colab T4 GPU.

Runs Stock `homr` vs `homr_dombra_v2` (+ Dombra Post-Processor) across:
  1. PRAIG/SMB (Sheet Music Benchmark — ISMIR 2025, first 20 pages + SMB-10 leaderboard split)
  2. btrkeks/polish-scores (Historical Polish Classical Scores, first 20 pages)
  3. Kazakh Dombra Full-Score Gold (`Қосалқа` — 3 pages, 99 measures)
  4. Unseen Real Kazakh PDF Audits (`Адай` 3p + `Саржайлау` 3p)
  5. Held-out 30-Stave PDF-Twin Degraded Kazakh Dombra Stress Test (seed=9999, 6 profiles)

Automatically provisions Colab T4, runs benchmarks, downloads JSON report, and stops Colab VM
(Zero Idle Burn).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, "omr_training"))
from homr_pin import HOMR_CUDA_SPEC, HOMR_GIT_TAG, HOMR_GIT_URL  # noqa: E402
SCRATCH_ROOT = os.environ.get("OMR_BENCH_SCRATCH", os.path.join(BENCH_DIR, "real_pages"))


def colab_upload_robust(session: str, local: str, remote: str, chunk_mb: int = 20, retries: int = 4) -> None:
    """
    Upload a file to a Colab VM in chunks with retries, then join it there. A single large upload
    over a slow or unstable connection fails with "408 Request Timeout".
    """
    size = os.path.getsize(local)
    chunk = chunk_mb * 1024 * 1024
    if size <= chunk:
        parts = [(local, remote)]
    else:
        parts = []
        with open(local, "rb") as src:
            idx = 0
            while True:
                data = src.read(chunk)
                if not data:
                    break
                part_local = f"{local}.part{idx:03d}"
                with open(part_local, "wb") as dst:
                    dst.write(data)
                parts.append((part_local, f"{remote}.part{idx:03d}"))
                idx += 1
    for part_local, part_remote in parts:
        for attempt in range(1, retries + 1):
            res = subprocess.run(["colab", "upload", "-s", session, part_local, part_remote], check=False)
            if res.returncode == 0:
                break
            print(f"[upload] {os.path.basename(part_local)} failed (attempt {attempt}/{retries}), retrying...", flush=True)
            time.sleep(10 * attempt)
        else:
            raise RuntimeError(f"Upload of {part_local} failed after {retries} attempts")
    if len(parts) > 1:
        join_py = f"{local}.join.py"
        with open(join_py, "w", encoding="utf-8") as f:
            f.write(
                "import glob, os\n"
                f"parts = sorted(glob.glob({remote!r} + '.part*'))\n"
                f"with open({remote!r}, 'wb') as out:\n"
                "    for p in parts:\n"
                "        out.write(open(p, 'rb').read())\n"
                "        os.remove(p)\n"
                f"print('JOINED', len(parts), os.path.getsize({remote!r}), flush=True)\n"
            )
        subprocess.run(["colab", "exec", "-s", session, "--timeout", "300", "-f", join_py], check=True)
        for part_local, _ in parts:
            os.remove(part_local)
        os.remove(join_py)


def build_pdf_twin_stress_test(out_dir: str, per_profile: int = 5, seed: int = 9999) -> None:
    """Generate a deterministic, unseen held-out PDF-twin stress test across all 6 degradation profiles."""
    import xml.etree.ElementTree as ET

    sys.path.insert(0, os.path.join(REPO_ROOT, "omr_training"))
    import generate_synthetic_dombra as gen

    os.makedirs(out_dir, exist_ok=True)
    img_dir = os.path.join(out_dir, "images")
    xml_dir = os.path.join(out_dir, "musicxml")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(xml_dir, exist_ok=True)

    profiles = list(gen.DEGRADATION_PROFILES)
    rng = random.Random(seed)
    total = len(profiles) * per_profile
    print(f"[stress] Generating {total} unseen PDF-twin staves ({per_profile} x {len(profiles)} profiles, seed={seed})...", flush=True)

    tmp_xmls = []
    meta = []
    idx = 0
    for prof in profiles:
        for _ in range(per_profile):
            idx += 1
            sid = f"stress_{idx:03d}_{prof}"
            root_el = gen.generate_synthetic_system_xml(rng)
            xml_p = os.path.join(xml_dir, f"{sid}.musicxml")
            ET.ElementTree(root_el).write(xml_p, encoding="utf-8", xml_declaration=True)
            tmp_xmls.append(xml_p)
            meta.append((sid, prof, xml_p))

    # Batch render all staves via Verovio + CairoSVG
    raw_dir = os.path.join(out_dir, "_raw")
    os.makedirs(raw_dir, exist_ok=True)
    gen.render_xml_batch_to_pngs(tmp_xmls, raw_dir, seed=seed)

    manifest = []
    for sid, prof, xml_p in meta:
        raw_png = os.path.join(raw_dir, f"{sid}.png")
        img = Image.open(raw_png).convert("RGB")
        # Overlay dombra markings + apply exact target Kazakh PDF degradation profile
        img = gen.degrade_like_kazakh_pdf(img, rng, forced_profile=prof)
        # Pad cleanly onto a 1600x480 white sheet-page margin so homr's SegNet detects staff 100% cleanly
        tw = 1360
        nh = max(120, int(round(img.height * (tw / img.width))))
        resized = img.resize((tw, nh), Image.Resampling.LANCZOS)
        page = Image.new("RGB", (1600, max(480, nh + 240)), (255, 255, 255))
        page.paste(resized, ((1600 - tw) // 2, (page.height - nh) // 2))

        dst_png = os.path.join(img_dir, f"{sid}.png")
        page.save(dst_png)
        manifest.append({
            "id": sid,
            "profile": prof,
            "image": f"images/{sid}.png",
            "musicxml": f"musicxml/{sid}.musicxml",
        })

    shutil.rmtree(raw_dir, ignore_errors=True)
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[stress] Ready: {len(manifest)} held-out PDF-twin test pages -> {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run World + Kazakh Dombra OMR Benchmark Suite on Colab T4")
    parser.add_argument("--weights-dir", default=os.path.join(REPO_ROOT, "models", "homr_dombra_v2"))
    parser.add_argument("--model-key", default=None, help="JSON key name for custom model (defaults to basename of --weights-dir)")
    parser.add_argument("--skip-stock", action="store_true", help="Skip re-running stock homr baseline and merge custom model into existing JSON")
    parser.add_argument("--smb-limit", type=int, default=20)
    parser.add_argument("--polish-limit", type=int, default=20)
    parser.add_argument("--stress-per-profile", type=int, default=5)
    parser.add_argument("--only-world", action="store_true", help="Run only PRAIG/SMB & polish-scores and merge into results JSON")
    parser.add_argument("--v4-inference", action="store_true", help="Enable v4 inference upgrades (constrained decoding on all; auto-restore + dombra-mode on Kazakh suites)")
    parser.add_argument("--beam-size", type=int, default=1, help="Beam width for Beat-Aware Beam Search (e.g. 4 for v5)")
    parser.add_argument("--stock-ablation", action="store_true", help="Also run stock weights with the same inference flags")
    parser.add_argument("--exec-timeout", type=int, default=3600, help="Seconds for the remote benchmark run")
    parser.add_argument("--session", default="homr-bench")
    parser.add_argument("--keep-colab", action="store_true")
    args = parser.parse_args()

    weights_dir = os.path.abspath(args.weights_dir)
    model_key = args.model_key or os.path.basename(weights_dir.rstrip(os.sep))
    onnx_files = sorted(glob.glob(os.path.join(weights_dir, "*.onnx")))
    if len(onnx_files) < 2:
        raise SystemExit(f"Expected encoder & decoder ONNX files in {weights_dir}")

    results_dir = os.path.join(BENCH_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    stress_dir = os.path.join(BENCH_DIR, "pdf_twin_stress_30")

    # Build deterministic held-out stress test if not already present
    if not os.path.isfile(os.path.join(stress_dir, "manifest.json")):
        build_pdf_twin_stress_test(stress_dir, per_profile=args.stress_per_profile, seed=9999)

    with tempfile.TemporaryDirectory(prefix="omr_bench_") as tmp:
        pack_zip = os.path.join(tmp, "bench_pack.zip")
        with zipfile.ZipFile(pack_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(os.path.join(BENCH_DIR, "metrics.py"), "metrics.py")
            zf.write(os.path.join(REPO_ROOT, "omr_pipeline", "dombra_postprocess.py"), "dombra_postprocess.py")
            zf.write(os.path.join(REPO_ROOT, "omr_pipeline", "scan_restorer.py"), "scan_restorer.py")
            zf.write(os.path.join(REPO_ROOT, "omr_training", "run_homr_custom.py"), "run_homr_custom.py")

            # Qosalqa Gold + 3 page PNGs
            q_gt = os.path.join(REPO_ROOT, "omr_output", "qosalqa_homr", "qosalqa_homr.musicxml")
            if os.path.isfile(q_gt):
                zf.write(q_gt, "qosalqa/qosalqa_gold.musicxml")
            for p in sorted(glob.glob(os.path.join(SCRATCH_ROOT, "pdf_pages", "page-*.png"))):
                zf.write(p, f"qosalqa/{os.path.basename(p)}")

            # Unseen real Kazakh PDFs: Aday (3p) & Sarzhaylau (3p)
            for slug in ("aday", "sarzhaylau"):
                for p in sorted(glob.glob(os.path.join(SCRATCH_ROOT, "batch5", "pages", slug, "page-*.png"))):
                    zf.write(p, f"{slug}/{os.path.basename(p)}")

            # 30-stave PDF-twin stress test
            for root_d, _, files in os.walk(stress_dir):
                for fn in sorted(files):
                    fp = os.path.join(root_d, fn)
                    rel = os.path.relpath(fp, stress_dir)
                    zf.write(fp, os.path.join("pdf_twin_stress", rel))

        weights_zip = os.path.join(tmp, "weights_v2.zip")
        with zipfile.ZipFile(weights_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for fp in onnx_files:
                zf.write(fp, os.path.basename(fp))

        print(
            f"[pack] bench_pack.zip={os.path.getsize(pack_zip)//(1024*1024)} MB, "
            f"weights_v2.zip={os.path.getsize(weights_zip)//(1024*1024)} MB",
            flush=True,
        )

        # Provision Colab T4 GPU
        print(f"[colab] Provisioning T4 GPU session '{args.session}'...", flush=True)
        subprocess.run(["colab", "new", "-s", args.session, "--gpu", "T4"], check=True)
        try:
            colab_upload_robust(args.session, pack_zip, "/content/bench_pack.zip")
            colab_upload_robust(args.session, weights_zip, "/content/weights_v2.zip")
            subprocess.run(
                [
                    "colab", "upload", "-s", args.session,
                    os.path.join(BENCH_DIR, "colab_world_benchmark.py"),
                    "/content/colab_world_benchmark.py",
                ],
                check=True,
            )

            setup_run = os.path.join(tmp, "setup_and_bench.py")
            with open(setup_run, "w", encoding="utf-8") as f:
                f.write(
                    "import os, shutil, subprocess, sys, zipfile\n"
                    "def run_stream(cmd):\n"
                    "    print('>>>', ' '.join(cmd), flush=True)\n"
                    "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
                    "    for line in p.stdout:\n"
                    "        print(line, end='', flush=True)\n"
                    "    rc = p.wait()\n"
                    "    if rc != 0:\n"
                    "        raise subprocess.CalledProcessError(rc, cmd)\n"
                    "os.makedirs('/content/bench_pack', exist_ok=True)\n"
                    "with zipfile.ZipFile('/content/bench_pack.zip') as zf:\n"
                    "    zf.extractall('/content/bench_pack')\n"
                    "os.makedirs('/content/homr_dombra_v2', exist_ok=True)\n"
                    "with zipfile.ZipFile('/content/weights_v2.zip') as zf:\n"
                    "    zf.extractall('/content/homr_dombra_v2')\n"
                    "if not os.path.isdir('/content/homr/.git'):\n"
                    f"    run_stream(['git', 'clone', '--depth', '1', '--branch', '{HOMR_GIT_TAG}', '{HOMR_GIT_URL}', '/content/homr'])\n"
                    "uv = shutil.which('uv') or '/usr/local/bin/uv'\n"
                    "if not os.path.isfile(uv):\n"
                    "    run_stream([sys.executable, '-m', 'pip', 'install', '-q', 'uv'])\n"
                    "    uv = shutil.which('uv') or '/usr/local/bin/uv'\n"
                    "venv_py = '/content/bench_venv/bin/python'\n"
                    "if not os.path.isfile(venv_py):\n"
                    "    run_stream([uv, 'venv', '--python', '3.12', '/content/bench_venv'])\n"
                    f"    run_stream([uv, 'pip', 'install', '--python', venv_py, '{HOMR_CUDA_SPEC}', 'editdistance'])\n"
                    "    run_stream([uv, 'pip', 'install', '--python', venv_py, '--index-url', 'https://download.pytorch.org/whl/cpu', 'torch'])\n"
                    "    run_stream([uv, 'pip', 'install', '--python', venv_py, 'datasets', 'musicdiff', 'converter21', 'music21'])\n"
                    "run_stream([venv_py, '-m', 'homr.main', '--init', '--no-title'])\n"
                    "cmd = [\n"
                    "    venv_py, '-u', '/content/colab_world_benchmark.py',\n"
                    "    '--homr-root', '/content/homr',\n"
                    "    '--bench-pack', '/content/bench_pack',\n"
                    "    '--weights-dir', '/content/homr_dombra_v2',\n"
                    f"    '--model-key', '{model_key}',\n"
                    "    '--out-json', '/content/world_benchmark_results.json',\n"
                    f"    '--smb-limit', '{args.smb_limit}',\n"
                    f"    '--polish-limit', '{args.polish_limit}',\n"
                    + ("    '--only-world',\n" if args.only_world else "")
                    + ("    '--skip-stock',\n" if args.skip_stock else "")
                    + ("    '--v4-inference',\n" if args.v4_inference else "")
                    + (f"    '--beam-size', '{args.beam_size}',\n" if args.beam_size > 1 else "")
                    + ("    '--stock-ablation',\n" if args.stock_ablation else "")
                    + "]\n"
                    "run_stream(cmd)\n"
                )

            # Run the whole job (setup + benchmark) detached on the VM and poll it with short heartbeats:
            # one long `colab exec` dies with "Connection was lost" on free-tier sessions.
            subprocess.run(["colab", "upload", "-s", args.session, setup_run, "/content/bench_job.py"], check=True)
            launch = os.path.join(tmp, "launch_bench.py")
            with open(launch, "w", encoding="utf-8") as f:
                f.write(
                    "import os, subprocess\n"
                    "for stale in ('/content/BENCH_EXIT_CODE.txt', '/content/bench.log'):\n"
                    "    if os.path.exists(stale): os.remove(stale)\n"
                    "with open('/content/run_bench.sh', 'w') as rf:\n"
                    "    rf.write('#!/usr/bin/env bash\\npython3 -u /content/bench_job.py > /content/bench.log 2>&1\\necho $? > /content/BENCH_EXIT_CODE.txt\\n')\n"
                    "os.chmod('/content/run_bench.sh', 0o755)\n"
                    "subprocess.Popen(['nohup', '/content/run_bench.sh'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
                    "stderr=subprocess.DEVNULL, start_new_session=True)\n"
                    "print('DETACHED_BENCH_LAUNCHED', flush=True)\n"
                )
            hb = os.path.join(tmp, "hb_bench.py")
            with open(hb, "w", encoding="utf-8") as f:
                f.write(
                    "import os\n"
                    "done = os.path.isfile('/content/BENCH_EXIT_CODE.txt')\n"
                    "rc = open('/content/BENCH_EXIT_CODE.txt').read().strip() if done else ''\n"
                    "lines = [l.strip() for l in open('/content/bench.log', errors='replace').read().splitlines() if l.strip()] "
                    "if os.path.isfile('/content/bench.log') else []\n"
                    "marks = [l for l in lines if l.startswith('[') and ('] Stock' in l or '] homr' in l or 'WORLD BENCHMARK' in l)]\n"
                    "print(f'HB_STATUS done={int(done)} rc={rc} | ' + (marks[-1][:160] if marks else (lines[-1][:160] if lines else '')), flush=True)\n"
                )
            print("[colab] Running world + Kazakh Dombra benchmarks detached on T4 GPU...", flush=True)
            subprocess.run(["colab", "exec", "-s", args.session, "--timeout", "120", "-f", launch], check=True)
            t_start = time.time()
            failures = 0
            while True:
                time.sleep(60)
                if time.time() - t_start > args.exec_timeout:
                    raise TimeoutError(f"Benchmark exceeded {args.exec_timeout}s")
                res = subprocess.run(["colab", "exec", "-s", args.session, "--timeout", "60", "-f", hb], capture_output=True, text=True, check=False)
                status = next((ln for ln in res.stdout.splitlines() if "HB_STATUS" in ln), "")
                if res.returncode != 0 or not status:
                    failures += 1
                    print(f"[hb] heartbeat warning ({failures}/5)", flush=True)
                    if failures >= 5:
                        raise RuntimeError("Colab session lost after 5 consecutive heartbeat failures")
                    continue
                failures = 0
                elapsed = int(time.time() - t_start)
                print(f"[{elapsed // 60:02d}m] {status}", flush=True)
                if "done=1 " in status:
                    log_local = os.path.join(results_dir, f"bench_{model_key}.log")
                    subprocess.run(["colab", "download", "-s", args.session, "/content/bench.log", log_local], check=False)
                    rc = status.split("rc=", 1)[1].split()[0]
                    if rc != "0":
                        raise RuntimeError(f"Benchmark job exited with code {rc}; log: {log_local}")
                    break

            out_json = os.path.join(results_dir, "world_benchmark_results.json")
            need_merge = (args.only_world or args.skip_stock) and os.path.isfile(out_json)
            dl_json = os.path.join(tmp, "bench_part.json") if need_merge else out_json
            subprocess.run(["colab", "download", "-s", args.session, "/content/world_benchmark_results.json", dl_json], check=True)
            if dl_json != out_json:
                merged = json.load(open(out_json, "r", encoding="utf-8"))
                part = json.load(open(dl_json, "r", encoding="utf-8"))
                for bkey, bval in part.get("benchmarks", {}).items():
                    if bkey in merged.setdefault("benchmarks", {}) and isinstance(merged["benchmarks"][bkey], dict) and isinstance(bval, dict):
                        if bkey == "kazakh_unseen_real_pdfs":
                            for slug, sval in bval.items():
                                merged["benchmarks"][bkey].setdefault(slug, {}).update(sval)
                        else:
                            merged["benchmarks"][bkey].update(bval)
                    else:
                        merged["benchmarks"][bkey] = bval
                merged[f"{model_key}BenchFinishedAt"] = part.get("finishedAt")
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(merged, f, ensure_ascii=False, indent=2)
                print(f"[done] Merged {model_key} benchmarks into -> {out_json}", flush=True)
            else:
                print(f"[done] Downloaded benchmark results -> {out_json}", flush=True)
        finally:
            if not args.keep_colab:
                print(f"[colab] Stopping session '{args.session}' (Zero Idle Burn)...", flush=True)
                subprocess.run(["colab", "stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
