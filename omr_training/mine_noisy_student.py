#!/usr/bin/env python3
"""
Stage 1 Orchestrator — Mine Mathematically Verified Real Kazakh Staves (Noisy Student)
across 40+ diverse Kazakh kui books on Colab T4 GPU.

Strictly EXCLUDES all test pieces (Қосалқа, Адай, Саржайлау) to guarantee ZERO test leakage.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
PIPE_DIR = os.path.join(REPO_ROOT, "omr_pipeline")

sys.path.insert(0, TRAIN_DIR)
import dataset_split  # noqa: E402
from homr_pin import HOMR_CUDA_SPEC, HOMR_GIT_TAG, HOMR_GIT_URL  # noqa: E402

# Locked test pieces and existing gold pieces come from benchmarks/eval_split.json. Titles are matched
# after transliteration, so spelling variants ("Сары жайлау", "Sarzhaylau") are excluded too.
SPLIT_CONFIG = dataset_split.load_split_config()


def _is_excluded_title(title: str) -> bool:
    return dataset_split.title_matches_test_piece(title, SPLIT_CONFIG, include_mining_excludes=True)


def select_diverse_leak_free_kui_ids(max_books: int = 45, max_pages_total: int = 90) -> list[dict]:
    data_json = os.path.join(PIPE_DIR, "repo_cache", "data.json")
    if not os.path.isfile(data_json):
        raise SystemExit(f"Catalog cache not found: {data_json}")
    catalog = json.load(open(data_json, "r", encoding="utf-8"))

    picked: list[dict] = []
    seen_collections: set[str] = set()
    total_pages = 0

    # Pass 1: 1 clean 1-to-2-page kui per distinct book collection (maximum font/book diversity!)
    for it in catalog["items"]:
        if _is_excluded_title(it["t"]):
            continue
        col = it["c"]
        if col in seen_collections:
            continue
        if 1 <= it["p"] <= 2 and 25 <= it["kb"] <= 700:
            seen_collections.add(col)
            picked.append(it)
            total_pages += it["p"]
            if len(picked) >= max_books or total_pages >= max_pages_total:
                break

    # Pass 2: fill up to max_pages_total with second pieces from distinct collections if needed
    if total_pages < max_pages_total:
        used_ids = {x["id"] for x in picked}
        for it in catalog["items"]:
            if it["id"] in used_ids:
                continue
            if _is_excluded_title(it["t"]):
                continue
            if 1 <= it["p"] <= 2 and 25 <= it["kb"] <= 700:
                picked.append(it)
                used_ids.add(it["id"])
                total_pages += it["p"]
                if total_pages >= max_pages_total:
                    break

    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine leak-free Noisy Student real Kazakh staves on Colab T4")
    parser.add_argument("--weights-dir", default=os.path.join(REPO_ROOT, "models", "homr_dombra_v4"))
    parser.add_argument("--max-books", type=int, default=95)
    parser.add_argument(
        "--second-weights-dir", default=None,
        help="Second teacher for the agreement gate: a weights dir, or 'stock' for homr's own weights (most independent)",
    )
    parser.add_argument("--reuse-session", action="store_true", help="Use an existing Colab session (skip `colab new`)")
    parser.add_argument("--keep-colab", action="store_true", help="Do not stop the Colab session afterwards")
    parser.add_argument("--exec-timeout", type=int, default=5400, help="Seconds for the remote mining run")
    parser.add_argument("--max-disagreement", type=float, default=0.0)
    parser.add_argument("--max-pages", type=int, default=140)
    parser.add_argument("--session", default="homr-mine-r2")
    parser.add_argument("--out-dir", default=os.path.join(TRAIN_DIR, "noisy_student_real_r2"))
    args = parser.parse_args()

    picks = select_diverse_leak_free_kui_ids(max_books=args.max_books, max_pages_total=args.max_pages)
    cols = len({x["c"] for x in picks})
    print(f"[mine] Selected {len(picks)} leak-free kuis across {cols} distinct Kazakh books (~{sum(x['p'] for x in picks)} pages)", flush=True)

    # Download selected PDFs into repo_cache/pdfs via fetch_from_repo.py
    fetch_py = os.path.join(PIPE_DIR, "fetch_from_repo.py")
    ids = [str(x["id"]) for x in picks]
    subprocess.run([sys.executable, fetch_py, "--ids", *ids], check=True)

    pdf_dir = os.path.join(PIPE_DIR, "repo_cache", "pdfs")
    weights_dir = os.path.abspath(args.weights_dir)
    onnx_files = sorted(glob.glob(os.path.join(weights_dir, "*.onnx")))
    if len(onnx_files) < 2:
        raise SystemExit(f"Expected ONNX weights in {weights_dir}")

    with tempfile.TemporaryDirectory(prefix="ns_mine_") as tmp:
        pages_dir = os.path.join(tmp, "pages")
        os.makedirs(pages_dir, exist_ok=True)
        for it in picks:
            matches = sorted(glob.glob(os.path.join(pdf_dir, f"{it['id']:04d}_*.pdf")))
            if not matches:
                continue
            prefix = os.path.join(pages_dir, f"k{it['id']:04d}")
            subprocess.run(["pdftoppm", "-png", "-r", "300", matches[0], prefix], check=False)

        pngs = sorted(glob.glob(os.path.join(pages_dir, "*.png")))
        print(f"[mine] Rendered {len(pngs)} real 300 DPI pages", flush=True)

        pages_zip = os.path.join(tmp, "mine_pages.zip")
        with zipfile.ZipFile(pages_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in pngs:
                zf.write(p, os.path.basename(p))

        tools_zip = os.path.join(tmp, "mine_tools.zip")
        with zipfile.ZipFile(tools_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(os.path.join(PIPE_DIR, "dombra_postprocess.py"), "dombra_postprocess.py")
            zf.write(os.path.join(PIPE_DIR, "scan_restorer.py"), "scan_restorer.py")
            zf.write(os.path.join(TRAIN_DIR, "run_homr_custom.py"), "run_homr_custom.py")
            zf.write(os.path.join(TRAIN_DIR, "dataset_split.py"), "dataset_split.py")
            zf.write(os.path.join(TRAIN_DIR, "pseudo_label_agreement.py"), "pseudo_label_agreement.py")

        weights_zip = os.path.join(tmp, "weights_v3.zip")
        with zipfile.ZipFile(weights_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for fp in onnx_files:
                zf.write(fp, os.path.basename(fp))

        weights_b_zip = None
        use_stock_b = args.second_weights_dir == "stock"
        if args.second_weights_dir and not use_stock_b:
            onnx_b = sorted(glob.glob(os.path.join(os.path.abspath(args.second_weights_dir), "*.onnx")))
            if len(onnx_b) < 2:
                raise SystemExit(f"Expected ONNX weights in {args.second_weights_dir}")
            weights_b_zip = os.path.join(tmp, "weights_teacher_b.zip")
            with zipfile.ZipFile(weights_b_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                for fp in onnx_b:
                    zf.write(fp, os.path.basename(fp))

        print(
            f"[mine] Packing done: pages={os.path.getsize(pages_zip)//(1024*1024)} MB, "
            f"weights={os.path.getsize(weights_zip)//(1024*1024)} MB",
            flush=True,
        )

        if not args.reuse_session:
            subprocess.run(["colab", "new", "-s", args.session, "--gpu", "T4"], check=True)
        try:
            subprocess.run(["colab", "upload", "-s", args.session, pages_zip, "/content/mine_pages.zip"], check=True)
            subprocess.run(["colab", "upload", "-s", args.session, tools_zip, "/content/mine_tools.zip"], check=True)
            subprocess.run(["colab", "upload", "-s", args.session, weights_zip, "/content/weights_v3.zip"], check=True)
            if weights_b_zip:
                subprocess.run(["colab", "upload", "-s", args.session, weights_b_zip, "/content/weights_teacher_b.zip"], check=True)
            subprocess.run(
                ["colab", "upload", "-s", args.session, os.path.join(TRAIN_DIR, "colab_mine_worker.py"), "/content/colab_mine_worker.py"],
                check=True,
            )

            launch_py = os.path.join(tmp, "launch_mine.py")
            with open(launch_py, "w", encoding="utf-8") as f:
                f.write(
                    "import os, shutil, subprocess, sys, zipfile\n"
                    "def run_stream(cmd):\n"
                    "    print('>>>', ' '.join(cmd), flush=True)\n"
                    "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
                    "    for line in p.stdout:\n"
                    "        print(line, end='', flush=True)\n"
                    "    rc = p.wait()\n"
                    "    if rc != 0:\n"
                    "        raise SystemExit(rc)\n"
                    "for z, d in [\n"
                    "    ('/content/mine_pages.zip', '/content/mine_pages'),\n"
                    "    ('/content/mine_tools.zip', '/content/mine_tools'),\n"
                    "    ('/content/weights_v3.zip', '/content/homr_dombra_v3'),\n"
                    + ("    ('/content/weights_teacher_b.zip', '/content/teacher_b'),\n" if weights_b_zip else "")
                    + "]:\n"
                    "    os.makedirs(d, exist_ok=True)\n"
                    "    with zipfile.ZipFile(z) as zf: zf.extractall(d)\n"
                    "if not os.path.isdir('/content/homr/.git'):\n"
                    f"    run_stream(['git', 'clone', '--depth', '1', '--branch', '{HOMR_GIT_TAG}', '{HOMR_GIT_URL}', '/content/homr'])\n"
                    "uv = shutil.which('uv') or '/usr/local/bin/uv'\n"
                    "venv_py = '/content/mine_venv/bin/python'\n"
                    "if not os.path.isfile(venv_py):\n"
                    "    run_stream([uv, 'venv', '--python', '3.12', '/content/mine_venv'])\n"
                    f"    run_stream([uv, 'pip', 'install', '--python', venv_py, '{HOMR_CUDA_SPEC}', 'editdistance'])\n"
                    "    run_stream([uv, 'pip', 'install', '--python', venv_py, '--index-url', 'https://download.pytorch.org/whl/cpu', 'torch'])\n"
                    "run_stream([venv_py, '-m', 'homr.main', '--init', '--no-title'])\n"
                    + (
                        "teacher_b = subprocess.check_output([venv_py, '-c', 'import homr.transformer.configs as c, os; "
                        "print(os.path.dirname(c.__file__))'], text=True).strip()\n"
                        if use_stock_b else "teacher_b = '/content/teacher_b'\n"
                    )
                    + "run_stream([venv_py, '-u', '/content/colab_mine_worker.py'"
                    + (
                        f", '--second-weights-dir', teacher_b, '--max-disagreement', '{args.max_disagreement}'"
                        if (weights_b_zip or use_stock_b) else ""
                    )
                    + "])\n"
                )

            subprocess.run(["colab", "exec", "-s", args.session, "--timeout", str(args.exec_timeout), "-f", launch_py], check=True)
            dl_zip = os.path.join(tmp, "noisy_student_mined.zip")
            subprocess.run(["colab", "download", "-s", args.session, "/content/noisy_student_mined.zip", dl_zip], check=True)
            if os.path.exists(args.out_dir):
                shutil.rmtree(args.out_dir)
            os.makedirs(args.out_dir, exist_ok=True)
            with zipfile.ZipFile(dl_zip) as zf:
                zf.extractall(args.out_dir)
            print(f"[done] Extracted mined Noisy-Student real Kazakh dataset -> {args.out_dir}", flush=True)
            stats_p = os.path.join(args.out_dir, "mining_stats.json")
            if os.path.isfile(stats_p):
                print(open(stats_p, "r", encoding="utf-8").read())
        finally:
            if not args.keep_colab:
                print(f"[colab] Stopping session '{args.session}' (Zero Idle Burn)...", flush=True)
                subprocess.run(["colab", "stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
