#!/usr/bin/env python3
"""
Compare original homr 1.0.0 with homr_dombra_v7 on the synthetic kuis, on Modal GPUs.

  --mode gpus     time the same 30 pages with v7 on several GPU types
  --mode compare  read all pages with every variant on one GPU type, then score them
  --mode real     read 40 real archive pages that v7, v8 and v13 were not trained on (no gold: report.py cannot score them)
  --mode score    only recompute OMR-NED for the saved predictions (CPU)

Run from the repository root:
  uvx --offline --python 3.12 --from modal modal run benchmarks/synthetic_kuis/modal_compare.py --mode gpus
  uvx --offline --python 3.12 --from modal modal run benchmarks/synthetic_kuis/modal_compare.py --mode compare --gpu L4
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = ("clean", "old", "archive")
FLAGS = ["--auto-restore", "--constrained-decoding", "--dombra-mode"]
FIXES = ["--meter-tuplets", "--staff-repair", "--heal-lines"]
VARIANTS = {"homr": ("stock", None), "homr_flags": ("stock", FLAGS), "v7_plain": ("v7", []), "v7": ("v7", FLAGS),
            # the same with homr's unreleased staff detection (see upstream_staff_detection.py)
            "homr_newstaff": ("stock", None), "v7_newstaff": ("v7", FLAGS),
            # the models trained after v7
            **{v: (v, FLAGS) for v in ("v8", "v9", "v10", "v11", "v12", "v13")},
            # v13 as the main tool runs it: with the fixes, alone or checked by original homr
            "v13_one": ("v13", FLAGS + FIXES), "v13_two": ("v13", FLAGS + FIXES + ["--second-weights", "stock"])}
CORES, MEM_GIB = 4, 8

if modal.is_local():
    REPO = os.path.dirname(os.path.dirname(HERE))
    sys.path.insert(0, os.path.join(REPO, "omr_training"))
    from homr_pin import HOMR_CUDA_SPEC, HOMR_GIT_TAG, HOMR_GIT_URL
else:
    REPO, HOMR_CUDA_SPEC, HOMR_GIT_TAG, HOMR_GIT_URL = "/", "homr[cuda]==1.0.0", "v1.0.0", "https://github.com/liebharc/homr.git"

app = modal.App("homr-synthetic-kuis")
vol = modal.Volume.from_name("homr-kazakh-dombra-vol")

# Same layers as omr_training/modal_runner.py so the cached image is reused.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "poppler-utils", "libgl1", "libglib2.0-0", "curl", "ca-certificates")
    .pip_install(HOMR_CUDA_SPEC, "editdistance", "opencv-python-headless", "pillow", "numpy")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .run_commands(f"git clone --depth 1 --branch {HOMR_GIT_TAG} {HOMR_GIT_URL} /opt/homr", "python -m homr.main --init --no-title")
    .pip_install("datasets>=2.18,<4", "huggingface-hub>=0.34.0,<1.0", "music21", "musicdiff", "converter21")
    .add_local_file(os.path.join(REPO, "omr_training", "run_homr_custom.py"), "/opt/repo/omr_training/run_homr_custom.py")
    .add_local_file(os.path.join(REPO, "omr_training", "homr_fixes.py"), "/opt/repo/omr_training/homr_fixes.py")
    .add_local_file(os.path.join(REPO, "omr_training", "staff_finder.py"), "/opt/repo/omr_training/staff_finder.py")
    .add_local_file(os.path.join(REPO, "omr_pipeline", "scan_restorer.py"), "/opt/repo/omr_pipeline/scan_restorer.py")
    .add_local_file(os.path.join(REPO, "omr_pipeline", "dombra_postprocess.py"), "/opt/repo/omr_pipeline/dombra_postprocess.py")
    .add_local_file(os.path.join(REPO, "benchmarks", "metrics.py"), "/opt/repo/benchmarks/metrics.py")
    .add_local_file(os.path.join(HERE, "upstream_staff_detection.py"), "/opt/repo/upstream_staff_detection.py")
)


@app.function(image=image, gpu="L4", cpu=CORES, memory=MEM_GIB * 1024, timeout=1800, volumes={"/vol": vol})
def read_pages(variant: str, pdfs: dict[str, bytes]) -> dict:
    """Read every page with one variant. Returns the MusicXML files, per-page seconds and the log tail."""
    import shutil
    import tempfile
    import zipfile

    import homr
    import homr.transformer.configs as cfg

    work = tempfile.mkdtemp()
    for name, blob in pdfs.items():
        pdf = os.path.join("/tmp", name + ".pdf")
        with open(pdf, "wb") as f:
            f.write(blob)
        subprocess.run(["pdftoppm", "-r", "300", "-singlefile", "-png", pdf, os.path.join(work, name)], check=True)

    # A container may serve several variants, so always put the right staff detection in place.
    target = os.path.join(os.path.dirname(homr.__file__), "staff_detection.py")
    if not os.path.exists("/tmp/staff_detection.orig"):
        shutil.copy(target, "/tmp/staff_detection.orig")
    shutil.copy("/opt/repo/upstream_staff_detection.py" if variant.endswith("_newstaff") else "/tmp/staff_detection.orig", target)
    weights, flags = VARIANTS[variant]
    if flags is None:  # exactly what a user gets from GitHub / PyPI
        cmd = [sys.executable, "-u", "-m", "homr.main", "--no-title", work]
    else:
        wdir = os.path.dirname(cfg.__file__)
        if weights != "stock":
            wdir = f"/tmp/{weights}"
            bundle = f"homr_dombra_{weights}_bundle.zip"
            with zipfile.ZipFile(next(p for p in (f"/vol/cache/{bundle}", f"/vol/outputs/{bundle}") if os.path.isfile(p))) as zf:
                zf.extractall(wdir)
        cmd = [sys.executable, "-u", "/opt/repo/omr_training/run_homr_custom.py", "--weights-dir", wdir, *flags, "--no-title", work]

    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log, marks = [], []
    for line in proc.stdout:
        log.append(line)
        if line.startswith(("Finished /", "An error occurred while processing")):
            marks.append(time.time() - t0)
    proc.wait()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    xml = {}
    for name in pdfs:
        p = os.path.join(work, name + ".musicxml")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                xml[name] = f.read()
    return {"variant": variant, "gpu": gpu, "xml": xml, "marks": marks, "total": time.time() - t0, "rc": proc.returncode,
            "second": [x.strip() for x in log if "second reader" in x],
            "errors": [x.strip() for x in log if "error" in x.lower()][:12], "log": "".join(log)[-6000:]}


@app.function(image=image, cpu=1, memory=3072, timeout=1500)
def omr_ned(key: str, gold: str, pred: str) -> tuple[str, dict]:
    """musicdiff OMR-NED for one page (CPU only)."""
    sys.path.insert(0, "/opt/repo/benchmarks")
    import tempfile

    from metrics import compute_musicdiff_metrics

    d = tempfile.mkdtemp()
    paths = []
    for n, s in (("g", gold), ("p", pred)):
        paths.append(os.path.join(d, n + ".musicxml"))
        with open(paths[-1], "w", encoding="utf-8") as f:
            f.write(s)
    try:
        m = compute_musicdiff_metrics(*paths)
        return key, {"ned": m["default"]["omrNedPct"], "ned_notes": m["notesAndRests"]["omrNedPct"]}
    except Exception as e:  # an unreadable prediction is a failed page, not a crash
        return key, {"error": f"{type(e).__name__}: {e}"[:200]}


def _pdfs() -> dict[str, bytes]:
    out = {}
    for kind in KINDS:
        for p in sorted(glob.glob(os.path.join(HERE, "pdf", kind, "*.pdf"))):
            with open(p, "rb") as f:
                out[f"{kind}_{os.path.basename(p)[:-4]}"] = f.read()
    return out


def _real_pages(n: int = 40) -> dict[str, bytes]:
    """First pages of kuis from different books that are not in the round-3 training data nor in the locked test."""
    import random
    import re

    import dataset_split

    with open(os.path.join(REPO, "omr_training", "noisy_student_real_r3", "manifest.jsonl"), encoding="utf-8") as f:
        seen = {int(re.search(r"k(\d+)", json.loads(x)["page"]).group(1)) for x in f}
    with open(os.path.join(REPO, "omr_pipeline", "repo_cache", "data.json"), encoding="utf-8") as f:
        info = {i["id"]: i for i in json.load(f)["items"]}
    files = sorted(glob.glob(os.path.join(REPO, "omr_pipeline", "repo_cache", "pdfs", "*.pdf")))
    random.Random(0).shuffle(files)
    out, books = {}, set()
    for p in files:
        k = int(re.search(r"(\d+)", os.path.basename(p)).group(1))
        if k in seen or k not in info or dataset_split.title_matches_test_piece(info[k]["t"], include_mining_excludes=True) or info[k]["c"] in books:
            continue
        books.add(info[k]["c"])
        with open(p, "rb") as f:
            out[f"real_k{k:04d}"] = f.read()
        if len(out) == n:
            break
    return out


def _save(res: dict, tag: str) -> None:
    d = os.path.join(HERE, "pred", tag)
    os.makedirs(d, exist_ok=True)
    for name, s in res["xml"].items():
        with open(os.path.join(d, name + ".musicxml"), "w", encoding="utf-8") as f:
            f.write(s)


@app.local_entrypoint()
def main(mode: str = "compare", gpu: str = "L4", gpus: str = "T4,L4,A10,L40S,A100-40GB", variants: str = "homr,homr_flags,v7_plain,v7") -> None:
    pdfs = _pdfs()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    print(f"{len(pdfs)} pages")
    if mode == "gpus":
        calls = {g: read_pages.with_options(gpu=g).spawn("v7", pdfs) for g in gpus.split(",")}
        rows = {}
        for g, c in calls.items():
            try:
                r = c.get()
            except Exception as e:
                print(g, "failed:", str(e)[:300])
                continue
            _save(r, f"gpu_{g}")
            rows[g] = {"name": r["gpu"], "pages": len(r["xml"]), "total_s": round(r["total"], 1), "s_per_page": round(r["total"] / len(pdfs), 2), "marks": len(r["marks"]), "rc": r["rc"], "errors": r["errors"]}
            print(g, rows[g], flush=True)
        with open(os.path.join(HERE, "results", "gpus.json"), "w") as f:
            json.dump(rows, f, indent=1)
        return

    if mode == "real":
        pages = _real_pages()
        print(len(pages), "real pages")
        for v, c in [(v, read_pages.with_options(gpu=gpu).spawn(v, pages)) for v in variants.split(",")]:
            r = c.get()
            _save(r, f"real_{v}")
            print("\n".join(r.get("second", [])))
            print(v, "read", len(r["xml"]), "seconds", round(r["total"], 1), r["errors"][:3], flush=True)
        return

    names = variants.split(",")
    runs = {} if mode == "score" else {v: read_pages.with_options(gpu=gpu).spawn(v, pdfs) for v in names}
    jobs, meta = [], {}
    for v, c in runs.items():
        r = c.get()
        _save(r, v)
        meta[v] = {"gpu": r["gpu"], "pages": len(r["xml"]), "total_s": round(r["total"], 1), "marks": [round(x, 1) for x in r["marks"]],
                   "rc": r["rc"], "errors": r["errors"]}
        print(v, meta[v], flush=True)
    for v in names:
        for p in sorted(glob.glob(os.path.join(HERE, "pred", v, "*.musicxml"))):
            name = os.path.basename(p)[:-9]
            with open(p, encoding="utf-8") as f, open(os.path.join(HERE, "gold", name.split("_")[1] + ".musicxml"), encoding="utf-8") as g:
                jobs.append((f"{v}/{name}", g.read(), f.read()))
    ned = dict(omr_ned.starmap(jobs, order_outputs=False))
    old = {}
    path = os.path.join(HERE, "results", "runs.json")
    if os.path.isfile(path):
        old = json.load(open(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"meta": {**old.get("meta", {}), **meta}, "ned": {**old.get("ned", {}), **ned}}, f, indent=1)
    print("scored", len(ned), "pages;", sum("error" in x for x in ned.values()), "failed")
