#!/usr/bin/env python3
"""
Modal GPU runner for `homr-kazakh-dombra` (parallel L4 mining, A100-40GB BF16 training, L4 world bench).

Usage:
  uvx --python 3.12 --from modal modal run omr_training/modal_runner.py --mode mine --shards 4
  uvx --python 3.12 --from modal modal run omr_training/modal_runner.py --mode train --version v9 \
      --out-dir omr_training/noisy_student_real_r4 --ns-oversample 1 --replay-grandstaff 500 --epochs 3 --lr 5e-6
  uvx --python 3.12 --from modal modal run omr_training/modal_runner.py --mode bench-world --version v9
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(REPO_ROOT, "omr_training")
PIPE_DIR = os.path.join(REPO_ROOT, "omr_pipeline")
BENCH_DIR = os.path.join(REPO_ROOT, "benchmarks")
MODELS_DIR = os.path.join(REPO_ROOT, "models")

if modal.is_local():
    sys.path.insert(0, TRAIN_DIR)
    from homr_pin import HOMR_CUDA_SPEC, HOMR_GIT_TAG, HOMR_GIT_URL  # noqa: E402
else:
    HOMR_CUDA_SPEC = "homr[cuda]==1.0.0"
    HOMR_GIT_TAG = "v1.0.0"
    HOMR_GIT_URL = "https://github.com/liebharc/homr.git"

app = modal.App("homr-kazakh-dombra")
vol = modal.Volume.from_name("homr-kazakh-dombra-vol", create_if_missing=True)

_BASE_MINE_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "poppler-utils", "libgl1", "libglib2.0-0", "curl", "ca-certificates")
    .pip_install(HOMR_CUDA_SPEC, "editdistance", "opencv-python-headless", "pillow", "numpy")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .run_commands(
        f"git clone --depth 1 --branch {HOMR_GIT_TAG} {HOMR_GIT_URL} /opt/homr",
        "python -m homr.main --init --no-title",
    )
)

mine_image = (
    _BASE_MINE_IMAGE
    .add_local_file(os.path.join(PIPE_DIR, "dombra_postprocess.py"), "/opt/tools/dombra_postprocess.py")
    .add_local_file(os.path.join(PIPE_DIR, "scan_restorer.py"), "/opt/tools/scan_restorer.py")
    .add_local_file(os.path.join(TRAIN_DIR, "run_homr_custom.py"), "/opt/tools/run_homr_custom.py")
    .add_local_file(os.path.join(TRAIN_DIR, "dataset_split.py"), "/opt/tools/dataset_split.py")
    .add_local_file(os.path.join(TRAIN_DIR, "pseudo_label_agreement.py"), "/opt/tools/pseudo_label_agreement.py")
    .add_local_file(os.path.join(TRAIN_DIR, "colab_mine_worker.py"), "/opt/tools/colab_mine_worker.py")
)

al_image = (
    _BASE_MINE_IMAGE
    .apt_install("libcairo2")
    .pip_install("verovio", "cairosvg")
    .add_local_file(os.path.join(PIPE_DIR, "dombra_postprocess.py"), "/opt/tools/dombra_postprocess.py")
    .add_local_file(os.path.join(PIPE_DIR, "scan_restorer.py"), "/opt/tools/scan_restorer.py")
    .add_local_file(os.path.join(TRAIN_DIR, "run_homr_custom.py"), "/opt/tools/run_homr_custom.py")
    .add_local_file(os.path.join(TRAIN_DIR, "dataset_split.py"), "/opt/tools/dataset_split.py")
    .add_local_file(os.path.join(TRAIN_DIR, "pseudo_label_agreement.py"), "/opt/tools/pseudo_label_agreement.py")
    .add_local_file(os.path.join(TRAIN_DIR, "colab_mine_worker.py"), "/opt/tools/colab_mine_worker.py")
    .add_local_file(os.path.join(TRAIN_DIR, "active_learning.py"), "/opt/tools/active_learning.py")
    .add_local_file(os.path.join(TRAIN_DIR, "colab_al_mine_worker.py"), "/opt/tools/colab_al_mine_worker.py")
)

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0", "curl", "ca-certificates")
    .pip_install(
        "torch==2.15.0",
        "torchvision",
        "timm",
        "transformers>=4.53.2,<5",
        "accelerate",
        "safetensors",
        "pytorch-lightning>=2.6.1,<3",
        "x-transformers>=2.16.1,<2.31.19",
        "segmentation-models-pytorch>=0.5.0,<0.7",
        "albumentations>=2.0.8,<3",
        "augraphy>=8.2.6,<9",
        "opencv-python-headless",
        "pillow",
        "numpy",
        "scipy",
        "shapely",
        "pypdfium2",
        "rapidocr",
        "pydantic",
        "requests",
        "typing_extensions",
        "onnx>=1.20.1,<2",
        "onnxconverter-common>=1.16.0,<2",
        "onnxscript>=0.6.2,<0.8",
        "onnxruntime-gpu[cuda,cudnn]>=1.24.1,<2",
        "editdistance",
        "music21",
        "tqdm",
        "einops",
        "datasets>=2.18,<4",
        "huggingface-hub>=0.34.0,<1.0",
    )
    .run_commands(f"git clone --depth 1 --branch {HOMR_GIT_TAG} {HOMR_GIT_URL} /opt/homr")
    .add_local_file(os.path.join(TRAIN_DIR, "colab_finetune_worker.py"), "/opt/tools/colab_finetune_worker.py")
    .add_local_file(os.path.join(TRAIN_DIR, "train_helpers.py"), "/opt/tools/train_helpers.py")
    .add_local_file(os.path.join(TRAIN_DIR, "dataset_split.py"), "/opt/tools/dataset_split.py")
    .add_local_file(os.path.join(TRAIN_DIR, "wise_ft.py"), "/opt/tools/wise_ft.py")
)

bench_image = (
    _BASE_MINE_IMAGE
    .pip_install("datasets>=2.18,<4", "huggingface-hub>=0.34.0,<1.0", "music21", "musicdiff", "converter21")
    .add_local_file(os.path.join(PIPE_DIR, "dombra_postprocess.py"), "/opt/tools/dombra_postprocess.py")
    .add_local_file(os.path.join(PIPE_DIR, "scan_restorer.py"), "/opt/tools/scan_restorer.py")
    .add_local_file(os.path.join(TRAIN_DIR, "run_homr_custom.py"), "/opt/tools/run_homr_custom.py")
    .add_local_file(os.path.join(TRAIN_DIR, "dataset_split.py"), "/opt/tools/dataset_split.py")
    .add_local_file(os.path.join(TRAIN_DIR, "homr_fixes.py"), "/opt/tools/homr_fixes.py")
    .add_local_file(os.path.join(TRAIN_DIR, "staff_finder.py"), "/opt/tools/staff_finder.py")
    .add_local_file(os.path.join(BENCH_DIR, "metrics.py"), "/opt/tools/metrics.py")
    .add_local_file(os.path.join(BENCH_DIR, "colab_world_benchmark.py"), "/opt/tools/colab_world_benchmark.py")
    .add_local_file(os.path.join(BENCH_DIR, "eval_staves.py"), "/opt/tools/eval_staves.py")
    .add_local_file(os.path.join(BENCH_DIR, "gold_normalize.py"), "/opt/tools/gold_normalize.py")
    .add_local_file(os.path.join(BENCH_DIR, "paired_bootstrap.py"), "/opt/tools/paired_bootstrap.py")
    .add_local_file(os.path.join(BENCH_DIR, "eval_split.json"), "/opt/tools/eval_split.json")
    .add_local_file(
        os.path.join(REPO_ROOT, "omr_output", "qosalqa_homr", "qosalqa_homr.musicxml"),
        "/opt/tools/qosalqa_homr.musicxml",
    )
)


@app.function(image=mine_image, gpu="L4", timeout=2700, volumes={"/vol": vol})
def mine_shard_remote(
    shard_idx: int,
    pdf_blobs: list[tuple[str, bytes]],
    run_tag: str = "r4",
    weights_tag: str = "v7.0.0",
    weights_asset: str = "homr_dombra_v7_bundle.zip",
    max_disagreement: float = 0.0,
) -> str:
    import onnxruntime as ort

    print(f"[shard {shard_idx}] ORT providers: {ort.get_available_providers()}", flush=True)
    for d in (
        "/content/mine_pdfs",
        "/content/mine_pages",
        "/content/mine_work",
        "/content/mine_work_teacher_b",
        "/content/noisy_student_out",
        "/content/weights_v7",
    ):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)
    if os.path.exists("/content/noisy_student_mined.zip"):
        os.remove("/content/noisy_student_mined.zip")

    url = f"https://github.com/Azamaperdeev05/homr-kazakh-dombra/releases/download/{weights_tag}/{weights_asset}"
    print(f"[shard {shard_idx}] Fetching weights from {url}", flush=True)
    subprocess.run(["curl", "-fL", "--retry", "3", "-o", "/tmp/weights.zip", url], check=True)
    with zipfile.ZipFile("/tmp/weights.zip") as zf:
        zf.extractall("/content/weights_v7")
    os.remove("/tmp/weights.zip")

    for fname, data in pdf_blobs:
        pdf_p = os.path.join("/content/mine_pdfs", fname)
        with open(pdf_p, "wb") as f:
            f.write(data)
        stem = os.path.splitext(fname)[0]
        subprocess.run(
            ["pdftoppm", "-png", "-r", "300", pdf_p, f"/content/mine_pages/{stem}"],
            check=False,
        )

    pages = sorted(glob.glob("/content/mine_pages/*.png"))
    print(f"[shard {shard_idx}] Rendered {len(pages)} pages from {len(pdf_blobs)} PDFs", flush=True)

    stock_dir = subprocess.check_output(
        [sys.executable, "-I", "-c", "import homr.transformer.configs as c, os; print(os.path.dirname(c.__file__))"],
        text=True,
        cwd="/",
    ).strip()
    print(f"[shard {shard_idx}] Stock second teacher dir: {stock_dir}", flush=True)

    cmd = [
        sys.executable, "-u", "/opt/tools/colab_mine_worker.py",
        "--homr-root", "/opt/homr",
        "--pages-dir", "/content/mine_pages",
        "--weights-dir", "/content/weights_v7",
        "--tools-dir", "/opt/tools",
        "--second-weights-dir", stock_dir,
        "--max-disagreement", str(max_disagreement),
        "--out-zip", "/content/noisy_student_mined.zip",
    ]
    subprocess.run(cmd, check=True)

    rel_out = f"mined_shards/{run_tag}/shard_{shard_idx}.zip"
    abs_out = os.path.join("/vol", rel_out)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    shutil.copy2("/content/noisy_student_mined.zip", abs_out)
    vol.commit()
    print(f"[shard {shard_idx}] Saved to Volume -> {rel_out}", flush=True)
    return rel_out


@app.function(image=al_image, gpu="L4", timeout=1800, volumes={"/vol": vol})
def mine_al_shard_remote(
    shard_idx: int,
    pdf_blobs: list[tuple[str, bytes]],
    meta_by_kui: dict[str, dict],
    run_tag: str = "al_r1",
    max_candidates: int = 35,
) -> dict:
    """Run v7 + stock on L4 GPU, extract disagreements, and render Verovio PNGs right on Modal."""
    import onnxruntime as ort

    print(f"[al-shard {shard_idx}] ORT providers: {ort.get_available_providers()}", flush=True)
    for d in (
        "/content/al_pdfs",
        "/content/al_pages",
        "/content/al_work_v7",
        "/content/al_work_stock",
        "/content/al_stage",
        "/content/al_out",
        "/content/weights_v7",
    ):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)
    if os.path.exists("/content/al_shard.zip"):
        os.remove("/content/al_shard.zip")

    v7_vol_cache = "/vol/cache/homr_dombra_v7_bundle.zip"
    if not os.path.isfile(v7_vol_cache):
        os.makedirs(os.path.dirname(v7_vol_cache), exist_ok=True)
        v7_url = "https://github.com/Azamaperdeev05/homr-kazakh-dombra/releases/download/v7.0.0/homr_dombra_v7_bundle.zip"
        print(f"[al-shard {shard_idx}] Caching v7 weights -> {v7_vol_cache}...", flush=True)
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", v7_vol_cache, v7_url], check=True)
        vol.commit()
    with zipfile.ZipFile(v7_vol_cache) as zf:
        zf.extractall("/content/weights_v7")

    for fname, data in pdf_blobs:
        pdf_p = os.path.join("/content/al_pdfs", fname)
        with open(pdf_p, "wb") as f:
            f.write(data)
        stem = os.path.splitext(fname)[0]
        subprocess.run(
            ["pdftoppm", "-png", "-r", "300", pdf_p, f"/content/al_pages/{stem}"],
            check=False,
        )

    pages = sorted(glob.glob("/content/al_pages/*.png"))
    print(f"[al-shard {shard_idx}] Rendered {len(pages)} pages from {len(pdf_blobs)} PDFs", flush=True)

    meta_p = "/content/al_meta.json"
    with open(meta_p, "w", encoding="utf-8") as mf:
        json.dump(meta_by_kui, mf, ensure_ascii=False)

    stock_dir = subprocess.check_output(
        [sys.executable, "-I", "-c", "import homr.transformer.configs as c, os; print(os.path.dirname(c.__file__))"],
        text=True,
        cwd="/",
    ).strip()

    cmd = [
        sys.executable,
        "-u",
        "/opt/tools/colab_al_mine_worker.py",
        "--homr-root",
        "/opt/homr",
        "--pages-dir",
        "/content/al_pages",
        "--weights-dir",
        "/content/weights_v7",
        "--second-weights-dir",
        stock_dir,
        "--tools-dir",
        "/opt/tools",
        "--meta-json",
        meta_p,
        "--max-candidates",
        str(max_candidates),
        "--out-zip",
        "/content/al_shard.zip",
    ]
    subprocess.run(cmd, check=True)

    rel_out = f"al_shards/{run_tag}/shard_{shard_idx}.zip"
    abs_out = os.path.join("/vol", rel_out)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    shutil.copy2("/content/al_shard.zip", abs_out)
    vol.commit()

    with open("/content/al_shard.zip", "rb") as zf_in:
        zbytes = zf_in.read()
    with open("/content/al_out/candidates.json", "r", encoding="utf-8") as cf:
        stats = json.load(cf).get("stats", {})
    print(f"[al-shard {shard_idx}] Done -> {rel_out} ({len(zbytes)/1024:.0f} KB)", flush=True)
    return {"shardIdx": shard_idx, "volPath": rel_out, "stats": stats, "zipBytes": zbytes}


@app.function(image=train_image, gpu="A100-40GB", timeout=3600, volumes={"/vol": vol})
def train_remote(
    version: str,
    pack_rel_path: str,
    epochs: int = 3,
    lr: float = 5e-6,
    batch_size: int = 12,
    grad_accum: int = 2,
    ns_oversample: int = 1,
    dynamic_oversample: int = 1,
    replay_grandstaff: int = 500,
    ss_end_prob: float = 0.70,
    wise_ft_alphas: str = "0.3,0.5,0.7,0.85,1.0",
    wise_ft_tolerance: float = 0.0002,
    freeze_encoder_stages: int = 2,
    clean_real_aug: bool = True,
    select_by: str = "autoreg",
    autoreg_val_samples: int = 48,
    autoreg_synth_samples: int = 0,
    reuse_shards_vol_dir: str = "",
    finalize_ckpts: str = "",
    autoreg_only: str = "",
    real_oversample: int = 6,
    gold_val_ratio: float = 0.25,
    init_from: str = "",
    wise_base: str = "",
    train_only: bool = False,
    synth_limit: int = 0,
) -> dict:
    import torch

    vol.reload()
    print(f"[train] GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)

    os.makedirs("/content", exist_ok=True)
    os.makedirs("/vol/cache", exist_ok=True)
    os.makedirs("/vol/outputs", exist_ok=True)
    shutil.rmtree("/tmp/dombra_pack", ignore_errors=True)
    shutil.rmtree("/tmp/homr_dombra_out", ignore_errors=True)
    os.makedirs("/tmp/dombra_pack", exist_ok=True)
    os.makedirs("/tmp/homr_dombra_out", exist_ok=True)

    pack_path = os.path.join("/vol", pack_rel_path)
    with zipfile.ZipFile(pack_path) as zf:
        zf.extractall("/tmp/dombra_pack")

    # Populate noisy_student samples directly from pre-stored Modal Volume shard zips (avoids re-uploading 60+ MB)
    if reuse_shards_vol_dir:
        manifest_p = "/tmp/dombra_pack/pack_manifest.json"
        with open(manifest_p, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)
        wanted: dict[str, str] = {}
        for item in manifest.get("samples", []):
            if item.get("source") != "noisy_student_real":
                continue
            sid = item["sampleId"]
            for rel_key in ("image", "musicxml"):
                rel_p = item[rel_key]
                abs_p = os.path.join("/tmp/dombra_pack", rel_p)
                if not os.path.isfile(abs_p):
                    arc_name = f"images/{sid}.png" if rel_key == "image" else f"musicxml/{sid}.musicxml"
                    wanted[arc_name] = abs_p
        if wanted:
            shard_zips = sorted(glob.glob(os.path.join("/vol", reuse_shards_vol_dir, "shard_*.zip")))
            print(f"[train] Populating {len(wanted)} files from {len(shard_zips)} Volume shards in {reuse_shards_vol_dir}...", flush=True)
            for sz in shard_zips:
                with zipfile.ZipFile(sz) as zf:
                    names = set(zf.namelist())
                    for arc_name, dst_p in list(wanted.items()):
                        if arc_name in names:
                            os.makedirs(os.path.dirname(dst_p), exist_ok=True)
                            with zf.open(arc_name) as src_f, open(dst_p, "wb") as dst_f:
                                shutil.copyfileobj(src_f, dst_f)
                            del wanted[arc_name]
            if wanted:
                sample_missing = sorted(wanted.keys())[:5]
                raise RuntimeError(
                    f"Missing {len(wanted)} noisy_student files after scanning Volume shards: {sample_missing}"
                )
            print("[train] All noisy_student files verified present!", flush=True)

    ckpt_dir = "/opt/homr/training/architecture/transformer"
    os.makedirs(ckpt_dir, exist_ok=True)
    cached_ckpts = glob.glob("/vol/cache/pytorch_model_617*.pth")
    for cp in cached_ckpts:
        dst = os.path.join(ckpt_dir, os.path.basename(cp))
        if not os.path.isfile(dst):
            shutil.copy2(cp, dst)
            print(f"[train] Restored cached base checkpoint: {os.path.basename(cp)}", flush=True)

    cmd = [
        sys.executable, "-u", "/opt/tools/colab_finetune_worker.py",
        "--homr-root", "/opt/homr",
        "--pack-dir", "/tmp/dombra_pack",
        "--out-dir", "/tmp/homr_dombra_out",
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--batch-size", str(batch_size),
        "--grad-accum", str(grad_accum),
        "--ns-oversample", str(ns_oversample),
        "--dynamic-oversample", str(dynamic_oversample),
        "--replay-grandstaff", str(replay_grandstaff),
        "--ss-end-prob", str(ss_end_prob),
        "--wise-ft-alphas", wise_ft_alphas,
        "--wise-ft-tolerance", str(wise_ft_tolerance),
        "--freeze-encoder-stages", str(freeze_encoder_stages),
        "--select-by", select_by,
        "--autoreg-val-samples", str(autoreg_val_samples),
        "--autoreg-synth-samples", str(autoreg_synth_samples),
    ]
    if not clean_real_aug:
        cmd.append("--legacy-real-aug")
    if finalize_ckpts:  # resume an interrupted run: only select, blend and export
        shutil.copytree(os.path.join("/vol", finalize_ckpts), "/tmp/homr_dombra_out/trainer_ckpts")
        cmd += ["--finalize-from-checkpoints", "--autoreg-only", autoreg_only]
        cmd += ["--baseline-cache", f"/vol/outputs/baseline_{os.path.splitext(os.path.basename(pack_rel_path))[0]}_{synth_limit}.json"]
    cmd += ["--real-oversample", str(real_oversample), "--gold-val-ratio", str(gold_val_ratio), "--synth-limit", str(synth_limit)]
    if init_from:
        cmd += ["--init-from", os.path.join("/vol", init_from)]
    if wise_base:
        cmd += ["--wise-base", os.path.join("/vol", wise_base)]
    if train_only:
        cmd.append("--train-only")
    try:
        subprocess.run(cmd, check=True)
    finally:
        # Keep the checkpoints: a lost connection must not cost the whole training again.
        for ck in glob.glob("/tmp/homr_dombra_out/trainer_ckpts/checkpoint-*") if not finalize_ckpts else []:
            dst = f"/vol/outputs/{version}_ckpts/{os.path.basename(ck)}"
            os.makedirs(dst, exist_ok=True)
            for fn in ("model.safetensors", "trainer_state.json"):
                if os.path.isfile(os.path.join(ck, fn)):
                    shutil.copy2(os.path.join(ck, fn), dst)
        vol.commit()
    if train_only:
        return {"bundleVolPath": "", "metrics": {"checkpoints": f"outputs/{version}_ckpts", "trainOnly": True}}

    for local_cp in glob.glob(os.path.join(ckpt_dir, "pytorch_model_617*.pth")):
        vol_cp = os.path.join("/vol/cache", os.path.basename(local_cp))
        if not os.path.isfile(vol_cp):
            shutil.copy2(local_cp, vol_cp)

    bundle_src = "/tmp/homr_dombra_out/homr_dombra_bundle.zip"
    metrics_src = "/tmp/homr_dombra_out/metrics.json"
    bundle_rel = f"outputs/homr_dombra_{version}_bundle.zip"
    metrics_rel = f"outputs/homr_dombra_{version}_metrics.json"
    shutil.copy2(bundle_src, os.path.join("/vol", bundle_rel))
    shutil.copy2(metrics_src, os.path.join("/vol", metrics_rel))
    ft_pth_src = "/tmp/homr_dombra_out/homr_dombra_finetuned.pth"
    if os.path.isfile(ft_pth_src):
        shutil.copy2(ft_pth_src, os.path.join("/vol", f"outputs/homr_dombra_{version}_finetuned.pth"))
    vol.commit()

    with open(metrics_src, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return {"bundleVolPath": bundle_rel, "metrics": metrics}


@app.function(image=bench_image, gpu="L4", cpu=4, timeout=3600, volumes={"/vol": vol})
def bench_world_remote(version: str, bundle_vol_path: str, only_model: bool = False) -> dict:
    vol.reload()
    shutil.rmtree("/tmp/model_weights", ignore_errors=True)
    os.makedirs("/tmp/model_weights", exist_ok=True)
    os.makedirs("/content", exist_ok=True)

    with zipfile.ZipFile(os.path.join("/vol", bundle_vol_path)) as zf:
        zf.extractall("/tmp/model_weights")

    out_json = f"/tmp/world_bench_{version}.json"
    cmd = [
        sys.executable, "-u", "/opt/tools/colab_world_benchmark.py",
        "--homr-root", "/opt/homr",
        "--bench-pack", "/opt/tools",
        "--weights-dir", "/tmp/model_weights",
        "--model-key", f"homr_dombra_{version}",
        "--only-world",
        "--v4-inference",
        *(["--skip-stock"] if only_model else ["--stock-ablation"]),
        "--out-json", out_json,
    ]
    subprocess.run(cmd, check=True)
    with open(out_json, "r", encoding="utf-8") as f:
        return json.load(f)


@app.function(image=bench_image, gpu="L4", timeout=1800, volumes={"/vol": vol})
def eval_locked_remote(versions: list[str], locked_zip_vol_path: str = "eval/locked_test_31.zip", fix_flags: list[str] | None = None, alone: bool = False) -> dict:
    """Run benchmarks/eval_staves.py on the 31 audited locked test staves on Modal L4 GPU (zero Mac CPU load)."""
    vol.reload()
    versions = list(dict.fromkeys([*([] if alone else ["mula"]), *(v.strip() for v in versions if v.strip())]))  # mula is the model to beat
    repo = "/tmp/eval_repo"
    shutil.rmtree(repo, ignore_errors=True)
    for sub in ("benchmarks", "omr_training", "omr_pipeline", "dombra_dataset", "omr_output/qosalqa_homr", "models"):
        os.makedirs(os.path.join(repo, sub), exist_ok=True)

    for fn in ("eval_staves.py", "gold_normalize.py", "metrics.py", "paired_bootstrap.py", "eval_split.json"):
        shutil.copy2(f"/opt/tools/{fn}", os.path.join(repo, "benchmarks", fn))
    for fn in ("run_homr_custom.py", "dataset_split.py", "homr_fixes.py", "staff_finder.py"):
        shutil.copy2(f"/opt/tools/{fn}", os.path.join(repo, "omr_training", fn))
    for fn in ("scan_restorer.py", "dombra_postprocess.py"):
        shutil.copy2(f"/opt/tools/{fn}", os.path.join(repo, "omr_pipeline", fn))
    shutil.copy2("/opt/tools/qosalqa_homr.musicxml", os.path.join(repo, "omr_output", "qosalqa_homr", "qosalqa_homr.musicxml"))

    with zipfile.ZipFile(os.path.join("/vol", locked_zip_vol_path)) as zf:
        zf.extractall(os.path.join(repo, "dombra_dataset"))

    os.makedirs("/vol/cache", exist_ok=True)
    v7_zip = "/vol/cache/homr_dombra_v7_bundle.zip"
    if not os.path.isfile(v7_zip):
        url = "https://github.com/Azamaperdeev05/homr-kazakh-dombra/releases/download/v7.0.0/homr_dombra_v7_bundle.zip"
        print(f"[eval-locked] Caching v7 weights from {url}...", flush=True)
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", v7_zip, url], check=True)
        vol.commit()

    flags = "--auto-restore,--constrained-decoding,--dombra-mode"
    fix_flags = fix_flags or []  # with fixes: only the versions with and without them, stock and v7 are known
    cmd = [sys.executable, "-u", os.path.join(repo, "benchmarks", "eval_staves.py")]
    if not fix_flags and not alone:
        cmd += ["--variant", f"stock_flags=stock:{flags}"]

    v7_dir = os.path.join(repo, "models", "homr_dombra_v7")
    os.makedirs(v7_dir, exist_ok=True)
    with zipfile.ZipFile(v7_zip) as zf:
        zf.extractall(v7_dir)
    if not fix_flags and not alone:
        cmd.extend(["--variant", f"v7_flags={v7_dir}:{flags}"])

    for v in versions:
        v = v.strip()
        if not v or v == "v7":
            continue
        vz = os.path.join("/vol", f"outputs/homr_dombra_{v}_bundle.zip")
        if not os.path.isfile(vz):
            raise FileNotFoundError(f"Bundle not found on Modal Volume: outputs/homr_dombra_{v}_bundle.zip")
        vdir = os.path.join(repo, "models", f"homr_dombra_{v}")
        os.makedirs(vdir, exist_ok=True)
        with zipfile.ZipFile(vz) as zf:
            zf.extractall(vdir)
        cmd.extend(["--variant", f"{v}_flags={vdir}:{flags}"])
        for i, extra in enumerate(fix_flags, 1):
            cmd.extend(["--variant", f"{v}_fix{i}={vdir}:{flags},{extra}"])

    out_json = "/tmp/staff_eval_locked_modal.json"
    cmd.extend(["--out", out_json])
    print(f"[eval-locked] Running on Modal L4 GPU: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=repo, check=True)

    with open(out_json, "r", encoding="utf-8") as f:
        report = json.load(f)

    boot_lines: list[str] = []
    for v in versions:
        v = v.strip()
        if not v or v == "v7":
            continue
        pairs = [(b, f"{v}_flags") for b in ("mula_flags", "v7_flags", "stock_flags") if b != f"{v}_flags" and not alone]
        if fix_flags:
            pairs = [(f"{v}_flags", f"{v}_fix{i}") for i in range(1, len(fix_flags) + 1)]
        for base, other in pairs:
            proc = subprocess.run(
                [sys.executable, os.path.join(repo, "benchmarks", "paired_bootstrap.py"), "--results", out_json, "--a", base, "--b", other],
                cwd=repo, capture_output=True, text=True, check=False,
            )
            if proc.stdout.strip():
                boot_lines.append(proc.stdout.strip())
    return {"report": report, "bootstrap": boot_lines}


@app.function(image=modal.Image.debian_slim(), timeout=300, volumes={"/vol": vol})
def split_vol_file_remote(vol_rel_path: str, chunk_mb: int = 8) -> dict:
    """Split a large file on the Modal Volume into SHA-256-verified chunks for resumable download."""
    import hashlib

    vol.reload()
    src = os.path.join("/vol", vol_rel_path)
    if not os.path.isfile(src):
        raise FileNotFoundError(f"Volume file not found: {vol_rel_path}")

    filename = os.path.basename(vol_rel_path)
    chunks_rel = f"outputs/_chunks/{filename}"
    chunks_abs = os.path.join("/vol", chunks_rel)
    shutil.rmtree(chunks_abs, ignore_errors=True)
    os.makedirs(chunks_abs, exist_ok=True)

    chunk_bytes = max(1, int(chunk_mb)) * 1024 * 1024
    full_h = hashlib.sha256()
    total_bytes = 0
    parts: list[dict] = []

    with open(src, "rb") as f:
        idx = 0
        while True:
            data = f.read(chunk_bytes)
            if not data:
                break
            part_name = f"part_{idx:03d}.bin"
            part_abs = os.path.join(chunks_abs, part_name)
            with open(part_abs, "wb") as pf:
                pf.write(data)
            part_sha = hashlib.sha256(data).hexdigest()
            full_h.update(data)
            total_bytes += len(data)
            parts.append({
                "volPath": f"{chunks_rel}/{part_name}",
                "name": part_name,
                "bytes": len(data),
                "sha256": part_sha,
            })
            idx += 1

    manifest = {
        "filename": filename,
        "volPath": vol_rel_path,
        "totalBytes": total_bytes,
        "sha256": full_h.hexdigest(),
        "chunkMb": int(chunk_mb),
        "parts": parts,
    }
    with open(os.path.join(chunks_abs, "manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    vol.commit()
    print(f"[split] {vol_rel_path} ({total_bytes} bytes) -> {len(parts)} chunks in {chunks_rel}", flush=True)
    return manifest


@app.local_entrypoint()
def main(
    mode: str = "mine",
    shards: int = 8,
    run_tag: str = "r4",
    max_pages: int = 250,
    max_books: int = 95,
    max_pages_per_kui: int = 3,
    max_kb: int = 1200,
    version: str = "v9",
    ns_oversample: int = 1,
    dynamic_oversample: int = 1,
    replay_grandstaff: int = 500,
    epochs: int = 3,
    lr: float = 5e-6,
    batch_size: int = 12,
    grad_accum: int = 2,
    ss_end_prob: float = 0.70,
    wise_ft_alphas: str = "0.3,0.5,0.7,0.85,1.0",
    wise_ft_tolerance: float = 0.0002,
    freeze_encoder_stages: int = 2,
    clean_real_aug: bool = True,
    select_by: str = "autoreg",
    autoreg_val_samples: int = 48,
    autoreg_synth_samples: int = 0,
    finalize_ckpts: str = "",
    autoreg_only: str = "",
    real_oversample: int = 6,
    gold_val_ratio: float = 0.25,
    init_from: str = "",
    wise_base: str = "",
    train_only: bool = False,
    synth_limit: int = 0,
    train_gpu: str = "A100-40GB",
    only_model: bool = False,
    fix_flags: str = "",
    corrected_gold: bool = False,
    eval_alone: bool = False,  # only the named versions: stock, v7 and mula are known already
    out_dir: str = "omr_training/noisy_student_real_r4",
    merge_with: str = "omr_training/noisy_student_real_r3",
    exclude_dir: str = "omr_training/noisy_student_real_r3",
    reuse_shards_vol_dir: str = "",
    pack_vol_path: str = "",
    vol_path: str = "",
    chunk_mb: int = 8,
    skip_download: bool = False,
    eval_versions: str = "",
    al_max_pdfs: int = 80,
    al_limit: int = 50,
    al_out_dir: str = "omr_review_app/active_learning",
) -> None:
    if mode == "mine":
        import mine_noisy_student as mns

        ex_dirs = [d for d in exclude_dir.split(",") if d] if exclude_dir else []
        merge_dirs = [d for d in merge_with.split(",") if d] if merge_with else []
        ex_ids = mns.collect_mined_kui_ids(ex_dirs)
        picks = mns.select_diverse_leak_free_kui_ids(
            max_books=max_books,
            max_pages_total=max_pages,
            exclude_ids=ex_ids,
            max_pages_per_kui=max_pages_per_kui,
            max_kb=max_kb,
        )
        print(
            f"[modal-mine] Excluded {len(ex_ids)} IDs; selected {len(picks)} kuis "
            f"({sum(x['p'] for x in picks)} pages, {len({x['c'] for x in picks})} books)",
            flush=True,
        )
        pdf_dir = os.path.join(PIPE_DIR, "repo_cache", "pdfs")
        missing_ids = []
        for it in picks:
            matches = sorted(glob.glob(os.path.join(pdf_dir, f"{it['id']:04d}_*.pdf")))
            if not (matches and os.path.getsize(matches[0]) > 1000):
                missing_ids.append(str(it["id"]))
        if missing_ids:
            print(f"[modal-mine] Fetching {len(missing_ids)} missing PDFs...", flush=True)
            subprocess.run(
                [sys.executable, os.path.join(PIPE_DIR, "fetch_from_repo.py"), "--workers", "4", "--skip-failed", "--ids", *missing_ids],
                check=True,
            )

        downloaded_picks: list[tuple[dict, str]] = []
        for it in picks:
            matches = sorted(glob.glob(os.path.join(pdf_dir, f"{it['id']:04d}_*.pdf")))
            if matches and os.path.getsize(matches[0]) > 1000:
                downloaded_picks.append((it, matches[0]))
        if not downloaded_picks:
            raise SystemExit("No PDFs available locally for mining.")

        n_shards = max(1, min(shards, len(downloaded_picks)))
        shard_blobs: list[list[tuple[str, bytes]]] = [[] for _ in range(n_shards)]
        shard_ids: list[list[int]] = [[] for _ in range(n_shards)]
        shard_pages: list[int] = [0] * n_shards
        # Greedy page-balanced bin-packing (largest PDFs first -> balanced L4 runtime across all shards)
        for it, pdf_p in sorted(downloaded_picks, key=lambda pair: (-pair[0]["p"], pair[0]["id"])):
            target = min(range(n_shards), key=lambda idx: (shard_pages[idx], len(shard_blobs[idx])))
            with open(pdf_p, "rb") as f:
                shard_blobs[target].append((f"k{it['id']:04d}.pdf", f.read()))
            shard_ids[target].append(int(it["id"]))
            shard_pages[target] += int(it["p"])

        print(
            f"[modal-mine] Dispatching {len(downloaded_picks)} PDFs across {n_shards} page-balanced "
            f"Modal L4 containers (pages/shard={shard_pages}, tag={run_tag})...",
            flush=True,
        )
        results = list(
            mine_shard_remote.map(
                range(n_shards),
                shard_blobs,
                [run_tag] * n_shards,
                return_exceptions=True,
            )
        )

        with tempfile.TemporaryDirectory(prefix="modal_mine_") as tmp:
            shard_dirs: list[str] = []
            failed_shards: list[tuple[int, str]] = []
            for idx, (res, ids_s) in enumerate(zip(results, shard_ids)):
                if not isinstance(res, str):
                    failed_shards.append((idx, str(res)))
                    print(f"[modal-mine] WARN shard {idx} failed: {res}", flush=True)
                    continue
                sdir = os.path.join(tmp, f"shard_{idx}")
                os.makedirs(sdir, exist_ok=True)
                zp = os.path.join(tmp, f"shard_{idx}.zip")
                zbytes = b"".join(vol.read_file(res))
                with open(zp, "wb") as f:
                    f.write(zbytes)
                with zipfile.ZipFile(zp) as zf:
                    zf.extractall(sdir)
                with open(os.path.join(sdir, "attempted_kui_ids.json"), "w", encoding="utf-8") as af:
                    json.dump(sorted(ids_s), af)
                shard_dirs.append(sdir)

            if len(shard_dirs) < (n_shards + 1) // 2:
                raise SystemExit(
                    f"Too many shards failed ({len(failed_shards)}/{n_shards}): {failed_shards}"
                )

            out_abs = out_dir if os.path.isabs(out_dir) else os.path.join(REPO_ROOT, out_dir)
            merge_abs = [d if os.path.isabs(d) else os.path.join(REPO_ROOT, d) for d in merge_dirs]
            merged_stats = mns.merge_mined_datasets([*merge_abs, *shard_dirs], out_abs)
            stats_copy = os.path.join(TRAIN_DIR, "mining_stats_r4.json")
            shutil.copy2(os.path.join(out_abs, "mining_stats.json"), stats_copy)
            print(
                f"[modal-mine] DONE ({len(shard_dirs)}/{n_shards} shards succeeded) -> {out_abs}",
                flush=True,
            )
            print(json.dumps(merged_stats, indent=2, ensure_ascii=False))
        return

    if mode == "train":
        import time

        if pack_vol_path:
            vol_pack_rel = pack_vol_path
            print(f"[modal-train] Reusing existing Volume pack: {vol_pack_rel}", flush=True)
        else:
            ns_abs = out_dir if os.path.isabs(out_dir) else os.path.join(REPO_ROOT, out_dir)
            pack_dir = os.path.join(TRAIN_DIR, f"build_pack_{version}")
            venv_bin = os.path.dirname(sys.executable)
            clean_path = os.pathsep.join(
                p for p in os.environ.get("PATH", "").split(os.pathsep) if os.path.abspath(p) != os.path.abspath(venv_bin)
            )
            gen_py = shutil.which("python3", path=clean_path) or sys.executable
            gen_cmd = [
                gen_py,
                os.path.join(TRAIN_DIR, "generate_synthetic_dombra.py"),
                "--out-dir", pack_dir,
                "--num-synthetic", "0",
                "--recombine-ratio", "0",
                "--noisy-student-dir", ns_abs,
            ]
            if reuse_shards_vol_dir:
                pack_zip = os.path.join(TRAIN_DIR, f"dombra_train_pack_{version}_delta.zip")
                print(f"[modal-train] Building real-only training pack (local leak check) -> {pack_dir}", flush=True)
                subprocess.run(gen_cmd, check=True)
                # Only include R3 samples (and non-shard metadata/textures/gold); R4 shard files are read on Volume!
                r3_ids: set[str] = set()
                r3_manifest = os.path.join(TRAIN_DIR, "noisy_student_real_r3", "manifest.jsonl")
                if os.path.isfile(r3_manifest):
                    with open(r3_manifest, "r", encoding="utf-8") as mf:
                        for line in mf:
                            if line.strip():
                                r3_ids.add(json.loads(line)["sampleId"])
                with zipfile.ZipFile(pack_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                    for root_d, _, files in os.walk(pack_dir):
                        for fn in sorted(files):
                            fp = os.path.join(root_d, fn)
                            rel = os.path.relpath(fp, pack_dir)
                            if rel.startswith("noisy_student/"):
                                sid = os.path.splitext(os.path.basename(rel))[0]
                                if sid not in r3_ids:
                                    continue
                            zf.write(fp, rel)
                print(f"[modal-train] Delta pack ready: {pack_zip} ({os.path.getsize(pack_zip)/(1024*1024):.1f} MB)", flush=True)
            else:
                pack_zip = os.path.join(TRAIN_DIR, f"dombra_train_pack_{version}.zip")
                gen_cmd.extend(["--zip", pack_zip])
                print(f"[modal-train] Building real-only training pack -> {pack_zip}", flush=True)
                subprocess.run(gen_cmd, check=True)

            vol_pack_rel = f"packs/{os.path.basename(pack_zip)}"
            print(f"[modal-train] Uploading pack ({os.path.getsize(pack_zip)/(1024*1024):.1f} MB) to Modal Volume...", flush=True)
            with vol.batch_upload(force=True) as batch:
                batch.put_file(pack_zip, vol_pack_rel)

        print(f"[modal-train] Launching {train_gpu} for homr_dombra_{version}...", flush=True)
        res = train_remote.with_options(gpu=train_gpu, cpu=8 if train_only else 3).remote(
            version=version,
            pack_rel_path=vol_pack_rel,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            grad_accum=grad_accum,
            ns_oversample=ns_oversample,
            dynamic_oversample=dynamic_oversample,
            replay_grandstaff=replay_grandstaff,
            ss_end_prob=ss_end_prob,
            wise_ft_alphas=wise_ft_alphas,
            wise_ft_tolerance=wise_ft_tolerance,
            freeze_encoder_stages=freeze_encoder_stages,
            clean_real_aug=clean_real_aug,
            select_by=select_by,
            autoreg_val_samples=autoreg_val_samples,
            autoreg_synth_samples=autoreg_synth_samples,
            reuse_shards_vol_dir=reuse_shards_vol_dir,
            finalize_ckpts=finalize_ckpts,
            autoreg_only=autoreg_only,
            real_oversample=real_oversample,
            gold_val_ratio=gold_val_ratio,
            init_from=init_from,
            wise_base=wise_base,
            train_only=train_only,
            synth_limit=synth_limit,
        )
        if train_only:
            print(f"[modal-train] DONE, checkpoints on Volume: {res['metrics']['checkpoints']}", flush=True)
            return

        out_model_dir = os.path.join(MODELS_DIR, f"homr_dombra_{version}")
        os.makedirs(out_model_dir, exist_ok=True)
        with open(os.path.join(out_model_dir, "metrics.json"), "w", encoding="utf-8") as mf:
            json.dump(res["metrics"], mf, ensure_ascii=False, indent=2)
        if skip_download:
            print(
                f"[modal-train] DONE on Modal! Bundle kept on Volume at {res['bundleVolPath']} "
                f"(metrics saved -> {out_model_dir}/metrics.json; --skip-download set)",
                flush=True,
            )
        else:
            _download_vol_file_chunked(res["bundleVolPath"], out_model_dir, chunk_mb=chunk_mb)
            print(f"[modal-train] DONE! Extracted into {out_model_dir}", flush=True)
        print(json.dumps(res["metrics"], indent=2, ensure_ascii=False))
        return

    if mode == "eval-locked":
        import dataset_split

        locked_pieces = dataset_split.locked_test_piece_ids()
        gold_dir = os.path.join(REPO_ROOT, "dombra_dataset")
        manifest_p = os.path.join(gold_dir, "manifest.jsonl")
        with tempfile.TemporaryDirectory(prefix="locked_pack_") as tmp:
            lz = os.path.join(tmp, "locked_test_31.zip")
            with zipfile.ZipFile(lz, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(manifest_p, "manifest.jsonl")
                n_staves = 0
                with open(manifest_p, "r", encoding="utf-8") as mf:
                    for line in mf:
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        if rec.get("pieceId") not in locked_pieces:
                            continue
                        for rk in ("imageRelPath", "musicxmlRelPath"):
                            fp = os.path.join(gold_dir, rec[rk])
                            better = os.path.join(BENCH_DIR, "gold_corrected", os.path.basename(rec[rk]))
                            if corrected_gold and rk == "musicxmlRelPath" and os.path.isfile(better):
                                fp = better  # see benchmarks/gold_corrections.py
                            if os.path.isfile(fp):
                                zf.write(fp, rec[rk])
                        n_staves += 1
            vol_eval_rel = f"eval/locked_test_31{'_corrected' if corrected_gold else ''}.zip"
            print(
                f"[modal-eval] Uploading {n_staves} audited locked staves ({os.path.getsize(lz)/(1024*1024):.2f} MB) -> {vol_eval_rel}...",
                flush=True,
            )
            with vol.batch_upload(force=True) as batch:
                batch.put_file(lz, vol_eval_rel)

        vers = [v.strip() for v in (eval_versions or version).split(",") if v.strip()]
        print(f"[modal-eval] Evaluating {vers} vs stock, v7 & mula on Modal L4 GPU (0% Mac CPU load)...", flush=True)
        out = eval_locked_remote.remote(vers, vol_eval_rel, [f for f in fix_flags.split(";") if f], eval_alone)
        out_p = os.path.join(BENCH_DIR, "results", f"staff_eval_locked_{vers[-1]}{'_fix' if fix_flags else ''}{'_corrected_gold' if corrected_gold else ''}.json")
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(out["report"], f, ensure_ascii=False, indent=2)
        print(f"[modal-eval] DONE -> {out_p}", flush=True)
        suite = out["report"]["benchmarks"]["locked_test_staves"]
        for k, v in suite.items():
            if isinstance(v, dict) and "summary" in v:
                print(f"  {k:14s}: {v['summary']} ({v.get('runtimeSec')}s)")
        for bl in out.get("bootstrap", []):
            print("  BOOT:", bl)
        return

    if mode == "bench-world":
        print(f"[modal-bench] Running classical world suites for homr_dombra_{version} on Modal L4...", flush=True)
        bench_res = bench_world_remote.remote(version, f"outputs/homr_dombra_{version}_bundle.zip", only_model)
        out_p = os.path.join(BENCH_DIR, "results", f"world_benchmark_{version}.json")
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(bench_res, f, ensure_ascii=False, indent=2)
        print(f"[modal-bench] DONE -> {out_p}", flush=True)
        for suite_name, suite_data in bench_res.get("benchmarks", {}).items():
            print(f"  {suite_name}:")
            for k, v in suite_data.items():
                if isinstance(v, dict) and "summary" in v:
                    print(f"    {k}: {v['summary']}")
        return

    if mode == "mine-al":
        import collections
        import re
        from datetime import datetime
        import active_learning as al
        import dataset_split

        split_cfg = dataset_split.load_split_config()
        cat_path = os.path.join(PIPE_DIR, "repo_cache", "data.json")
        with open(cat_path, "r", encoding="utf-8") as cf:
            cat = json.load(cf)
        by_id = {int(it["id"]): it for it in cat.get("items", [])}

        # Boost kuis already flagged in r4 active_learning_queue.json so hard staves come first
        flagged_ids: set[int] = set()
        al_q_r4 = os.path.join(TRAIN_DIR, "noisy_student_real_r4", "active_learning_queue.json")
        if os.path.isfile(al_q_r4):
            with open(al_q_r4, "r", encoding="utf-8") as qf:
                for it in json.load(qf).get("topUncertainSystems", []):
                    m = re.search(r"k(\d+)", str(it.get("page", "")))
                    if m:
                        flagged_ids.add(int(m.group(1)))

        pdf_dir = os.path.join(PIPE_DIR, "repo_cache", "pdfs")
        by_col: dict[str, list[tuple[int, dict, str]]] = collections.defaultdict(list)
        col_order: list[str] = []
        for pdf_p in sorted(glob.glob(os.path.join(pdf_dir, "*.pdf"))):
            if os.path.getsize(pdf_p) <= 1000:
                continue
            m = re.search(r"(\d+)", os.path.basename(pdf_p))
            if not m:
                continue
            kid = int(m.group(1))
            it = by_id.get(kid, {"id": kid, "t": os.path.basename(pdf_p), "c": "unknown", "p": 2, "a": ""})
            if dataset_split.title_matches_test_piece(it.get("t", ""), split_cfg, include_mining_excludes=True):
                continue
            col = it.get("c", "unknown")
            if col not in by_col:
                col_order.append(col)
            by_col[col].append((kid, it, pdf_p))

        # Within each book, put previously flagged hard kuis first, then concise 1-3 page kuis
        for col in col_order:
            by_col[col].sort(key=lambda tup: (tup[0] not in flagged_ids, tup[1].get("p", 2), tup[0]))

        picked: list[tuple[int, dict, str]] = []
        offsets = {c: 0 for c in col_order}
        while len(picked) < al_max_pdfs:
            progressed = False
            for col in col_order:
                idx = offsets[col]
                if idx < len(by_col[col]):
                    picked.append(by_col[col][idx])
                    offsets[col] = idx + 1
                    progressed = True
                    if len(picked) >= al_max_pdfs:
                        break
            if not progressed:
                break

        if not picked:
            raise SystemExit("No leak-free cached PDFs found in omr_pipeline/repo_cache/pdfs/")

        n_shards = max(1, min(shards, len(picked)))
        shard_blobs: list[list[tuple[str, bytes]]] = [[] for _ in range(n_shards)]
        shard_pages: list[int] = [0] * n_shards
        meta_by_kui: dict[str, dict] = {}
        for kid, it, pdf_p in sorted(picked, key=lambda tup: (-int(tup[1].get("p", 2)), tup[0])):
            target = min(range(n_shards), key=lambda i: (shard_pages[i], len(shard_blobs[i])))
            kkey = f"k{kid:04d}"
            with open(pdf_p, "rb") as f:
                shard_blobs[target].append((f"{kkey}.pdf", f.read()))
            shard_pages[target] += int(it.get("p", 2))
            meta_by_kui[kkey] = {
                "title": it.get("t", kkey),
                "composer": it.get("a", ""),
                "collection": it.get("c", ""),
                "pages": int(it.get("p", 0)),
            }

        print(
            f"[modal-al] Dispatching {len(picked)} leak-free PDFs across {n_shards} Modal L4 GPUs "
            f"(pages/shard={shard_pages}, books={len({it.get('c') for _, it, _ in picked})}, 0% Mac CPU)...",
            flush=True,
        )
        per_shard_cap = max(25, (al_limit * 2) // n_shards + 10)
        results = list(
            mine_al_shard_remote.map(
                range(n_shards),
                shard_blobs,
                [meta_by_kui] * n_shards,
                [run_tag] * n_shards,
                [per_shard_cap] * n_shards,
                return_exceptions=True,
            )
        )

        # Leak check every candidate against locked test gold XMLs
        gold_dir = os.path.join(REPO_ROOT, "dombra_dataset")
        test_ids = dataset_split.locked_test_piece_ids(split_cfg)
        locked_xmls: list[str] = []
        gm = os.path.join(gold_dir, "manifest.jsonl")
        if os.path.isfile(gm):
            with open(gm, "r", encoding="utf-8") as mf:
                for line in mf:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("pieceId") in test_ids:
                        xp = os.path.join(gold_dir, rec.get("musicxmlRelPath", ""))
                        if os.path.isfile(xp):
                            locked_xmls.append(xp)
        leak_detector = dataset_split.LeakDetector(locked_xmls) if locked_xmls else None

        all_cands: list[tuple[dict, str]] = []
        agg_stats: collections.Counter = collections.Counter()
        with tempfile.TemporaryDirectory(prefix="al_merge_") as tmp:
            for idx, res in enumerate(results):
                if not isinstance(res, dict) or "zipBytes" not in res:
                    print(f"[modal-al] WARN shard {idx} failed: {res}", flush=True)
                    continue
                for k, v in (res.get("stats") or {}).items():
                    if isinstance(v, int):
                        agg_stats[k] += v
                sdir = os.path.join(tmp, f"shard_{idx}")
                os.makedirs(sdir, exist_ok=True)
                zp = os.path.join(tmp, f"shard_{idx}.zip")
                with open(zp, "wb") as f:
                    f.write(res["zipBytes"])
                with zipfile.ZipFile(zp) as zf:
                    zf.extractall(sdir)
                cp = os.path.join(sdir, "candidates.json")
                if not os.path.isfile(cp):
                    continue
                with open(cp, "r", encoding="utf-8") as cf:
                    shard_items = json.load(cf).get("items", [])
                for it in shard_items:
                    if dataset_split.title_matches_test_piece(it.get("title", ""), split_cfg, include_mining_excludes=True):
                        agg_stats["rejectedLeak"] += 1
                        continue
                    v7_xp = os.path.join(sdir, it["v7XmlRelPath"])
                    st_xp = os.path.join(sdir, it["stockXmlRelPath"])
                    if leak_detector is not None and (
                        (os.path.isfile(v7_xp) and leak_detector.check(v7_xp) is not None)
                        or (os.path.isfile(st_xp) and leak_detector.check(st_xp) is not None)
                    ):
                        agg_stats["rejectedLeak"] += 1
                        continue
                    all_cands.append((it, sdir))

            if not all_cands:
                raise SystemExit("No valid Active Learning disagreement candidates were produced.")

            dir_by_sid = {it["sampleId"]: sdir for it, sdir in all_cands}
            selected = al.select_diverse_al_batch(
                [it for it, _ in all_cands],
                limit=al_limit,
                max_per_kui=2,
            )

            out_abs = al_out_dir if os.path.isabs(al_out_dir) else os.path.join(REPO_ROOT, al_out_dir)
            os.makedirs(os.path.join(out_abs, "img"), exist_ok=True)
            os.makedirs(os.path.join(out_abs, "xml"), exist_ok=True)

            # Preserve any previously saved verdicts if queue.json already exists
            prev_verdicts: dict[str, dict] = {}
            q_path = os.path.join(out_abs, "queue.json")
            if os.path.isfile(q_path):
                try:
                    with open(q_path, "r", encoding="utf-8") as pf:
                        for old in json.load(pf).get("items", []):
                            if old.get("verdict") or old.get("barChoices") or old.get("comment"):
                                prev_verdicts[old["sampleId"]] = old
                except Exception:
                    pass

            for it in selected:
                sid = it["sampleId"]
                sdir = dir_by_sid[sid]
                for rk in ("scanRelPath", "v7ImgRelPath", "stockImgRelPath", "v7XmlRelPath", "stockXmlRelPath"):
                    src = os.path.join(sdir, it[rk])
                    dst = os.path.join(out_abs, it[rk])
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst)
                if sid in prev_verdicts:
                    it["verdict"] = prev_verdicts[sid].get("verdict", "")
                    it["barChoices"] = prev_verdicts[sid].get("barChoices", {})
                    it["comment"] = prev_verdicts[sid].get("comment", "")

            cat_counts = collections.Counter(c for it in selected for c in (it.get("categories") or []))
            queue_doc = {
                "createdAt": datetime.now().isoformat(timespec="seconds"),
                "updatedAt": datetime.now().isoformat(timespec="seconds"),
                "runTag": run_tag,
                "teachers": ["v7", "stock"],
                "pdfsScanned": len(picked),
                "miningStats": dict(agg_stats),
                "categoryCounts": dict(cat_counts),
                "items": selected,
            }
            tmp_q = q_path + ".tmp"
            with open(tmp_q, "w", encoding="utf-8") as qf:
                json.dump(queue_doc, qf, ensure_ascii=False, indent=2)
                qf.write("\n")
            os.replace(tmp_q, q_path)

            print(
                f"[modal-al] DONE -> {q_path} ({len(selected)} staves across "
                f"{len({it['kuiId'] for it in selected})} kuis, 0 leaks)",
                flush=True,
            )
            print("  categoryCounts:", dict(cat_counts))
            print("  miningStats   :", dict(agg_stats))
        return

    if mode == "download":
        if not vol_path:
            raise SystemExit("--vol-path is required for --mode download")
        dst_dir = out_dir if os.path.isabs(out_dir) else os.path.join(REPO_ROOT, out_dir)
        _download_vol_file_chunked(vol_path, dst_dir, chunk_mb=chunk_mb)
        return

    raise SystemExit(f"Unknown mode: {mode!r} (expected mine, mine-al, train, eval-locked, bench-world, or download)")


def _download_vol_file_chunked(vol_rel_path: str, dst_dir: str, chunk_mb: int = 8) -> str:
    """Resumable SHA-256-verified chunked download from Modal Volume (immune to large-stream CDN resets)."""
    import hashlib
    import time

    def _sha256_file(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for blk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(blk)
        return h.hexdigest()

    print(f"[modal-dl] Splitting {vol_rel_path} into {chunk_mb} MiB chunks on Modal Volume...", flush=True)
    manifest = split_vol_file_remote.remote(vol_rel_path, chunk_mb=chunk_mb)
    os.makedirs(dst_dir, exist_ok=True)
    chunks_local = os.path.join(dst_dir, "_chunks")
    os.makedirs(chunks_local, exist_ok=True)

    modal_bin = shutil.which("modal")
    base_cmd = (
        [modal_bin, "volume", "get", "--force", "homr-kazakh-dombra-vol"]
        if modal_bin
        else [sys.executable, "-m", "modal", "volume", "get", "--force", "homr-kazakh-dombra-vol"]
    )

    parts = manifest["parts"]
    local_parts: list[str] = []
    for i, part in enumerate(parts):
        part_local = os.path.join(chunks_local, part["name"])
        if (
            os.path.isfile(part_local)
            and os.path.getsize(part_local) == part["bytes"]
            and _sha256_file(part_local) == part["sha256"]
        ):
            print(f"[modal-dl] [{i+1}/{len(parts)}] {part['name']} already verified locally, skipping", flush=True)
            local_parts.append(part_local)
            continue

        tmp_p = part_local + ".dl"
        get_cmd = [*base_cmd, part["volPath"], tmp_p]
        for attempt in range(1, 6):
            if os.path.exists(tmp_p):
                os.remove(tmp_p)
            try:
                proc = subprocess.run(get_cmd, check=False, timeout=90)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                rc = -1
                print(f"[modal-dl] [{i+1}/{len(parts)}] attempt {attempt}/5 timed out after 90s", flush=True)
            if (
                rc == 0
                and os.path.isfile(tmp_p)
                and os.path.getsize(tmp_p) == part["bytes"]
                and _sha256_file(tmp_p) == part["sha256"]
            ):
                os.replace(tmp_p, part_local)
                print(f"[modal-dl] [{i+1}/{len(parts)}] {part['name']} OK ({part['bytes']} bytes)", flush=True)
                break
            print(f"[modal-dl] [{i+1}/{len(parts)}] attempt {attempt}/5 failed (rc={rc}), retrying...", flush=True)
            time.sleep(3 * attempt)
        else:
            raise RuntimeError(f"Failed to download verified chunk {part['volPath']} after 5 attempts")
        local_parts.append(part_local)

    final_path = os.path.join(dst_dir, manifest["filename"])
    tmp_final = final_path + ".dl"
    with open(tmp_final, "wb") as out_f:
        for lp in local_parts:
            with open(lp, "rb") as pf:
                shutil.copyfileobj(pf, out_f)
    got_size = os.path.getsize(tmp_final)
    got_sha = _sha256_file(tmp_final)
    if got_size != manifest["totalBytes"] or got_sha != manifest["sha256"]:
        raise RuntimeError(
            f"Reassembled file mismatch: size={got_size}/{manifest['totalBytes']} sha={got_sha}/{manifest['sha256']}"
        )
    if final_path.lower().endswith(".zip"):
        with zipfile.ZipFile(tmp_final) as zf:
            bad = zf.testzip()
            if bad is not None:
                raise RuntimeError(f"Corrupt zip entry after reassembly: {bad}")
    os.replace(tmp_final, final_path)
    if final_path.lower().endswith(".zip"):
        with zipfile.ZipFile(final_path) as zf:
            zf.extractall(dst_dir)
    shutil.rmtree(chunks_local, ignore_errors=True)
    print(f"[modal-dl] DONE! Verified & saved -> {final_path} ({got_size} bytes, sha256={got_sha[:12]}...)", flush=True)
    return final_path
