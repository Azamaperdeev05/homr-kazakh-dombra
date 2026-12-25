#!/usr/bin/env python3
"""
One-command local orchestrator for Kazakh Dombra `homr` Fine-Tuning (v3 Turbo):
  1. Generates Kazakh Dombra synthetic + real gold training pack locally
     (`generate_synthetic_dombra.py`, supporting `--dynamic` on-the-fly degradation + real book textures).
  2. Provisions Colab Tesla T4 GPU session (`homr-train`).
  3. Installs `liebharc/homr` training environment on Colab, downloads `pytorch_model_617`,
     streams leak-free `PRAIG/grandstaff` classical replay buffer, runs Before/After eval +
     T4 FP16 Turbo fine-tuning + Scheduled Sampling + Top-3 Model Soup + verified ONNX FP16 export.
  4. Downloads fine-tuned ONNX model bundle + `metrics.json` into `models/homr_dombra_<version>/`.
  5. ALWAYS terminates Colab T4 session (`colab stop`, Zero Idle Burn).

Usage:
  python3 omr_training/run_finetune_colab.py --synthetic 3000 --epochs 6 --batch-size 12 --dynamic --replay-grandstaff 450 --version v3
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(REPO_ROOT, "models")
sys.path.insert(0, TRAIN_DIR)
from colab_utils import colab_upload_robust  # noqa: E402
from homr_pin import HOMR_GIT_TAG, HOMR_GIT_URL, git_clone_cmd  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune homr (pytorch_model_617) for Kazakh Dombra on Colab T4")
    parser.add_argument("--synthetic", type=int, default=3000, help="Number of synthetic Kazakh dombra staves")
    parser.add_argument("--epochs", type=int, default=4, help="Fine-tuning epochs")
    parser.add_argument("--lr", type=float, default=5e-6, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=8, help="Per-device batch size on T4 (8 fits safely in 15 GB VRAM)")
    parser.add_argument("--grad-accum", type=int, default=3, help="Gradient accumulation steps (8x3=24 effective batch)")
    parser.add_argument("--replay-grandstaff", type=int, default=450, help="Leak-free classical GrandStaff replay samples")
    parser.add_argument("--ss-end-prob", type=float, default=0.75, help="Scheduled sampling end probability")
    parser.add_argument("--noisy-student-dir", default=None, help="Directory of mined leak-free Noisy-Student real Kazakh staves")
    parser.add_argument("--ns-oversample", type=int, default=1, help="Oversample multiplier for mined real Noisy-Student staves")
    parser.add_argument("--real-oversample", type=int, default=6, help="Oversample multiplier for human-checked real_gold staves")
    parser.add_argument("--dynamic-oversample", type=int, default=1, help="Extra oversample for staves with dynamics tokens")
    parser.add_argument("--gold-val-ratio", type=float, default=0.25, help="Share of real_gold kept for validation (0=all train)")
    parser.add_argument("--freeze-encoder-stages", type=int, default=2, help="Freeze ConvNeXt stem + first N stages (0 disables)")
    parser.add_argument("--select-by", choices=("autoreg", "token_acc"), default="autoreg", help="Checkpoint selection metric")
    parser.add_argument("--autoreg-val-samples", type=int, default=48, help="Real val staves scored with free-running generate()")
    parser.add_argument("--autoreg-synth-samples", type=int, default=24, help="Damaged synthetic val staves scored with generate()")
    parser.add_argument("--pack-zip", default="", help="Use an explicit pre-built training pack zip (e.g. dombra_train_pack_v17.zip)")
    parser.add_argument("--mine-hard", action="store_true", help="Before training on Colab T4, run current models/mula ONNX on synthetic staves to target its exact errors")
    parser.add_argument("--mine-hard-samples", type=int, default=900, help="How many synthetic staves to score during --mine-hard")
    parser.add_argument("--hard-oversample", type=int, default=2, help="Oversample multiplier for top hardest synthetic staves")
    parser.add_argument("--train-only", action="store_true", help="Stop after training checkpoints; finalize later")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic on-the-fly PDF-twin degradation + real book textures")
    parser.add_argument("--version", default="v17", help="Model output version tag (e.g. v17)")
    parser.add_argument("--session", default="homr-train", help="Colab session name")
    parser.add_argument("--seed", type=int, default=1717)
    parser.add_argument("--reuse-pack", action="store_true", help="Reuse existing dombra_train_pack_<version>.zip if present")
    parser.add_argument("--local-mps", action="store_true", help="Train locally on Apple Silicon Metal GPU (MPS) instead of Colab")
    parser.add_argument("--local-venv", default=None, help="Path to local Python venv when using --local-mps")
    parser.add_argument("--local-homr-root", default=None, help="Path to local liebharc/homr clone when using --local-mps")
    parser.add_argument("--timeout", type=int, default=7200, help="Colab exec timeout in seconds")
    parser.add_argument("--keep-colab", action="store_true", help="Keep Colab session alive after run")
    parser.add_argument("--reuse-session", action="store_true", help="Use an existing Colab session (skip `colab new`; keeps the installed venv)")
    parser.add_argument("--recombine-ratio", type=float, default=0.25, help="Share of synthetic systems built from real measures (0 = templates only)")
    parser.add_argument("--curriculum", action="store_true", help="Synthetic difficulty levels 1-3, unlocked one per epoch")
    parser.add_argument("--wise-ft-alphas", default="0.4,0.6,0.8,1.0", help="WiSE-FT alphas ('' disables)")
    parser.add_argument(
        "--finalize-existing", action="store_true",
        help="Recover a run whose training finished on the VM: keep the pack and checkpoints there, run soup/WiSE-FT/export only",
    )
    parser.add_argument("--grpo-steps", type=int, default=0, help="Run Stage-2 Musical-Reward GRPO RL for N steps after SFT (0 disables)")
    parser.add_argument("--grpo-pdfs-zip", default="", help="Zip of leak-free hard real Kazakh PDFs for Stage-2 GRPO")
    parser.add_argument("--grpo-lr", type=float, default=2.5e-6, help="GRPO learning rate")
    parser.add_argument("--grpo-beta-kl", type=float, default=0.04, help="GRPO Schulman KL weight")
    args = parser.parse_args()

    pack_dir = os.path.join(TRAIN_DIR, f"build_pack_{args.version}")
    pack_zip = os.path.abspath(args.pack_zip) if args.pack_zip else os.path.join(TRAIN_DIR, f"dombra_train_pack_{args.version}.zip")

    if args.finalize_existing:
        args.reuse_session = True
        print("=== [1/4] Finalize mode: using the pack and checkpoints already on the VM ===", flush=True)
    elif (args.pack_zip or args.reuse_pack) and os.path.isfile(pack_zip):
        print(f"=== [1/4] Using existing training pack: {pack_zip} ({os.path.getsize(pack_zip)//1024} KB) ===", flush=True)
    else:
        print(
            f"=== [1/4] Generating Kazakh Dombra dataset ({args.synthetic} synthetic + real gold, dynamic={args.dynamic}) ===",
            flush=True,
        )
        gen_cmd = [
            sys.executable,
            os.path.join(TRAIN_DIR, "generate_synthetic_dombra.py"),
            "--out-dir", pack_dir,
            "--num-synthetic", str(args.synthetic),
            "--seed", str(args.seed),
            "--zip", pack_zip,
        ]
        if args.dynamic:
            gen_cmd.append("--dynamic")
        if args.noisy_student_dir:
            gen_cmd.extend(["--noisy-student-dir", os.path.abspath(args.noisy_student_dir)])
        gen_cmd.extend(["--recombine-ratio", str(args.recombine_ratio)])
        if args.curriculum:
            gen_cmd.append("--curriculum")
        subprocess.run(gen_cmd, check=True)

    if args.local_mps:
        out_model_dir = os.path.join(MODELS_DIR, f"homr_dombra_{args.version}")
        os.makedirs(out_model_dir, exist_ok=True)
        local_py = os.path.join(args.local_venv, "bin", "python") if args.local_venv else sys.executable
        homr_root = os.path.abspath(args.local_homr_root) if args.local_homr_root else os.path.join(TRAIN_DIR, "_homr_src")
        if not os.path.isdir(os.path.join(homr_root, ".git")):
            subprocess.run(git_clone_cmd(homr_root), check=True)
        if not os.path.isfile(os.path.join(pack_dir, "pack_manifest.json")):
            os.makedirs(pack_dir, exist_ok=True)
            with zipfile.ZipFile(pack_zip) as zf:
                zf.extractall(pack_dir)
        print(f"\n=== [2/2] Running fine-tuning + ONNX export locally on Apple Silicon MPS -> {out_model_dir} ===", flush=True)
        cmd = [
            local_py, "-u", os.path.join(TRAIN_DIR, "colab_finetune_worker.py"),
            "--homr-root", homr_root,
            "--pack-dir", pack_dir,
            "--out-dir", out_model_dir,
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
            "--batch-size", str(args.batch_size),
            "--grad-accum", str(args.grad_accum),
            "--replay-grandstaff", str(args.replay_grandstaff),
            "--ns-oversample", str(args.ns_oversample),
            "--ss-end-prob", str(args.ss_end_prob),
            "--wise-ft-alphas", args.wise_ft_alphas,
            "--mps-bf16",
        ]
        if args.finalize_existing:
            cmd.append("--finalize-from-checkpoints")
        subprocess.run(cmd, check=True)
        bundle_src = os.path.join(out_model_dir, "homr_dombra_bundle.zip")
        bundle_dst = os.path.join(out_model_dir, f"homr_dombra_{args.version}_bundle.zip")
        if os.path.isfile(bundle_src):
            os.replace(bundle_src, bundle_dst)
        return

    if args.reuse_session:
        print(f"\n=== [2/4] Reusing Colab session '{args.session}' ===", flush=True)
    else:
        print(f"\n=== [2/4] Provisioning Colab T4 session '{args.session}' ===", flush=True)
        subprocess.run(["colab", "new", "-s", args.session, "--gpu", "T4"], check=True)

    worker_local = os.path.join(TRAIN_DIR, "colab_finetune_worker.py")
    launcher_local = os.path.join(TRAIN_DIR, "_colab_launch_tmp.py")
    with open(launcher_local, "w", encoding="utf-8") as f:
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
            + (
                "for stale in ('/content/homr_dombra_bundle.zip', '/content/TRAIN_EXIT_CODE.txt', '/content/train.log'):\n"
                "    if os.path.exists(stale): os.remove(stale)\n"
                if args.finalize_existing else
                "shutil.rmtree('/content/dombra_pack', ignore_errors=True)\n"
                "shutil.rmtree('/content/homr_dombra_out', ignore_errors=True)\n"
                "for stale in ('/content/homr_dombra_bundle.zip', '/content/TRAIN_EXIT_CODE.txt', '/content/train.log'):\n"
                "    if os.path.exists(stale): os.remove(stale)\n"
                "os.makedirs('/content/dombra_pack', exist_ok=True)\n"
                "with zipfile.ZipFile('/content/dombra_train_pack.zip') as zf:\n"
                "    zf.extractall('/content/dombra_pack')\n"
            )
            + 
            "if not os.path.isdir('/content/homr'):\n"
            f"    run_stream(['git', 'clone', '--depth', '1', '--branch', '{HOMR_GIT_TAG}', '{HOMR_GIT_URL}', '/content/homr'])\n"
            "uv = shutil.which('uv') or '/usr/local/bin/uv'\n"
            "if not os.path.isfile(uv):\n"
            "    run_stream([sys.executable, '-m', 'pip', 'install', '-q', 'uv'])\n"
            "    uv = shutil.which('uv') or '/usr/local/bin/uv'\n"
            "venv = '/content/homr_venv'\n"
            "py_bin = os.path.join(venv, 'bin', 'python')\n"
            "if not os.path.isfile(py_bin):\n"
            "    print('[setup] Creating Python 3.12 training venv on Colab...', flush=True)\n"
            "    run_stream([uv, 'venv', '--python', '3.12', venv])\n"
            "    pkgs_core = [\n"
            "        'torch==2.15.0', 'torchvision', 'timm', 'transformers>=4.53.2,<5', 'accelerate', 'safetensors',\n"
            "        'pytorch-lightning>=2.6.1,<3', 'x-transformers>=2.16.1,<2.31.19', 'segmentation-models-pytorch>=0.5.0,<0.7',\n"
            "        'albumentations>=2.0.8,<3', 'augraphy>=8.2.6,<9', 'opencv-python-headless',\n"
            "        'pillow', 'numpy', 'scipy', 'shapely', 'pypdfium2', 'rapidocr', 'pydantic',\n"
            "        'requests', 'typing_extensions', 'onnx>=1.20.1,<2', 'onnxconverter-common>=1.16.0,<2',\n"
            "        'onnxscript>=0.6.2,<0.8', 'onnxruntime-gpu[cuda,cudnn]>=1.24.1,<2', 'editdistance', 'music21', 'tqdm', 'einops',\n"
            "    ]\n"
            "    run_stream([uv, 'pip', 'install', '--python', py_bin, *pkgs_core])\n"
            "    run_stream([uv, 'pip', 'install', '--python', py_bin, 'datasets>=2.18,<4', 'huggingface-hub>=0.34.0,<1.0'])\n"
            + (
                "if not os.path.isdir('/content/mula_weights') or not any(f.endswith('.onnx') for f in os.listdir('/content/mula_weights')):\n"
                "    os.makedirs('/content/mula_weights', exist_ok=True)\n"
                "    run_stream(['curl', '-fL', '--retry', '3', '-o', '/content/mula_weights.zip', 'https://github.com/Azamaperdeev05/mula/releases/latest/download/mula.zip'])\n"
                "    with zipfile.ZipFile('/content/mula_weights.zip') as mzf:\n"
                "        mzf.extractall('/content/mula_weights')\n"
                "    os.remove('/content/mula_weights.zip')\n"
                if args.mine_hard and not args.finalize_existing else ""
            )
            + "mine_cmd = [\n"
            "    py_bin, '-u', '/content/mine_hard_synthetic_colab.py',\n"
            "    '--pack-dir', '/content/dombra_pack',\n"
            "    '--weights-dir', '/content/mula_weights',\n"
            "    '--homr-root', '/content/homr',\n"
            "    '--out-json', '/content/hard_mining_report.json',\n"
            f"    '--max-samples', '{args.mine_hard_samples}',\n"
            "]\n"
            "cmd = [\n"
            "    py_bin, '-u', '/content/colab_finetune_worker.py',\n"
            "    '--homr-root', '/content/homr',\n"
            "    '--pack-dir', '/content/dombra_pack',\n"
            "    '--out-dir', '/content/homr_dombra_out',\n"
            f"    '--epochs', '{args.epochs}',\n"
            f"    '--lr', '{args.lr}',\n"
            f"    '--batch-size', '{args.batch_size}',\n"
            f"    '--grad-accum', '{args.grad_accum}',\n"
            f"    '--replay-grandstaff', '{args.replay_grandstaff}',\n"
            f"    '--ns-oversample', '{args.ns_oversample}',\n"
            f"    '--real-oversample', '{args.real_oversample}',\n"
            f"    '--dynamic-oversample', '{args.dynamic_oversample}',\n"
            f"    '--gold-val-ratio', '{args.gold_val_ratio}',\n"
            f"    '--freeze-encoder-stages', '{args.freeze_encoder_stages}',\n"
            f"    '--select-by', '{args.select_by}',\n"
            f"    '--autoreg-val-samples', '{args.autoreg_val_samples}',\n"
            f"    '--autoreg-synth-samples', '{args.autoreg_synth_samples}',\n"
            f"    '--ss-end-prob', '{args.ss_end_prob}',\n"
            f"    '--wise-ft-alphas', '{args.wise_ft_alphas}',\n"
            + (f"    '--hard-mine-json', '/content/hard_mining_report.json', '--hard-oversample', '{args.hard_oversample}',\n" if args.mine_hard else "")
            + ("    '--finalize-from-checkpoints',\n" if args.finalize_existing else "")
            + ("    '--train-only',\n" if args.train_only else "")
            + "]\n"
            + "grpo_cmd = [\n"
            "    py_bin, '-u', '/content/grpo_tromr.py',\n"
            "    '--homr-root', '/content/homr',\n"
            "    '--pack-dir', '/content/dombra_pack',\n"
            "    '--init-pth', '/content/homr_dombra_out/homr_dombra_finetuned.pth',\n"
            "    '--out-dir', '/content/homr_dombra_grpo_out',\n"
            f"    '--steps', '{args.grpo_steps}',\n"
            f"    '--lr', '{args.grpo_lr}',\n"
            f"    '--beta-kl', '{args.grpo_beta_kl}',\n"
            + ("    '--grpo-pdfs-zip', '/content/grpo_hard_pdfs.zip',\n" if args.grpo_pdfs_zip else "")
            + "]\n"
            "import shlex\n"
            "mine_shell = ' '.join(shlex.quote(c) for c in mine_cmd)\n"
            "shell_cmd = ' '.join(shlex.quote(c) for c in cmd)\n"
            "grpo_shell = ' '.join(shlex.quote(c) for c in grpo_cmd)\n"
            "runner = '/content/run_detached_train.sh'\n"
            "with open(runner, 'w') as rf:\n"
            "    rf.write('#!/usr/bin/env bash\\n')\n"
            "    rf.write('set -o pipefail\\n')\n"
            "    rf.write('rm -f /content/TRAIN_EXIT_CODE.txt\\n')\n"
            + (
                "    rf.write(f'{mine_shell} > /content/train.log 2>&1 || true\\n')\n"
                "    rf.write(f'{shell_cmd} >> /content/train.log 2>&1\\n')\n"
                if args.mine_hard and not args.finalize_existing else
                "    rf.write(f'{shell_cmd} > /content/train.log 2>&1\\n')\n"
            )
            + (
                "    rf.write('RC=$?\\n')\n"
                "    rf.write(f'if [ \"$RC\" -eq 0 ]; then {grpo_shell} >> /content/train.log 2>&1; RC=$?; fi\\n')\n"
                "    rf.write('echo $RC > /content/TRAIN_EXIT_CODE.txt\\n')\n"
                if args.grpo_steps > 0 else
                "    rf.write('echo $? > /content/TRAIN_EXIT_CODE.txt\\n')\n"
            )
            + "os.chmod(runner, 0o755)\n"
            "subprocess.Popen(['nohup', runner], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
            "print('DETACHED_TRAIN_LAUNCHED', flush=True)\n"
        )

    out_model_dir = os.path.join(MODELS_DIR, f"homr_dombra_{args.version}")
    os.makedirs(out_model_dir, exist_ok=True)
    bundle_local = os.path.join(out_model_dir, f"homr_dombra_{args.version}_bundle.zip")

    try:
        print("\n=== [3/4] Uploading dataset & launching WebSocket-proof detached training on Colab T4 ===", flush=True)
        if not args.finalize_existing:
            colab_upload_robust(args.session, pack_zip, "/content/dombra_train_pack.zip")
        subprocess.run(["colab", "upload", "-s", args.session, worker_local, "/content/colab_finetune_worker.py"], check=True)
        for helper in ("dataset_split.py", "wise_ft.py", "train_helpers.py", "book_styles.py", "mine_hard_synthetic_colab.py"):
            subprocess.run(["colab", "upload", "-s", args.session, os.path.join(TRAIN_DIR, helper), f"/content/{helper}"], check=True)
        if args.grpo_steps > 0:
            for g_helper in ("grpo_tromr.py", "run_homr_custom.py", "homr_fixes.py"):
                subprocess.run(["colab", "upload", "-s", args.session, os.path.join(TRAIN_DIR, g_helper), f"/content/{g_helper}"], check=True)
            subprocess.run(
                ["colab", "upload", "-s", args.session, os.path.join(REPO_ROOT, "omr_pipeline", "dombra_bowing.py"), "/content/dombra_bowing.py"],
                check=True,
            )
            if args.grpo_pdfs_zip and os.path.isfile(args.grpo_pdfs_zip):
                colab_upload_robust(args.session, os.path.abspath(args.grpo_pdfs_zip), "/content/grpo_hard_pdfs.zip")
        # Run the whole launcher (venv install + training launch) detached: a multi-minute `colab exec`
        # loses its connection on free-tier sessions. Setup failures write a non-zero exit code.
        subprocess.run(["colab", "upload", "-s", args.session, launcher_local, "/content/train_job.py"], check=True)
        detach_local = os.path.join(TRAIN_DIR, "_colab_detach_tmp.py")
        with open(detach_local, "w", encoding="utf-8") as df:
            df.write(
                "import os, subprocess\n"
                "for stale in ('/content/TRAIN_EXIT_CODE.txt', '/content/train.log', '/content/setup.log'):\n"
                "    if os.path.exists(stale): os.remove(stale)\n"
                "with open('/content/run_setup.sh', 'w') as rf:\n"
                "    rf.write('#!/usr/bin/env bash\\npython3 -u /content/train_job.py > /content/setup.log 2>&1 "
                "|| echo 1 > /content/TRAIN_EXIT_CODE.txt\\n')\n"
                "os.chmod('/content/run_setup.sh', 0o755)\n"
                "subprocess.Popen(['nohup', '/content/run_setup.sh'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
                "stderr=subprocess.DEVNULL, start_new_session=True)\n"
                "print('DETACHED_SETUP_LAUNCHED', flush=True)\n"
            )
        try:
            subprocess.run(["colab", "exec", "-s", args.session, "--timeout", "120", "-f", detach_local], check=True)
        finally:
            os.remove(detach_local)

        print("[monitor] Detached training running on T4 — polling via 60s kernel heartbeat (keeps Colab alive + immune to WebSocket drops)...", flush=True)
        t_start = time.time()
        # Poll through the file API with hard timeouts: a `colab exec` heartbeat can hang for good on an
        # unstable connection. TRAIN_EXIT_CODE.txt appears when the detached job (setup or training) ends.
        # Colab reclaims a runtime whose kernel looks idle (~10-15 min); file-API calls do not count as
        # activity, so each heartbeat also runs a trivial cell (hard timeout, failures ignored).
        keepalive_local = os.path.join(TRAIN_DIR, f"_colab_keepalive_{args.version}.py")
        with open(keepalive_local, "w", encoding="utf-8") as kf:
            kf.write("print('keepalive', flush=True)\n")
        consec_failures = 0
        tick = 0
        rc_local = os.path.join(TRAIN_DIR, f"_colab_rc_{args.version}.txt")
        log_local = os.path.join(TRAIN_DIR, f"_colab_train_{args.version}.log")
        while True:
            time.sleep(60)
            tick += 1
            elapsed = int(time.time() - t_start)
            if elapsed > args.timeout:
                raise TimeoutError(f"Training exceeded timeout of {args.timeout}s")
            try:
                subprocess.run(["colab", "exec", "-s", args.session, "--timeout", "30", "-f", keepalive_local],
                               capture_output=True, text=True, timeout=90)
            except subprocess.TimeoutExpired:
                pass
            try:
                ls = subprocess.run(["colab", "ls", "-s", args.session, "/content"], capture_output=True, text=True, timeout=120)
            except subprocess.TimeoutExpired:
                ls = None
            if ls is None or ls.returncode != 0:
                consec_failures += 1
                print(f"[{elapsed//60:02d}m{elapsed%60:02d}s] heartbeat warning ({consec_failures}/6)", flush=True)
                if consec_failures >= 6:
                    raise RuntimeError("Colab session lost after 6 consecutive heartbeat failures.")
                continue
            consec_failures = 0
            done = "TRAIN_EXIT_CODE.txt" in ls.stdout
            last = ""
            if True:  # fresh log every minute, so a lost VM still leaves its last lines
                for remote in ("/content/train.log", "/content/setup.log"):
                    try:
                        dl = subprocess.run(["colab", "download", "-s", args.session, remote, log_local],
                                            capture_output=True, text=True, timeout=180)
                    except subprocess.TimeoutExpired:
                        continue
                    if dl.returncode == 0 and os.path.isfile(log_local):
                        text = open(log_local, "r", encoding="utf-8", errors="replace").read().replace("\r", "\n")
                        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                        last = ("[setup] " if remote.endswith("setup.log") else "") + (lines[-1][:150] if lines else "")
                        break
            rc_str = ""
            if done:
                try:
                    subprocess.run(["colab", "download", "-s", args.session, "/content/TRAIN_EXIT_CODE.txt", rc_local],
                                   capture_output=True, text=True, timeout=120)
                    rc_str = open(rc_local).read().strip() if os.path.isfile(rc_local) else "1"
                except subprocess.TimeoutExpired:
                    rc_str = ""
            print(f"[{elapsed//60:02d}m{elapsed%60:02d}s] HB_STATUS done={int(done and rc_str != '')} rc={rc_str} | {last}", flush=True)
            if done and rc_str != "":
                if os.path.isfile(log_local):
                    tail = open(log_local, "r", encoding="utf-8", errors="replace").read().replace("\r", "\n").splitlines()[-35:]
                    print("\n=== COLAB TRAINING LOG TAIL ===\n" + "\n".join(tail), flush=True)
                if int(rc_str or "1") != 0:
                    raise RuntimeError(f"Detached training worker exited with code {rc_str}")
                break

        print(f"\n=== [4/4] Downloading fine-tuned ONNX model bundle -> {out_model_dir} ===", flush=True)
        subprocess.run(["colab", "download", "-s", args.session, "/content/homr_dombra_bundle.zip", bundle_local], check=True)
        if args.mine_hard:
            subprocess.run(
                ["colab", "download", "-s", args.session, "/content/hard_mining_report.json", os.path.join(out_model_dir, "hard_mining_report.json")],
                check=False,
            )
        with zipfile.ZipFile(bundle_local) as zf:
            zf.extractall(out_model_dir)
        metrics_file = os.path.join(out_model_dir, "metrics.json")
        if os.path.isfile(metrics_file):
            print("\n=== FINE-TUNING METRICS ===")
            print(open(metrics_file, "r", encoding="utf-8").read())

        if args.grpo_steps > 0:
            grpo_model_dir = os.path.join(MODELS_DIR, f"homr_dombra_{args.version}_grpo")
            os.makedirs(grpo_model_dir, exist_ok=True)
            grpo_bundle_local = os.path.join(grpo_model_dir, f"homr_dombra_{args.version}_grpo_bundle.zip")
            print(f"\n=== [4b/4] Downloading Stage-2 GRPO ONNX bundle -> {grpo_model_dir} ===", flush=True)
            dl_g = subprocess.run(
                ["colab", "download", "-s", args.session, "/content/homr_dombra_grpo_bundle.zip", grpo_bundle_local],
                check=False,
            )
            if dl_g.returncode == 0 and os.path.isfile(grpo_bundle_local):
                with zipfile.ZipFile(grpo_bundle_local) as gzf:
                    gzf.extractall(grpo_model_dir)
                gm_file = os.path.join(grpo_model_dir, "metrics.json")
                if os.path.isfile(gm_file):
                    print("\n=== STAGE-2 GRPO METRICS ===")
                    print(open(gm_file, "r", encoding="utf-8").read())
    finally:
        for p_tmp in (
            launcher_local,
            os.path.join(TRAIN_DIR, f"_colab_train_{args.version}.log"),
            os.path.join(TRAIN_DIR, f"_colab_rc_{args.version}.txt"),
            os.path.join(TRAIN_DIR, f"_colab_keepalive_{args.version}.py"),
        ):
            if os.path.exists(p_tmp):
                os.remove(p_tmp)
        if not args.keep_colab:
            print(f"\nStopping Colab session '{args.session}' (Zero Idle Burn)...", flush=True)
            subprocess.run(["colab", "stop", "-s", args.session], check=False)
            subprocess.run(["colab", "sessions"], check=False)


if __name__ == "__main__":
    main()
