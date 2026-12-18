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
from homr_pin import HOMR_GIT_TAG, HOMR_GIT_URL, git_clone_cmd  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune homr (pytorch_model_617) for Kazakh Dombra on Colab T4")
    parser.add_argument("--synthetic", type=int, default=3000, help="Number of synthetic Kazakh dombra staves")
    parser.add_argument("--epochs", type=int, default=6, help="Fine-tuning epochs")
    parser.add_argument("--lr", type=float, default=1.5e-5, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=12, help="Per-device batch size on T4")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--replay-grandstaff", type=int, default=450, help="Leak-free classical GrandStaff replay samples")
    parser.add_argument("--ss-end-prob", type=float, default=0.78, help="Scheduled sampling end probability")
    parser.add_argument("--noisy-student-dir", default=None, help="Directory of mined leak-free Noisy-Student real Kazakh staves")
    parser.add_argument("--ns-oversample", type=int, default=2, help="Oversample multiplier for mined real Noisy-Student staves")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic on-the-fly PDF-twin degradation + real book textures")
    parser.add_argument("--version", default="v4", help="Model output version tag (e.g. v2, v3, v4)")
    parser.add_argument("--session", default="homr-train", help="Colab session name")
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--reuse-pack", action="store_true", help="Reuse existing dombra_train_pack_<version>.zip if present")
    parser.add_argument("--local-mps", action="store_true", help="Train locally on Apple Silicon Metal GPU (MPS) instead of Colab")
    parser.add_argument("--local-venv", default=None, help="Path to local Python venv when using --local-mps")
    parser.add_argument("--local-homr-root", default=None, help="Path to local liebharc/homr clone when using --local-mps")
    parser.add_argument("--timeout", type=int, default=5400, help="Colab exec timeout in seconds")
    parser.add_argument("--keep-colab", action="store_true", help="Keep Colab session alive after run")
    parser.add_argument("--reuse-session", action="store_true", help="Use an existing Colab session (skip `colab new`; keeps the installed venv)")
    parser.add_argument("--recombine-ratio", type=float, default=0.25, help="Share of synthetic systems built from real measures (0 = templates only)")
    parser.add_argument("--curriculum", action="store_true", help="Synthetic difficulty levels 1-3, unlocked one per epoch")
    parser.add_argument("--wise-ft-alphas", default="0.5,0.7,0.85,1.0", help="WiSE-FT alphas ('' disables)")
    parser.add_argument(
        "--finalize-existing", action="store_true",
        help="Recover a run whose training finished on the VM: keep the pack and checkpoints there, run soup/WiSE-FT/export only",
    )
    args = parser.parse_args()

    pack_dir = os.path.join(TRAIN_DIR, f"build_pack_{args.version}")
    pack_zip = os.path.join(TRAIN_DIR, f"dombra_train_pack_{args.version}.zip")

    if args.finalize_existing:
        args.reuse_session = True
        print("=== [1/4] Finalize mode: using the pack and checkpoints already on the VM ===", flush=True)
    elif args.reuse_pack and os.path.isfile(pack_zip):
        print(f"=== [1/4] Reusing existing training pack: {pack_zip} ({os.path.getsize(pack_zip)//1024} KB) ===", flush=True)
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
            f"    '--ss-end-prob', '{args.ss_end_prob}',\n"
            f"    '--wise-ft-alphas', '{args.wise_ft_alphas}',\n"
            + ("    '--finalize-from-checkpoints',\n" if args.finalize_existing else "")
            + "]\n"
            "import shlex\n"
            "shell_cmd = ' '.join(shlex.quote(c) for c in cmd)\n"
            "runner = '/content/run_detached_train.sh'\n"
            "with open(runner, 'w') as rf:\n"
            "    rf.write('#!/usr/bin/env bash\\n')\n"
            "    rf.write('set -o pipefail\\n')\n"
            "    rf.write('rm -f /content/TRAIN_EXIT_CODE.txt\\n')\n"
            "    rf.write(f'{shell_cmd} > /content/train.log 2>&1\\n')\n"
            "    rf.write('echo $? > /content/TRAIN_EXIT_CODE.txt\\n')\n"
            "os.chmod(runner, 0o755)\n"
            "subprocess.Popen(['nohup', runner], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
            "print('DETACHED_TRAIN_LAUNCHED', flush=True)\n"
        )

    out_model_dir = os.path.join(MODELS_DIR, f"homr_dombra_{args.version}")
    os.makedirs(out_model_dir, exist_ok=True)
    bundle_local = os.path.join(out_model_dir, f"homr_dombra_{args.version}_bundle.zip")

    try:
        print("\n=== [3/4] Uploading dataset & launching WebSocket-proof detached training on Colab T4 ===", flush=True)
        if not args.finalize_existing:
            subprocess.run(["colab", "upload", "-s", args.session, pack_zip, "/content/dombra_train_pack.zip"], check=True)
        subprocess.run(["colab", "upload", "-s", args.session, worker_local, "/content/colab_finetune_worker.py"], check=True)
        for helper in ("dataset_split.py", "wise_ft.py"):
            subprocess.run(["colab", "upload", "-s", args.session, os.path.join(TRAIN_DIR, helper), f"/content/{helper}"], check=True)
        subprocess.run(["colab", "exec", "-s", args.session, "--timeout", "900", "-f", launcher_local], check=True)

        print("[monitor] Detached training running on T4 — polling via 60s kernel heartbeat (keeps Colab alive + immune to WebSocket drops)...", flush=True)
        t_start = time.time()
        hb_local = os.path.join(TRAIN_DIR, f"_colab_hb_{args.version}.py")
        with open(hb_local, "w", encoding="utf-8") as hf:
            hf.write(
                "import os\n"
                "done = os.path.isfile('/content/TRAIN_EXIT_CODE.txt')\n"
                "rc = open('/content/TRAIN_EXIT_CODE.txt').read().strip() if done else ''\n"
                "last = ''\n"
                "if os.path.isfile('/content/train.log'):\n"
                "    lines = [ln.strip() for ln in open('/content/train.log', errors='replace').read().splitlines() if ln.strip()]\n"
                "    last = lines[-1] if lines else ''\n"
                "print(f'HB_STATUS done={int(done)} rc={rc} | {last[:150]}', flush=True)\n"
            )
        consec_failures = 0
        try:
            while True:
                time.sleep(60)
                elapsed = int(time.time() - t_start)
                if elapsed > args.timeout:
                    raise TimeoutError(f"Training exceeded timeout of {args.timeout}s")
                hb = subprocess.run(
                    ["colab", "exec", "-s", args.session, "--timeout", "60", "-f", hb_local],
                    capture_output=True, text=True, check=False,
                )
                if hb.returncode != 0:
                    consec_failures += 1
                    print(f"[{elapsed//60:02d}m{elapsed%60:02d}s] heartbeat warning ({consec_failures}/4): {(hb.stderr or hb.stdout).strip()[-140:]}", flush=True)
                    if consec_failures >= 4:
                        raise RuntimeError("Colab session lost after 4 consecutive heartbeat failures.")
                    continue
                consec_failures = 0
                out_lines = [ln.strip() for ln in hb.stdout.splitlines() if "HB_STATUS" in ln]
                status_ln = out_lines[-1] if out_lines else hb.stdout.strip().splitlines()[-1] if hb.stdout.strip() else ""
                print(f"[{elapsed//60:02d}m{elapsed%60:02d}s] {status_ln}", flush=True)
                if "done=1 " in status_ln:
                    rc_str = status_ln.split("rc=", 1)[1].split()[0]
                    tmp_log = os.path.join(TRAIN_DIR, f"_colab_train_{args.version}.log")
                    if subprocess.run(["colab", "download", "-s", args.session, "/content/train.log", tmp_log], capture_output=True, check=False).returncode == 0 and os.path.isfile(tmp_log):
                        tail = open(tmp_log, "r", encoding="utf-8", errors="replace").read().splitlines()[-35:]
                        print("\n=== COLAB TRAINING LOG TAIL ===\n" + "\n".join(tail), flush=True)
                    if int(rc_str or "1") != 0:
                        raise RuntimeError(f"Detached training worker exited with code {rc_str}")
                    break
        finally:
            if os.path.exists(hb_local):
                os.remove(hb_local)

        print(f"\n=== [4/4] Downloading fine-tuned ONNX model bundle -> {out_model_dir} ===", flush=True)
        subprocess.run(["colab", "download", "-s", args.session, "/content/homr_dombra_bundle.zip", bundle_local], check=True)
        with zipfile.ZipFile(bundle_local) as zf:
            zf.extractall(out_model_dir)
        metrics_file = os.path.join(out_model_dir, "metrics.json")
        if os.path.isfile(metrics_file):
            print("\n=== FINE-TUNING METRICS ===")
            print(open(metrics_file, "r", encoding="utf-8").read())
    finally:
        for p_tmp in (launcher_local, os.path.join(TRAIN_DIR, f"_colab_train_{args.version}.log"), os.path.join(TRAIN_DIR, f"_colab_train_{args.version}.rc")):
            if os.path.exists(p_tmp):
                os.remove(p_tmp)
        if not args.keep_colab:
            print(f"\nStopping Colab session '{args.session}' (Zero Idle Burn)...", flush=True)
            subprocess.run(["colab", "stop", "-s", args.session], check=False)
            subprocess.run(["colab", "sessions"], check=False)


if __name__ == "__main__":
    main()
