#!/usr/bin/env python3
"""
Download pre-trained Kazakh Dombra `homr` FP16 ONNX weights from GitHub Releases
into `models/homr_dombra_<version>/` (defaults to `v7.0.0`, best measured on the locked test split).

Usage:
  python3 omr_training/download_weights.py
  python3 omr_training/download_weights.py --tag v5.0.0 --asset homr_dombra_v5_bundle.zip --out-dir models/homr_dombra_v5
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import urllib.error
import urllib.request
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download homr-kazakh-dombra ONNX weights from GitHub Releases")
    parser.add_argument("--repo", default="Azamaperdeev05/homr-kazakh-dombra")
    parser.add_argument("--tag", default="v7.0.0")
    parser.add_argument("--asset", default="homr_dombra_v7_bundle.zip")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "models", "homr_dombra_v7"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{args.asset}"
    zip_dst = os.path.join(args.out_dir, args.asset)

    print(f"[download] Fetching {url} ...", flush=True)
    try:
        urllib.request.urlretrieve(url, zip_dst)
    except urllib.error.URLError as e:
        # python.org builds on macOS ship without CA certificates ("Install Certificates.command");
        # fall back to curl, which uses the system trust store.
        if shutil.which("curl") is None:
            raise
        print(f"[download] urllib failed ({e.reason}); retrying with curl ...", flush=True)
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", zip_dst, url], check=True)
    print(f"[download] Extracting to {args.out_dir} ...", flush=True)
    with zipfile.ZipFile(zip_dst) as zf:
        zf.extractall(args.out_dir)
    os.remove(zip_dst)
    print("[download] Ready! ONNX weights installed in:", args.out_dir)


if __name__ == "__main__":
    main()
