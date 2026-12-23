#!/usr/bin/env bash
# All unit tests and the check of the reference scores.
set -euo pipefail
cd "$(dirname "$0")"
uvx --python 3.12 --from 'homr[cpu]==1.0.0' python -m unittest discover -s omr_pipeline/tests
python3 -m unittest discover -s omr_training/tests
uvx --python 3.12 --with numpy --with pillow --with opencv-python-headless python -m unittest \
    omr_training/tests/test_real_bars.py omr_training/tests/test_label_triplets.py
python3 benchmarks/apply_gold_audit.py --check
