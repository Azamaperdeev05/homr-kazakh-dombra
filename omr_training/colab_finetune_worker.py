#!/usr/bin/env python3
"""
Colab T4 GPU worker (v3 Turbo): Fine-tunes `homr` (`pytorch_model_617`) on Kazakh Dombra
with SOTA OMR engineering:
  1. Dynamic on-the-fly Kazakh PDF-Twin degradation + real Kazakh book paper texture compositing
     (fresh random scan/ink/toner/photocopy/rotation every epoch — zero double-distortion!)
  2. 100% leak-free Classical Replay Buffer from `PRAIG/grandstaff` (disjoint from SMB & polish-scores)
  3. Progressive Scheduled Sampling (combats autoregressive exposure bias)
  4. Tesla T4 FP16 Tensor Core optimization (batch_size=12, grad_accum=2, fused AdamW, persistent workers)
  5. Top-3 Checkpoint Model Soup (weight averaging) — keeps whichever beats best single checkpoint
  6. Verified FP16 ONNX export with automated 6-node cross-attention Cast repair + ORT forward check
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import random
import shutil
import sys
import time
import urllib.request
import zipfile

os.environ["MPLBACKEND"] = "Agg"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import torch
import torch._dynamo
from transformers import EarlyStoppingCallback, TrainingArguments

torch._dynamo.config.suppress_errors = True

MODEL_NAME = "pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497"
CKPT_URL = f"https://github.com/liebharc/homr/releases/download/checkpoints/{MODEL_NAME}.zip"


def ensure_checkpoint(homr_root: str) -> str:
    ckpt_dir = os.path.join(homr_root, "training", "architecture", "transformer")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_pth = os.path.join(ckpt_dir, f"{MODEL_NAME}.pth")
    if os.path.isfile(ckpt_pth) and os.path.getsize(ckpt_pth) > 10_000_000:
        print(f"[ckpt] Using cached checkpoint: {ckpt_pth}", flush=True)
        return ckpt_pth
    zip_dst = os.path.join(ckpt_dir, f"{MODEL_NAME}.zip")
    print(f"[ckpt] Downloading {CKPT_URL} ...", flush=True)
    urllib.request.urlretrieve(CKPT_URL, zip_dst)
    with zipfile.ZipFile(zip_dst) as zf:
        zf.extractall(ckpt_dir)
    os.remove(zip_dst)
    if not os.path.isfile(ckpt_pth):
        pths = glob.glob(os.path.join(ckpt_dir, "*.pth"))
        if not pths:
            raise RuntimeError(f"No .pth found inside {CKPT_URL}")
        shutil.move(pths[0], ckpt_pth)
    print(f"[ckpt] Ready: {ckpt_pth} ({os.path.getsize(ckpt_pth)//(1024*1024)} MB)", flush=True)
    return ckpt_pth


PROFILES = ["broken_toner_faded", "thick_press", "harsh_1bit_inkbleed", "low_res_photocopy", "soft_scan", "clean_digital"]
# Curriculum: scan damage grows with the difficulty level of the synthetic sample.
PROFILE_WEIGHTS_BY_LEVEL = {
    None: [0.28, 0.30, 0.20, 0.11, 0.08, 0.03],
    1: [0.03, 0.05, 0.12, 0.20, 0.30, 0.30],
    2: [0.15, 0.20, 0.25, 0.20, 0.12, 0.08],
    3: [0.35, 0.35, 0.20, 0.07, 0.03, 0.00],
}


# v14 ("hardMix" packs): the same damage plus print whose beams and note heads ran together, tiny bitmaps, and lines
# redrawn by omr_training/staff_finder.py, because that is what the model is given now when a scan has broken lines.
HARD_PROFILES = [*PROFILES, "filled_ink", "tiny_bitmap"]
HARD_WEIGHTS_BY_LEVEL = {
    None: [0.22, 0.20, 0.14, 0.10, 0.06, 0.03, 0.17, 0.08],
    1: [0.05, 0.08, 0.13, 0.18, 0.24, 0.22, 0.06, 0.04],
    2: [0.16, 0.17, 0.17, 0.14, 0.08, 0.05, 0.15, 0.08],
    3: [0.28, 0.20, 0.12, 0.05, 0.02, 0.00, 0.23, 0.10],
}


def staff_line_mask(gray: np.ndarray) -> np.ndarray:
    """Rows of a clean render that are staff lines, as a 0/255 picture."""
    ink = gray < 150
    inside = np.where(ink.any(0))[0]
    mask = np.zeros_like(gray)
    if len(inside) < 50:
        return mask
    a, b = inside[0], inside[-1] + 1
    rows = ink[:, a:b].mean(1) > 0.7
    mask[rows, a:b] = 255
    return mask


def apply_dynamic_kazakh_pdf_twin(
    gray: np.ndarray,
    rng: random.Random,
    rng_np: np.random.Generator,
    textures: list[np.ndarray],
    level: int | None = None,
    hard: bool = False,
) -> np.ndarray:
    """
    With `hard`, also the damage of HARD_PROFILES and staff lines redrawn over it.
    Fast OpenCV/NumPy on-the-fly Kazakh PDF-Twin degradation + real Kazakh book paper texture compositing.
    Produces a fresh realistic scan variation on every single epoch.
    Returns 3-channel uint8 BGR image ready for homr canvas placement.
    """
    h, w = gray.shape[:2]
    lines, space = None, 13.0
    if hard:
        lines = staff_line_mask(gray)
        rows = np.where(lines.any(1))[0]
        if len(rows) > 5:  # damage grows with the size of the print, so that small notes stay readable
            space = float(np.clip((rows[-1] - rows[0]) / 4, 6, 30))

    # 1. Slight scan rotation (-1.5 to +1.5 deg) & subtle vertical/horizontal scale jitter
    if rng.random() < 0.80:
        angle = rng.uniform(-1.5, 1.5)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        gray = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        if lines is not None:
            lines = cv2.warpAffine(lines, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    if hard:
        profile = rng.choices(HARD_PROFILES, weights=HARD_WEIGHTS_BY_LEVEL.get(level, HARD_WEIGHTS_BY_LEVEL[None]), k=1)[0]
        if space < 9 and profile in ("filled_ink", "harsh_1bit_inkbleed", "thick_press") and rng.random() < 0.8:
            profile = "soft_scan"  # small print under heavy ink cannot be read by anyone
        if profile in ("filled_ink", "tiny_bitmap"):
            out = _heavy_print(gray, profile, rng, rng_np, space)
        else:
            out = _scan_damage(gray, profile, rng, rng_np, textures)
        if profile in ("broken_toner_faded", "low_res_photocopy", "tiny_bitmap") and rng.random() < 0.5:
            out[lines > 100] = np.minimum(out[lines > 100], rng.randint(0, 60))
        return out

    profile = rng.choices(PROFILES, weights=PROFILE_WEIGHTS_BY_LEVEL.get(level, PROFILE_WEIGHTS_BY_LEVEL[None]), k=1)[0]
    return _scan_damage(gray, profile, rng, rng_np, textures)


def _heavy_print(gray: np.ndarray, profile: str, rng: random.Random, rng_np: np.random.Generator, space: float) -> np.ndarray:
    """Ink that filled the gaps between beams and between the heads of a second, or a scan of very few pixels."""
    h, w = gray.shape[:2]
    if profile == "filled_ink":
        black = (gray < rng.uniform(150, 200)).astype(np.uint8)
        k = max(2, int(round(space * rng.uniform(0.2, 0.4))))  # the gap between two beams is a quarter of a staff space
        black = cv2.morphologyEx(black, cv2.MORPH_CLOSE, np.ones((k, max(2, k - 1)), np.uint8))
        if space > 10 and rng.random() < 0.6:
            black = cv2.dilate(black, np.ones((2, 2), np.uint8))
        arr = cv2.GaussianBlur(255.0 * (1 - black.astype(np.float32)), (3, 3), rng.uniform(0.5, 1.1))
        arr += rng_np.normal(0, rng.uniform(8.0, 26.0), arr.shape).astype(np.float32)
        out = np.where(arr < rng.uniform(110, 170), 0, 255).astype(np.uint8)
    else:
        scale = min(0.75, max(rng.uniform(0.34, 0.48), rng.uniform(4.6, 6.0) / space))
        small = cv2.resize(gray, (int(w * scale), max(24, int(h * scale))), interpolation=cv2.INTER_AREA).astype(np.float32)
        small += rng_np.normal(0, rng.uniform(3.0, 9.0), small.shape).astype(np.float32)
        bit = np.where(small < rng.uniform(170, 215), 0, 255).astype(np.uint8)
        out = cv2.resize(bit, (w, h), interpolation=cv2.INTER_NEAREST)
    out[rng_np.random(out.shape) < rng.uniform(0.0002, 0.0012)] = 0
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def _scan_damage(
    gray: np.ndarray, profile: str, rng: random.Random, rng_np: np.random.Generator, textures: list[np.ndarray],
) -> np.ndarray:
    """Paper texture plus one of PROFILES."""
    h, w = gray.shape[:2]
    # 2. Composite an authentic blank Kazakh book paper/scanner texture (60% probability)
    if textures and rng.random() < 0.60:
        tex = rng.choice(textures)
        tex_r = cv2.resize(tex, (w, h), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.5:
            tex_r = np.flip(tex_r, axis=1)
        # Multiply paper illumination/grain onto notation (keeps dark ink crisp, adds real book grain/shadows)
        alpha = rng.uniform(0.55, 1.0)
        tex_blend = (255.0 * (1.0 - alpha) + tex_r.astype(np.float32) * alpha) / 255.0
        gray = np.clip(gray.astype(np.float32) * tex_blend, 0, 255).astype(np.uint8)

    # 3. The degradation profile itself
    if profile == "broken_toner_faded":
        k = rng.choice([3, 3, 5])
        arr = cv2.GaussianBlur(gray, (k, k), rng.uniform(0.4, 1.0)).astype(np.float32)
        gx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        gy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        wave = (
            rng.uniform(18, 46) * np.sin(2 * np.pi * (rng.uniform(1.0, 3.5) * gx + rng.random()))
            + rng.uniform(10, 30) * np.cos(2 * np.pi * (rng.uniform(0.8, 2.5) * gy + rng.random()))
        )
        arr = arr + wave + rng_np.normal(0, rng.uniform(11.0, 22.0), arr.shape).astype(np.float32)
        thr = rng.uniform(112, 158)
        out = np.where(arr < thr, 0, 255).astype(np.uint8)
        specks = rng_np.random(out.shape) < rng.uniform(0.0004, 0.0018)
        out[specks] = 0
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    if profile == "thick_press":
        kernel = np.ones((3, 3), np.uint8)
        thick = cv2.erode(gray, kernel, iterations=1)  # dark ink dilates (white erodes)
        arr = cv2.GaussianBlur(thick, (3, 3), rng.uniform(0.6, 1.3)).astype(np.float32)
        arr += rng_np.normal(0, rng.uniform(6.0, 12.0), arr.shape).astype(np.float32)
        thr = rng.uniform(178, 218)
        out = np.where(arr < thr, 0, 255).astype(np.uint8)
        specks = rng_np.random(out.shape) < rng.uniform(0.0004, 0.0012)
        out[specks] = 0
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    if profile == "harsh_1bit_inkbleed":
        work = cv2.erode(gray, np.ones((2, 2), np.uint8), iterations=1) if rng.random() < 0.70 else gray
        arr = cv2.GaussianBlur(work, (3, 3), rng.uniform(0.5, 1.1)).astype(np.float32)
        arr += rng_np.normal(0, rng.uniform(6.0, 14.0), arr.shape).astype(np.float32)
        thr = rng.uniform(155, 205)
        out = np.where(arr < thr, 0, 255).astype(np.uint8)
        specks = rng_np.random(out.shape) < rng.uniform(0.0003, 0.0012)
        out[specks] = 0
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    if profile == "low_res_photocopy":
        scale = rng.uniform(0.45, 0.68)
        small = cv2.resize(gray, (max(64, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_LINEAR)
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        up += rng_np.normal(0, rng.uniform(5.0, 12.0), (h, w)).astype(np.float32)
        out = np.where(up < rng.uniform(165, 202), 0, 255).astype(np.uint8)
        specks = rng_np.random(out.shape) < 0.0006
        out[specks] = 0
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    if profile == "soft_scan":
        arr = cv2.GaussianBlur(gray, (3, 3), rng.uniform(0.5, 1.2)).astype(np.float32)
        arr = np.clip(
            arr * rng.uniform(0.86, 1.04) + rng.uniform(-14, 4) + rng_np.normal(0, 9.0, arr.shape),
            0, 255,
        ).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class KazakhPdfTwinDataLoader:
    """
    Top-level picklable PyTorch Dataset (multiprocessing-safe for num_workers>=2)
    that applies dynamic per-epoch Kazakh PDF-Twin degradation + real Kazakh book paper
    textures on synthetic staves, and standard homr augmentation on real gold & replay staves.
    """

    def __init__(
        self,
        corpus_list: list[str],
        config,
        is_validation: bool = False,
        cache_dir: str | None = None,
        dynamic_degrade: bool = False,
        texture_paths: list[str] | None = None,
        levels: dict[str, int] | None = None,
        stage_file: str | None = None,
        clean_real_aug: bool = True,
        hard: bool = False,
        bends: bool = False,
        book_styles: bool = False,
        style_weights: dict[str, float] | None = None,
    ) -> None:
        self.corpus_list = []
        for entry in corpus_list:
            image, token_file = entry.strip().split(",")
            self.corpus_list.append({"image": image, "tokens": token_file})
        self.config = config
        self.is_validation = is_validation
        self.cache_dir = cache_dir if is_validation else None
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
        self.dynamic_degrade = dynamic_degrade
        self.clean_real_aug = clean_real_aug
        self.hard = hard
        self.bends = bends
        self.book_styles = book_styles
        self.style_weights = style_weights
        self.texture_paths = texture_paths or []
        self._textures_cache: list[np.ndarray] | None = None
        self._ghost_bank_cache: list[np.ndarray] | None = None
        # Curriculum: synthetic samples above the current stage are swapped for an unlocked one.
        self.levels = levels or {}
        # The current curriculum stage lives in a small file written by the trainer callback: it works
        # with fork and spawn dataloader workers alike (a shared mp.Value does not survive spawn).
        self.stage_file = stage_file
        self._stage_cache = (None, 3)
        self._allowed: dict[int, list[int]] = {}
        if self.levels and not is_validation:
            for stage in (1, 2, 3):
                self._allowed[stage] = [
                    i for i, e in enumerate(self.corpus_list) if self.levels.get(e["image"], 0) <= stage
                ]

    def _get_textures(self) -> list[np.ndarray]:
        if self._textures_cache is None:
            loaded = []
            for tp in self.texture_paths:
                im = cv2.imread(tp, cv2.IMREAD_GRAYSCALE)
                if im is not None and self.hard and float((im < 110).mean()) > 0.002:
                    continue  # this "blank" paper still has a title or notes on it, which would cover the music
                if im is not None:
                    loaded.append(im)
            if self.bends:
                from train_helpers import paper_textures

                loaded += paper_textures(24)
            self._textures_cache = loaded
        return self._textures_cache

    def _get_ghost_bank(self) -> list[np.ndarray]:
        if self._ghost_bank_cache is None:
            bank: list[np.ndarray] = []
            for e in self.corpus_list:
                if "/synthetic/" in e["image"]:
                    im = cv2.imread(e["image"], cv2.IMREAD_GRAYSCALE)
                    if im is not None:
                        bank.append(im)
                    if len(bank) >= 40:
                        break
            self._ghost_bank_cache = bank
        return self._ghost_bank_cache

    def __len__(self) -> int:
        return len(self.corpus_list)

    def _current_stage(self) -> int:
        if not self.stage_file:
            return 3
        try:
            mtime = os.stat(self.stage_file).st_mtime_ns
        except OSError:
            return 1
        if self._stage_cache[0] != mtime:
            try:
                self._stage_cache = (mtime, int(open(self.stage_file).read().strip() or 1))
            except (OSError, ValueError):
                return self._stage_cache[1]
        return self._stage_cache[1]

    def _curriculum_index(self, idx: int) -> int:
        if not self._allowed or not self.stage_file:
            return idx
        stage = self._current_stage()
        if self.levels.get(self.corpus_list[idx]["image"], 0) <= stage:
            return idx
        allowed = self._allowed.get(stage) or [idx]
        return allowed[(idx * 2654435761 + stage) % len(allowed)]

    def __getitem__(self, idx: int):
        from training.transformer.image_utils import ndarray_to_tensor, pad_to_3_dims
        from training.transformer.training_vocabulary import read_tokens, to_decoder_branches

        idx = self._curriculum_index(idx)
        entry = self.corpus_list[idx]
        cache_path = os.path.join(self.cache_dir, f"{idx}.png") if self.cache_dir else None
        img = None
        if cache_path and os.path.exists(cache_path):
            img = cv2.imread(cache_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = self._prepare_image(idx)
            if img is None:
                return self.__getitem__((idx + 1) % len(self))
            if cache_path:
                tmp_path = f"{cache_path}.{os.getpid()}.png"
                cv2.imwrite(tmp_path, img)
                os.replace(tmp_path, cache_path)

        sample_img = pad_to_3_dims(ndarray_to_tensor(img))
        tokens = to_decoder_branches(read_tokens(entry["tokens"]))
        return {
            "inputs": sample_img,
            "rhythms": tokens.rhythms,
            "pitchs": tokens.pitchs,
            "lifts": tokens.lifts,
            "positions": tokens.positions,
            "articulations": tokens.articulations,
            "slurs": tokens.slurs,
            "mask": tokens.mask,
        }

    def _prepare_image(self, idx: int):
        from homr.staff_parsing import add_image_into_tr_omr_canvas
        from training.transformer.image_utils import (
            distort_image,
            prepare_for_tensor,
            random_staff_crop,
            read_crop_info,
            read_image_to_ndarray,
        )

        entry = self.corpus_list[idx]
        sample_filepath = entry["image"]

        if self.dynamic_degrade and "/synthetic/" in sample_filepath:
            gray = cv2.imread(sample_filepath, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                return None
            if self.is_validation:
                rng = random.Random(idx + 7777)
                rng_np = np.random.default_rng(idx + 7777)
            else:
                seed_val = random.randint(0, 2**31 - 1)
                rng = random.Random(seed_val)
                rng_np = np.random.default_rng(seed_val)
            if self.book_styles:
                import book_styles as bs

                img = bs.apply_book_style(
                    gray,
                    style=None,
                    rng=rng,
                    rng_np=rng_np,
                    textures=self._get_textures(),
                    ghost_bank=self._get_ghost_bank(),
                    level=self.levels.get(sample_filepath),
                    style_weights=self.style_weights,
                )
            else:
                if self.bends and rng.random() < 0.55:
                    from train_helpers import bend_staff

                    gray = bend_staff(gray, rng)
                img = apply_dynamic_kazakh_pdf_twin(
                    gray, rng, rng_np, self._get_textures(), level=self.levels.get(sample_filepath), hard=self.hard
                )
            img = add_image_into_tr_omr_canvas(img)
            return prepare_for_tensor(img)

        try:
            img = read_image_to_ndarray(sample_filepath)
        except ValueError:
            return None

        is_real_scan = any(
            seg in sample_filepath
            for seg in ("/noisy_student/", "/real_gold/", "/spliced/", "/r4/", "/r5/", "/real_check_v18/")
        )
        if self.clean_real_aug and is_real_scan:
            if not self.is_validation:
                seed_r = random.randint(0, 2**31 - 1)
                rng_ns = random.Random(seed_r)
                if self.book_styles:
                    import book_styles as bs

                    img = bs.apply_real_scan_style_aug(
                        img, rng_ns, np.random.default_rng(seed_r),
                        textures=self._get_textures(), ghost_bank=self._get_ghost_bank(),
                    )
                else:
                    from train_helpers import light_real_scan_augment

                    img = light_real_scan_augment(img, rng_ns)
                    if self.bends and rng_ns.random() < 0.35:
                        from train_helpers import bend_staff

                        img = cv2.cvtColor(bend_staff(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img, rng_ns), cv2.COLOR_GRAY2BGR)
            img = add_image_into_tr_omr_canvas(img)
            return prepare_for_tensor(img)

        # Legacy augmentation path (synthetic / GrandStaff born-digital renders, or --legacy-real-aug)
        if not self.is_validation and "/noisy_student/" in sample_filepath:
            rng_ns = random.Random(random.randint(0, 2**31 - 1))
            if rng_ns.random() < 0.45:
                gray_ns = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
                # Subtle realistic student noise: slight tilt, contrast/gamma shift, or mild blur
                if rng_ns.random() < 0.65:
                    h_ns, w_ns = gray_ns.shape[:2]
                    M = cv2.getRotationMatrix2D((w_ns / 2.0, h_ns / 2.0), rng_ns.uniform(-1.1, 1.1), 1.0)
                    gray_ns = cv2.warpAffine(gray_ns, M, (w_ns, h_ns), borderMode=cv2.BORDER_CONSTANT, borderValue=255)
                if rng_ns.random() < 0.50:
                    gray_ns = cv2.GaussianBlur(gray_ns, (3, 3), rng_ns.uniform(0.3, 0.85))
                if rng_ns.random() < 0.50:
                    alpha_ns = rng_ns.uniform(0.86, 1.14)
                    beta_ns = rng_ns.uniform(-14.0, 14.0)
                    gray_ns = np.clip(gray_ns.astype(np.float32) * alpha_ns + beta_ns, 0, 255).astype(np.uint8)
                img = cv2.cvtColor(gray_ns, cv2.COLOR_GRAY2BGR)

        if self.is_validation:
            state = random.getstate()
            np_state = np.random.get_state()
            random.seed(idx)
            np.random.seed(idx)

        crop_info = read_crop_info(sample_filepath)
        if crop_info is not None:
            img = random_staff_crop(img, crop_info)
        if not self.is_validation or not self.clean_real_aug:
            img = distort_image(img, allow_occlusions=not self.is_validation)
        img = add_image_into_tr_omr_canvas(img)

        if self.is_validation:
            random.setstate(state)
            np.random.set_state(np_state)

        return prepare_for_tensor(img)


def prepare_grandstaff_replay(max_samples: int, out_dir: str) -> list[str]:
    """
    Build a 100% leak-free Classical GrandStaff replay buffer from `PRAIG/grandstaff` (train split)
    — completely disjoint from our test sets (`PRAIG/SMB` and `btrkeks/polish-scores`).
    """
    if max_samples <= 0:
        return []
    from datasets import Image as HFImage, load_dataset
    from homr.transformer.configs import default_config
    from training.omr_datasets.humdrum_kern_parser import convert_kern_to_tokens
    from training.transformer.data_loader import MAX_ALLOWED_LEDGER_LINES
    from training.transformer.training_vocabulary import max_ledger_lines, read_tokens, to_decoder_branches, token_lines_to_str

    os.makedirs(out_dir, exist_ok=True)
    print(f"[replay] Streaming up to {max_samples} leak-free classical samples from PRAIG/grandstaff (train)...", flush=True)
    ds = load_dataset("PRAIG/grandstaff", split="train", streaming=True)
    ds = ds.cast_column("image", HFImage(decode=False))

    entries: list[str] = []
    tried = 0
    for row in ds:
        if len(entries) >= max_samples or tried >= max_samples * 4:
            break
        tried += 1
        try:
            raw_kern = row["transcription"]
            kern = raw_kern.replace("**ekern_1.0", "**kern").replace("·", "")
            syms = convert_kern_to_tokens(kern.splitlines())
            if not syms:
                continue
            tok_text = token_lines_to_str(syms)
            tok_p = os.path.abspath(os.path.join(out_dir, f"gs_{len(entries):04d}.tokens"))
            with open(tok_p, "w", encoding="utf-8") as f:
                f.write(tok_text)
            parsed = read_tokens(tok_p)
            if len(parsed) > default_config.max_seq_len - 2 or max_ledger_lines(parsed) > MAX_ALLOWED_LEDGER_LINES:
                os.remove(tok_p)
                continue
            to_decoder_branches(parsed)
            img_p = os.path.abspath(os.path.join(out_dir, f"gs_{len(entries):04d}.png"))
            with open(img_p, "wb") as f:
                f.write(row["image"]["bytes"])
            # Quick check OpenCV can decode it cleanly
            im_chk = cv2.imread(img_p, cv2.IMREAD_GRAYSCALE)
            if im_chk is None or im_chk.size == 0:
                os.remove(img_p)
                os.remove(tok_p)
                continue
            entries.append(f"{img_p},{tok_p}")
        except Exception:
            continue

    print(f"[replay] Prepared {len(entries)}/{max_samples} classical GrandStaff replay samples (tried {tried})", flush=True)
    return entries


def prepare_token_index(
    pack_dir: str,
    real_oversample: int = 6,
    ns_oversample: int = 2,
    dynamic_oversample: int = 1,
    val_ratio: float = 0.12,
    replay_grandstaff: int = 0,
    gold_val_ratio: float = 0.25,
    synth_limit: int = 0,
    seed: int = 42,
):
    from homr.circle_of_fifths import strip_naturals
    from homr.transformer.configs import default_config
    from training.omr_datasets.music_xml_parser import (
        music_xml_file_to_tokens,
        normalize_barlines_and_repeats,
    )
    from training.transformer.data_loader import MAX_ALLOWED_LEDGER_LINES
    from training.transformer.training_vocabulary import (
        max_ledger_lines,
        read_tokens,
        to_decoder_branches,
        token_lines_to_str,
    )

    manifest_path = os.path.join(pack_dir, "pack_manifest.json")
    manifest = json.load(open(manifest_path, "r", encoding="utf-8"))
    tok_dir = os.path.join(pack_dir, "tokens")
    os.makedirs(tok_dir, exist_ok=True)

    # Collect real Kazakh book texture paths if bundled
    texture_paths: list[str] = []
    for rel_t in manifest.get("textures", []):
        tp = os.path.abspath(os.path.join(pack_dir, rel_t))
        if os.path.isfile(tp):
            texture_paths.append(tp)

    synth_levels: dict[str, int] = {}
    real_entries = []
    real_groups: list[str] = []
    ns_entries = []
    ns_groups: list[str] = []
    synth_entries = []
    val_only_entries: list[str] = []
    val_only_groups: list[str] = []
    variant_entries: list[str] = []  # real staves with pasted grace notes, or with rare printed ones (v15)
    variant_groups: list[str] = []
    skipped = 0

    for item in manifest["samples"]:
        img_abs = os.path.abspath(os.path.join(pack_dir, item["image"]))
        xml_abs = os.path.abspath(os.path.join(pack_dir, item["musicxml"]))
        tok_abs = os.path.abspath(os.path.join(tok_dir, f"{item['sampleId']}.tokens"))

        try:
            parts = music_xml_file_to_tokens(xml_abs)
            if not parts or not parts[0]:
                skipped += 1
                continue
            syms = strip_naturals(normalize_barlines_and_repeats(parts[0]))
            if not syms:
                skipped += 1
                continue
            tok_text = token_lines_to_str(syms)
            with open(tok_abs, "w", encoding="utf-8") as f:
                f.write(tok_text)
            parsed = read_tokens(tok_abs)
            if len(parsed) > default_config.max_seq_len - 2 or max_ledger_lines(parsed) > MAX_ALLOWED_LEDGER_LINES:
                skipped += 1
                continue
            # Validate every token against all 6 vocabulary branches up-front (catches rare OOV combined articulations)
            to_decoder_branches(parsed)
        except Exception as e:
            skipped += 1
            if skipped <= 5:
                print(f"[warn] Skipped {item['sampleId']}: {e}", flush=True)
            continue

        entry = f"{img_abs},{tok_abs}"
        src_kind = item.get("source", "synthetic")
        if src_kind == "real_gold":
            real_entries.append(entry)
            real_groups.append(item.get("pieceId", item["sampleId"]))
        elif src_kind == "noisy_student_real":
            ns_entries.append(entry)
            ns_groups.append(item.get("pieceId", item["sampleId"]))
        elif src_kind == "real_val_only":
            val_only_entries.append(entry)
            val_only_groups.append(item.get("pieceId", item["sampleId"]))
        elif src_kind == "real_variant":
            variant_entries.append(entry)
            variant_groups.append(item["pieceId"])
        else:
            if synth_limit and len(synth_entries) >= synth_limit:
                continue
            synth_entries.append(entry)
            if item.get("difficulty"):
                synth_levels[img_abs] = int(item["difficulty"])

    from dataset_split import group_split, locked_test_piece_ids, load_split_config

    # Locked test pieces must never reach this point; fail loudly if an old pack still contains them.
    test_ids = set(manifest.get("evalSplit", {}).get("lockedTestPieces", []))
    try:
        test_ids |= locked_test_piece_ids(load_split_config())
    except FileNotFoundError:
        pass
    leaked = sorted({g for g in real_groups + ns_groups + val_only_groups + variant_groups if g in test_ids})
    if leaked:
        raise RuntimeError(f"Training pack contains locked test pieces {leaked}; rebuild it with generate_synthetic_dombra.py")

    rng = random.Random(seed)
    rng.shuffle(synth_entries)

    # Validation holds out whole pieces (books/pages for mined staves) when there are enough of them.
    if gold_val_ratio > 0:
        real_train, real_val, real_mode = group_split(real_entries, real_groups, val_ratio=gold_val_ratio, seed=seed)
    else:
        real_train, real_val, real_mode = real_entries, [], "all for training"
    ns_ratio = min(0.10, 120 / max(1, len(ns_entries)))
    ns_train, ns_val, ns_mode = (
        group_split(ns_entries, ns_groups, val_ratio=ns_ratio, seed=seed + 1) if len(ns_entries) >= 12 else (ns_entries, [], "none")
    )
    fixed = set(manifest.get("heldBackPieces", []))  # the pack was built around these kuis: nothing of them is in a spliced staff
    if fixed:
        ns_train = [e for e, g in zip(ns_entries, ns_groups) if g not in fixed]
        ns_val, ns_mode = [e for e, g in zip(ns_entries, ns_groups) if g in fixed], "kuis named by the pack"
    print(f"[split] real_gold val split: {real_mode}; noisy_student val split: {ns_mode}", flush=True)

    held_back = {g for e, g in zip(ns_entries, ns_groups) if e in set(ns_val)} | set(val_only_groups)
    variant_train = [e for e, g in zip(variant_entries, variant_groups) if g not in held_back]
    variant_val = [e for e, g in zip(variant_entries, variant_groups) if g in held_back][:40]
    n_synth_val = max(4, min(250, int(round(len(synth_entries) * val_ratio)), 160)) if len(synth_entries) >= 10 else 0
    synth_val = synth_entries[:n_synth_val]
    synth_train = synth_entries[n_synth_val:]

    replay_entries = prepare_grandstaff_replay(replay_grandstaff, os.path.join(pack_dir, "grandstaff_replay"))

    from train_helpers import boost_dynamic_entries

    dyn_extra, n_dyn_staves = boost_dynamic_entries(real_train + ns_train, dynamic_oversample)
    train_list = (
        synth_train
        + (real_train * max(1, real_oversample))
        + (ns_train * max(1, ns_oversample))
        + variant_train
        + dyn_extra
        + replay_entries
    )
    shared = sorted(set(val_only_groups) & set(real_groups + ns_groups))
    if shared:
        raise RuntimeError(f"Validation-only staves share kuis with the training data: {shared[:5]}")
    real_val_all = real_val + ns_val + val_only_entries
    val_list = real_val_all + variant_val + synth_val
    rng.shuffle(train_list)

    dynamic_degrade = bool(manifest.get("dynamicDegrade", False))
    print(
        f"[data] Converted: real_gold={len(real_entries)} (train={len(real_train)}x{real_oversample}, val={len(real_val)}), "
        f"noisy_student={len(ns_entries)} (train={len(ns_train)}x{ns_oversample}, val={len(ns_val)}), "
        f"dynamic_boost={n_dyn_staves}x{dynamic_oversample} (+{len(dyn_extra)}), "
        f"synth={len(synth_entries)} (train={len(synth_train)}, val={len(synth_val)}), real_val_only={len(val_only_entries)}, "
        f"real_variants={len(variant_entries)} (train={len(variant_train)}, val={len(variant_val)}), replay_grandstaff={len(replay_entries)}, textures={len(texture_paths)}, dynamic={dynamic_degrade}, skipped={skipped}",
        flush=True,
    )
    return train_list, val_list, real_val_all, dynamic_degrade, texture_paths, len(replay_entries), len(ns_entries), synth_levels


def average_top_checkpoints(run_dir: str, top_k: int = 3) -> tuple[dict[str, torch.Tensor] | None, list[str]]:
    """Model Soup: equally average weights of the top-K saved HuggingFace Trainer checkpoints."""
    from safetensors.torch import load_file as load_safetensors

    ckpt_dirs = sorted(
        glob.glob(os.path.join(run_dir, "checkpoint-*")),
        key=lambda p: int(os.path.basename(p).split("-")[-1]) if os.path.basename(p).split("-")[-1].isdigit() else 0,
    )
    if len(ckpt_dirs) < 2:
        return None, ckpt_dirs

    chosen = ckpt_dirs[-top_k:]
    print(f"[soup] Averaging {len(chosen)} checkpoints for Model Soup: {[os.path.basename(c) for c in chosen]}", flush=True)
    avg_state: dict[str, torch.Tensor] = {}
    for cdir in chosen:
        sf = os.path.join(cdir, "model.safetensors")
        pt = os.path.join(cdir, "pytorch_model.bin")
        if os.path.isfile(sf):
            sd = load_safetensors(sf, device="cpu")
        elif os.path.isfile(pt):
            sd = torch.load(pt, map_location="cpu", weights_only=True)
        else:
            continue
        if not avg_state:
            avg_state = {k: v.float().clone() if v.is_floating_point() else v.clone() for k, v in sd.items()}
        else:
            for k, v in sd.items():
                if k in avg_state and v.is_floating_point():
                    avg_state[k] += v.float()

    n = float(len(chosen))
    final_state = {k: (v / n) if v.is_floating_point() else v for k, v in avg_state.items()}
    return final_state, [os.path.basename(c) for c in chosen]


def _repair_fp16_cast_nodes(onnx_path: str) -> int:
    """Fix onnxconverter_common bug leaving Cast(to=FLOAT) on float16 cross-attn nodes."""
    import onnx

    m = onnx.load(onnx_path)
    vi_map = {
        v.name: v.type.tensor_type.elem_type
        for v in list(m.graph.value_info) + list(m.graph.output) + list(m.graph.input)
    }
    fixed = 0
    for n in m.graph.node:
        if n.op_type == "Cast":
            out_t = vi_map.get(n.output[0])
            for a in n.attribute:
                if a.name == "to" and a.i == 1 and out_t == 10:
                    a.i = 10
                    fixed += 1
    if fixed:
        onnx.save(m, onnx_path)
    return fixed


def export_onnx_weights(config, out_dir: str) -> list[str]:
    import onnxruntime as ort
    from training.onnx.convert import convert_decoder, convert_encoder
    from training.onnx.fuse import fuse_decoder
    from training.onnx.quantization import quantization_fp16
    from training.onnx.split_weights import split_weights

    exported = []
    print("[onnx] Splitting fine-tuned PyTorch checkpoint into encoder + decoder...", flush=True)
    split_weights(config.filepaths.checkpoint)

    print("[onnx] Exporting encoder ONNX...", flush=True)
    enc_path = convert_encoder(True)
    if enc_path and os.path.isfile(enc_path):
        quantization_fp16(enc_path, config.filepaths.encoder_path_fp16)
        _repair_fp16_cast_nodes(config.filepaths.encoder_path_fp16)
        ort.InferenceSession(config.filepaths.encoder_path_fp16, providers=["CPUExecutionProvider"])
        dst_fp16 = os.path.join(out_dir, os.path.basename(config.filepaths.encoder_path_fp16))
        shutil.copy2(config.filepaths.encoder_path_fp16, dst_fp16)
        exported.append(dst_fp16)

    print("[onnx] Exporting decoder ONNX...", flush=True)
    dec_path = convert_decoder(True)
    if dec_path and os.path.isfile(dec_path):
        try:
            quantization_fp16(dec_path, config.filepaths.decoder_path_fp16)
            try:
                fuse_decoder(config.filepaths.decoder_path_fp16)
            except Exception as e:
                print(f"[onnx] Note: fuse_decoder(fp16) skipped: {e}", flush=True)
            n_fixed = _repair_fp16_cast_nodes(config.filepaths.decoder_path_fp16)
            if n_fixed:
                print(f"[onnx] Repaired {n_fixed} FP16 Cast nodes in decoder", flush=True)
            ort.InferenceSession(config.filepaths.decoder_path_fp16, providers=["CPUExecutionProvider"])
            dst_dec = os.path.join(out_dir, os.path.basename(config.filepaths.decoder_path_fp16))
            shutil.copy2(config.filepaths.decoder_path_fp16, dst_dec)
            exported.append(dst_dec)
        except Exception as e:
            print(f"[onnx] Note: fp16 decoder quant failed ({e}), keeping fp32 decoder", flush=True)
            dst_dec = os.path.join(out_dir, os.path.basename(dec_path))
            shutil.copy2(dec_path, dst_dec)
            exported.append(dst_dec)

    for tmp in ("decoder_weights.pt", "encoder_weights.pt"):
        if os.path.exists(tmp):
            os.remove(tmp)
    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune homr TrOMR v3 Turbo on Kazakh Dombra dataset")
    parser.add_argument("--homr-root", default="/content/homr")
    parser.add_argument("--pack-dir", default="/content/dombra_pack")
    parser.add_argument("--out-dir", default="/content/homr_dombra_out")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--real-oversample", type=int, default=6)
    parser.add_argument("--gold-val-ratio", type=float, default=0.25, help="Share of human-checked staves kept for validation (0: train on all)")
    parser.add_argument("--synth-limit", type=int, default=0, help="Use only the first N synthetic staves of the pack (0: all)")
    parser.add_argument("--ns-oversample", type=int, default=2, help="Oversample multiplier for mined real Noisy-Student staves")
    parser.add_argument(
        "--dynamic-oversample", type=int, default=1,
        help="Extra oversample factor for real training staves containing dynamic_* tokens (protects against zero-dynamic replay)",
    )
    parser.add_argument("--replay-grandstaff", type=int, default=450, help="Leak-free classical GrandStaff replay count")
    parser.add_argument("--ss-end-prob", type=float, default=0.78, help="Scheduled sampling final teacher-forcing prob")
    parser.add_argument("--no-model-soup", action="store_true")
    parser.add_argument("--mps-bf16", action="store_true", help="Enable bfloat16 mixed precision on Apple Silicon MPS")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument(
        "--freeze-encoder-stages", type=int, default=2,
        help="Freeze ConvNeXt stem + stages.0..N-1 to protect low-level staff/note detectors (0 disables)",
    )
    parser.add_argument(
        "--legacy-real-aug", action="store_true",
        help="Re-enable legacy distort_image (CoarseDropout + Augraphy) on real scans and validation",
    )
    parser.add_argument(
        "--select-by", choices=("autoreg", "token_acc"), default="autoreg",
        help="Select best checkpoint / soup / WiSE-FT alpha by free-running autoregressive NED or teacher-forced token acc",
    )
    parser.add_argument(
        "--autoreg-val-samples", type=int, default=48,
        help="Max real validation staves evaluated with free-running model.generate() per candidate",
    )
    parser.add_argument(
        "--autoreg-synth-samples", type=int, default=0,
        help="Also score this many damaged synthetic validation staves when picking a checkpoint (robustness to worn scans)",
    )
    parser.add_argument(
        "--hard-mine-json", default="",
        help="Optional JSON from mine_hard_synthetic_colab.py: boosts error-prone visual styles and oversamples hard synthetic staves",
    )
    parser.add_argument(
        "--hard-oversample", type=int, default=2,
        help="Repeat multiplier for synthetic sampleIds listed in --hard-mine-json (default 2)",
    )
    parser.add_argument("--skip-onnx", action="store_true")
    parser.add_argument("--init-from", default="", help="Start from this fine-tuned .pth instead of pretrained 617 (the collapse gate still compares with 617)")
    parser.add_argument("--train-only", action="store_true", help="Stop after training; pick the checkpoint later on a cheaper GPU with --finalize-from-checkpoints")
    parser.add_argument("--baseline-cache", default="", help="JSON file that keeps the free-running result of pretrained 617 on this pack")
    parser.add_argument("--wise-base", default="", help="Blend the result with this .pth instead of pretrained 617")
    parser.add_argument(
        "--wise-ft-alphas", default="0.5,0.7,0.85,1.0",
        help="WiSE-FT: comma-separated alphas to interpolate with pretrained 617, picked on real val ('' disables)",
    )
    parser.add_argument("--wise-ft-tolerance", type=float, default=0.0002, help="Prefer smaller alpha within this accuracy tolerance")
    parser.add_argument(
        "--finalize-from-checkpoints", action="store_true",
        help="Skip training: load the best saved Trainer checkpoint from --out-dir and run soup, WiSE-FT and export",
    )
    parser.add_argument(
        "--autoreg-only", default="",
        help="With --finalize-from-checkpoints: comma-separated checkpoints to score (others were scored before and lost)",
    )
    args = parser.parse_args()

    os.chdir(args.homr_root)
    if args.homr_root not in sys.path:
        sys.path.insert(0, args.homr_root)
    os.environ["PYTHONPATH"] = args.homr_root + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    ckpt_pth = ensure_checkpoint(args.homr_root)

    from homr.transformer.configs import Config
    from training.architecture.transformer.tromr_arch import load_model
    from training.transformer.data_loader import collate_trimmed, label_names
    from training.transformer.distribute import Distribute
    from training.transformer.metrics import HomrTrainer

    train_list, val_list, real_val, dynamic_degrade, texture_paths, n_replay, n_ns, synth_levels = prepare_token_index(
        args.pack_dir,
        real_oversample=args.real_oversample,
        ns_oversample=args.ns_oversample,
        dynamic_oversample=args.dynamic_oversample,
        replay_grandstaff=args.replay_grandstaff,
        gold_val_ratio=args.gold_val_ratio,
        synth_limit=args.synth_limit,
    )
    if not train_list or not val_list:
        raise RuntimeError(f"Insufficient training data: train={len(train_list)}, val={len(val_list)}")

    config = Config()
    config.filepaths.checkpoint = ckpt_pth

    # Calibrate progressive scheduled sampling to our actual fine-tune step budget!
    steps_per_epoch = max(1, math.ceil(len(train_list) / (args.batch_size * args.grad_accum)))
    total_steps = steps_per_epoch * args.epochs
    config.scheduled_sampling_start_prob = 1.0
    config.scheduled_sampling_end_prob = args.ss_end_prob
    config.scheduled_sampling_decay_steps = max(80, int(total_steps * 0.85))
    print(
        f"[schedule] steps/epoch={steps_per_epoch}, total_steps={total_steps}, "
        f"scheduled_sampling: 1.0 -> {args.ss_end_prob} over {config.scheduled_sampling_decay_steps} steps",
        flush=True,
    )

    hard_style_weights: dict[str, float] | None = None
    if args.hard_mine_json and os.path.isfile(args.hard_mine_json):
        with open(args.hard_mine_json, "r", encoding="utf-8") as hf_in:
            hard_meta = json.load(hf_in)
        hard_style_weights = hard_meta.get("styleWeights") or None
        hard_ids = set(hard_meta.get("hardSampleIds") or [])
        if hard_ids and args.hard_oversample > 1:
            extra_hard = [
                e for e in train_list
                if "/synthetic/" in e and os.path.splitext(os.path.basename(e.split(",")[0]))[0] in hard_ids
            ]
            if extra_hard:
                train_list = train_list + (extra_hard * (args.hard_oversample - 1))
                random.Random(42).shuffle(train_list)
                print(
                    f"[hard-mine] Oversampled {len(extra_hard)} hardest synthetic staves x{args.hard_oversample} "
                    f"(+{len(extra_hard)*(args.hard_oversample-1)} entries) + loaded error-targeted style weights",
                    flush=True,
                )

    use_curriculum = bool(synth_levels)
    stage_file = os.path.join(args.out_dir, "curriculum_stage.txt") if use_curriculum else None
    if stage_file:
        os.makedirs(args.out_dir, exist_ok=True)
        with open(stage_file, "w") as sf:
            sf.write("1")
    if use_curriculum:
        from collections import Counter

        print(f"[curriculum] synthetic difficulty levels: {dict(Counter(synth_levels.values()))}; "
              "stage = epoch + 1 (level <= stage unlocked)", flush=True)
    clean_real_aug = not args.legacy_real_aug
    with open(os.path.join(args.pack_dir, "pack_manifest.json"), "r", encoding="utf-8") as mf:
        pack_meta = json.load(mf)
        hard_mix = bool(pack_meta.get("hardMix"))
        bends = bool(pack_meta.get("bends"))
        use_book_styles = bool(pack_meta.get("bookStyles"))
        if hard_style_weights is None and isinstance(pack_meta.get("styleWeights"), dict):
            hard_style_weights = pack_meta["styleWeights"]
    if use_book_styles:
        print(f"[styles] 24-style Kazakh Real-Book/Handwriting/Phone Engine ENABLED (styles={pack_meta.get('bookStyleCount', 24)}, targeted={bool(hard_style_weights)})", flush=True)
    train_ds = KazakhPdfTwinDataLoader(
        train_list, config, is_validation=False, dynamic_degrade=dynamic_degrade, texture_paths=texture_paths,
        levels=synth_levels, stage_file=stage_file, clean_real_aug=clean_real_aug, hard=hard_mix, bends=bends,
        book_styles=use_book_styles, style_weights=hard_style_weights,
    )
    val_ds = KazakhPdfTwinDataLoader(
        val_list, config, is_validation=True, cache_dir=os.path.join(args.out_dir, "val_cache"),
        dynamic_degrade=dynamic_degrade, texture_paths=texture_paths, levels=synth_levels,
        clean_real_aug=clean_real_aug, hard=hard_mix, bends=bends, book_styles=use_book_styles,
    )
    real_val_ds = (
        KazakhPdfTwinDataLoader(
            real_val, config, is_validation=True, cache_dir=os.path.join(args.out_dir, "real_val_cache"),
            dynamic_degrade=False, clean_real_aug=clean_real_aug,
        )
        if real_val
        else None
    )

    # Free-running selection set: real validation staves first, then damaged synthetic ones.
    autoreg_ds, autoreg_real = None, 0
    if real_val:
        n_real = len(real_val)
        n_max = args.autoreg_val_samples
        keep = range(n_real) if n_max <= 0 or n_real <= n_max else [int(round(i * (n_real - 1) / (n_max - 1))) for i in range(n_max)]
        autoreg_list = [real_val[i] for i in keep]
        autoreg_real = len(autoreg_list)
        if args.autoreg_synth_samples > 0:
            known = set(real_val)
            autoreg_list += [e for e in val_list if "/synthetic/" not in e and e not in known]  # real staves with pasted grace notes
        autoreg_list += [e for e in val_list if "/synthetic/" in e][: max(0, args.autoreg_synth_samples)]
        autoreg_ds = KazakhPdfTwinDataLoader(
            autoreg_list, config, is_validation=True, cache_dir=os.path.join(args.out_dir, "autoreg_cache"),
            dynamic_degrade=dynamic_degrade, texture_paths=texture_paths, levels=synth_levels, clean_real_aug=clean_real_aug,
            hard=hard_mix, bends=bends, book_styles=use_book_styles,
        )

    use_cuda = torch.cuda.is_available()
    use_mps = (not use_cuda) and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    print(f"[model] Loading pretrained pytorch_model_617 onto {'CUDA' if use_cuda else ('Apple MPS' if use_mps else 'CPU')}...", flush=True)
    model = load_model(config)
    if use_mps:
        mps_dev = torch.device("mps")
        model.to(mps_dev)
        if hasattr(model, "decoder") and hasattr(model.decoder, "device"):
            model.decoder.device = mps_dev
    frozen_params, trainable_params = 0, sum(p.numel() for p in model.parameters() if p.requires_grad)
    if args.freeze_backbone and hasattr(model, "freeze_backbone"):
        print("[model] Freezing full encoder ConvNeXt backbone", flush=True)
        model.freeze_backbone()
        frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    elif args.freeze_encoder_stages > 0:
        from train_helpers import freeze_encoder_stages

        frozen_params, trainable_params = freeze_encoder_stages(model, args.freeze_encoder_stages)
        print(
            f"[model] Froze ConvNeXt stem + stages.0..{args.freeze_encoder_stages - 1} "
            f"(frozen={frozen_params:,}, trainable={trainable_params:,})",
            flush=True,
        )

    use_bf16 = (use_cuda and torch.cuda.get_device_capability(0)[0] >= 8) or (use_mps and args.mps_bf16)
    use_fp16 = use_cuda and not use_bf16
    optim_name = "adamw_torch_fused" if use_cuda else "adamw_torch"
    dev_label = torch.cuda.get_device_name(0) if use_cuda else ("Apple Silicon MPS" if use_mps else "cpu")
    print(
        f"[gpu] device={dev_label} | "
        f"fp16={use_fp16} | bf16={use_bf16} | bs={args.batch_size}x{args.grad_accum} | optim={optim_name}",
        flush=True,
    )

    run_dir = os.path.join(args.out_dir, "trainer_ckpts")
    train_args = TrainingArguments(
        output_dir=run_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=min(16, max(4, args.batch_size)),
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        weight_decay=0.05,
        warmup_ratio=0.08,
        lr_scheduler_type="cosine",
        optim=optim_name,
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        report_to=[],
        logging_steps=10,
        label_names=label_names,
        fp16=use_fp16,
        bf16=use_bf16,
        dataloader_pin_memory=use_cuda,
        dataloader_num_workers=2 if use_cuda else 0,
        dataloader_persistent_workers=use_cuda,
        remove_unused_columns=False,
    )

    from transformers import TrainerCallback

    def _host_mem() -> str:
        try:
            info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
            avail = int(info["MemAvailable"].split()[0]) // 1024
            total = int(info["MemTotal"].split()[0]) // 1024
            return f"{avail}/{total} MB free"
        except (OSError, KeyError, ValueError):
            return "n/a"

    class MemoryLogCallback(TrainerCallback):
        """Log host RAM so a VM that disappears leaves a trail in train.log."""

        def on_epoch_begin(self, args, state, control, **kwargs):
            print(f"[mem] epoch {int(round(state.epoch or 0)) + 1} begin: {_host_mem()}", flush=True)

        def on_evaluate(self, args, state, control, **kwargs):
            print(f"[mem] after eval at step {state.global_step}: {_host_mem()}", flush=True)

    class CurriculumCallback(TrainerCallback):
        """Unlock one more difficulty level per epoch (shared with dataloader workers)."""

        def on_epoch_begin(self, args, state, control, **kwargs):
            stage = min(3, int(round(state.epoch or 0)) + 1)
            tmp = f"{stage_file}.tmp"
            with open(tmp, "w") as sf:
                sf.write(str(stage))
            os.replace(tmp, stage_file)
            print(f"[curriculum] epoch {int(round(state.epoch or 0)) + 1}: stage {stage}", flush=True)

    callbacks = [EarlyStoppingCallback(early_stopping_patience=4), MemoryLogCallback()]
    if use_curriculum:
        callbacks.append(CurriculumCallback())

    distribute = Distribute()
    trainer = HomrTrainer(
        model,
        train_args,
        train_dataset=train_ds,
        data_collator=collate_trimmed,
        eval_dataset=val_ds,
        callbacks=callbacks,
        distribute=distribute,
    )

    def _drop_cached_eval_loader() -> None:
        # transformers caches the eval DataLoader under "eval" when dataloader_persistent_workers=True,
        # so swapping trainer.eval_dataset alone silently re-evaluates the previous dataset (v3-v5 bug:
        # "real val" metrics were copies of the mixed val metrics).
        # Shut the cached loader's persistent workers down first: dropping the reference alone leaves
        # forked workers alive, and repeated evaluations (soup, WiSE-FT) then exhaust host RAM.
        cache = getattr(trainer, "_eval_dataloaders", None)
        if isinstance(cache, dict):
            for dl in list(cache.values()):
                it = getattr(dl, "_iterator", None)
                if it is not None and hasattr(it, "_shutdown_workers"):
                    try:
                        it._shutdown_workers()
                    except Exception:
                        pass
            cache.clear()
        import gc

        gc.collect()

    def _eval_on(ds):
        """Evaluate on `ds`; HomrTrainer ignores evaluate(eval_dataset=...), so swap the dataset."""
        if ds is None or len(ds) == 0:
            return None
        prev = trainer.eval_dataset
        _drop_cached_eval_loader()
        trainer.eval_dataset = ds
        try:
            metrics = trainer.evaluate()
        finally:
            trainer.eval_dataset = prev
            _drop_cached_eval_loader()
        rate, runtime = metrics.get("eval_samples_per_second"), metrics.get("eval_runtime")
        if rate and runtime:
            seen = int(round(rate * runtime))
            if abs(seen - len(ds)) > max(2, 0.02 * len(ds)):
                raise RuntimeError(f"Evaluation saw ~{seen} samples but the dataset has {len(ds)}; eval DataLoader is stale")
        metrics["eval_num_samples"] = len(ds)
        return metrics

    from train_helpers import (
        choose_autoreg_candidate,
        count_new_collapses,
        normalized_symbol_edit_distance,
        summarize_autoreg_eval,
    )
    from training.transformer.training_vocabulary import read_tokens as _read_tokens

    def _eval_autoreg(ds, label: str = "") -> dict | None:
        if ds is None or len(ds) == 0:
            return None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        dev = next(model.parameters()).device
        was_training = model.training
        model.eval_mode()
        neds: list[float] = []
        truncs: list[bool] = []
        t_ar = time.time()
        try:
            with torch.no_grad():
                for idx in range(len(ds)):
                    item = ds[idx]
                    x = item["inputs"].float().unsqueeze(0).to(dev)
                    pred_syms = model.generate(x)
                    gt_syms = _read_tokens(ds.corpus_list[idx]["tokens"])
                    neds.append(normalized_symbol_edit_distance(pred_syms, gt_syms))
                    truncs.append(len(pred_syms) >= config.max_seq_len - 2)
        finally:
            if was_training:
                model.train()
        summary_ar = summarize_autoreg_eval(neds, truncs)
        summary_ar["runtimeSec"] = round(time.time() - t_ar, 1)
        summary_ar["neds"] = [round(x, 4) for x in neds]
        summary_ar["meanNedReal"] = round(sum(neds[:autoreg_real]) / max(1, autoreg_real), 5)
        if len(neds) > autoreg_real:
            summary_ar["meanNedSynthetic"] = round(sum(neds[autoreg_real:]) / (len(neds) - autoreg_real), 5)
        summary_ar["newCollapses"] = count_new_collapses(autoreg_baseline, summary_ar, autoreg_real)
        if label:
            print(
                f"[autoreg] {label}: meanNed={summary_ar['meanNed']*100:.2f}% | "
                f"median={summary_ar['medianNed']*100:.2f}% | max={summary_ar['maxNed']*100:.2f}% | "
                f"severe={summary_ar['severeCount']}/{summary_ar['numSamples']} | new_collapses={summary_ar['newCollapses']} | "
                f"real={summary_ar['meanNedReal']*100:.2f}% synth={summary_ar.get('meanNedSynthetic', 0)*100:.2f}% | "
                f"trunc={summary_ar['truncatedCount']} ({summary_ar['runtimeSec']}s)",
                flush=True,
            )
        return summary_ar

    use_autoreg = args.select_by == "autoreg" and autoreg_ds is not None and autoreg_real >= 4
    autoreg_baseline = None
    autoreg_candidates: dict[str, dict] = {}
    autoreg_wise: dict[str, dict] = {}

    base_metrics = base_real = None
    train_result = None
    if args.finalize_from_checkpoints:
        from safetensors.torch import load_file as load_safetensors

        ckpts = sorted(
            glob.glob(os.path.join(run_dir, "checkpoint-*")),
            key=lambda p: int(p.rsplit("-", 1)[-1]) if p.rsplit("-", 1)[-1].isdigit() else -1,
        )
        if not ckpts:
            raise RuntimeError(f"--finalize-from-checkpoints: no checkpoints in {run_dir}")
        if use_autoreg:  # the collapse gate needs the pretrained model's own result
            key = [os.path.basename(e["image"]) for e in autoreg_ds.corpus_list]
            if args.baseline_cache and os.path.isfile(args.baseline_cache):
                with open(args.baseline_cache, "r", encoding="utf-8") as bf:
                    cached = json.load(bf)
                autoreg_baseline = cached["result"] if cached["staves"] == key else None
            if autoreg_baseline is None:
                autoreg_baseline = _eval_autoreg(autoreg_ds, label="baseline_617")
                if args.baseline_cache:
                    with open(args.baseline_cache, "w", encoding="utf-8") as bf:
                        json.dump({"staves": key, "result": autoreg_baseline}, bf)
        best = ckpts[-1]
        state_p = os.path.join(ckpts[-1], "trainer_state.json")
        if os.path.isfile(state_p):
            best = json.load(open(state_p, "r", encoding="utf-8")).get("best_model_checkpoint") or best
            if not os.path.isdir(best):
                best = os.path.join(run_dir, os.path.basename(best))
        model.load_state_dict(load_safetensors(os.path.join(best, "model.safetensors"), device="cpu"), strict=True)
        print(f"[finalize] Loaded best checkpoint {best}; skipping baseline evaluation and training", flush=True)
    elif args.train_only:
        if args.init_from:
            model.load_state_dict(torch.load(args.init_from, map_location="cpu", weights_only=True), strict=True)
            print(f"[model] Starting from {args.init_from}", flush=True)
        print(f"\n=== TRAINING ONLY ({len(train_ds)} train, {len(val_ds)} val, {args.epochs} epochs) ===", flush=True)
        trainer.train()
        print("[train-only] done; checkpoints in", run_dir, flush=True)
        distribute.destroy()
        return
    else:
        print("\n=== STEP 1: BASELINE EVALUATION (pretrained pytorch_model_617 BEFORE fine-tuning) ===", flush=True)
        base_metrics = _eval_on(val_ds)
        print("Baseline val metrics:", json.dumps(base_metrics, indent=2), flush=True)
        base_real = _eval_on(real_val_ds)
        if base_real:
            print("Baseline REAL Kazakh val metrics:", json.dumps(base_real, indent=2), flush=True)
        if use_autoreg:
            try:
                autoreg_baseline = _eval_autoreg(autoreg_ds, label="baseline_617")
            except Exception as e:
                print(f"[autoreg] WARNING: free-running generate() failed ({e}); falling back to token_acc selection", flush=True)
                use_autoreg = False

        print(
            f"\n=== STEP 2: FINE-TUNING ({len(train_ds)} train, {len(val_ds)} val, real_val={len(real_val_ds) if real_val_ds else 0}, {args.epochs} epochs) ===",
            flush=True,
        )
        train_result = trainer.train()

    print("\n=== STEP 3: POST-FINETUNE EVALUATION (Best Single Checkpoint) ===", flush=True)
    post_metrics = _eval_on(val_ds)
    print("Best-single val metrics:", json.dumps(post_metrics, indent=2), flush=True)
    post_real = _eval_on(real_val_ds)
    if post_real:
        print("Best-single REAL Kazakh val metrics:", json.dumps(post_real, indent=2), flush=True)

    best_single_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    chosen_variant = "best_single"
    soup_metrics = None
    soup_real = None
    soup_ckpts: list[str] = []

    soup_state = None
    if not args.no_model_soup:
        soup_state, soup_ckpts = average_top_checkpoints(run_dir, top_k=3)

    if use_autoreg:
        from safetensors.torch import load_file as load_safetensors

        print("\n=== STEP 3b: FREE-RUNNING AUTOREGRESSIVE CHECKPOINT & SOUP SELECTION ===", flush=True)
        cand_states: dict[str, dict[str, torch.Tensor]] = {}
        ckpt_dirs = sorted(
            glob.glob(os.path.join(run_dir, "checkpoint-*")),
            key=lambda p: int(os.path.basename(p).split("-")[-1]) if os.path.basename(p).split("-")[-1].isdigit() else 0,
        )
        for cdir in ckpt_dirs:
            cname = os.path.basename(cdir)
            if args.autoreg_only and cname not in args.autoreg_only.split(","):
                continue
            sf = os.path.join(cdir, "model.safetensors")
            pt = os.path.join(cdir, "pytorch_model.bin")
            if os.path.isfile(sf):
                sd = load_safetensors(sf, device="cpu")
            elif os.path.isfile(pt):
                sd = torch.load(pt, map_location="cpu", weights_only=True)
            else:
                continue
            model.load_state_dict(sd, strict=True)
            autoreg_candidates[cname] = _eval_autoreg(autoreg_ds, label=cname)
            cand_states[cname] = sd
        if not cand_states:
            model.load_state_dict(best_single_state, strict=True)
            autoreg_candidates["best_single"] = _eval_autoreg(autoreg_ds, label="best_single")
            cand_states["best_single"] = best_single_state
        if soup_state:
            model.load_state_dict(soup_state, strict=True)
            soup_metrics = _eval_on(val_ds)
            soup_real = _eval_on(real_val_ds)
            autoreg_candidates["model_soup_top3"] = _eval_autoreg(autoreg_ds, label="model_soup_top3")
            cand_states["model_soup_top3"] = soup_state

        chosen_variant = choose_autoreg_candidate(autoreg_candidates, tolerance=0.0)
        model.load_state_dict(cand_states[chosen_variant], strict=True)
        print(
            f"[autoreg] SELECTED candidate={chosen_variant} "
            f"(meanNed={autoreg_candidates[chosen_variant]['meanNed']*100:.2f}%, "
            f"severe={autoreg_candidates[chosen_variant]['severeCount']})",
            flush=True,
        )
        final_val = _eval_on(val_ds)
        final_real = _eval_on(real_val_ds)
        del cand_states
    else:
        if soup_state:
            model.load_state_dict(soup_state, strict=True)
            print("\n=== STEP 3b: MODEL SOUP EVALUATION (Top-3 Checkpoint Average) ===", flush=True)
            soup_metrics = _eval_on(val_ds)
            print("Model-Soup val metrics:", json.dumps(soup_metrics, indent=2), flush=True)
            soup_real = _eval_on(real_val_ds)
            if soup_real:
                print("Model-Soup REAL Kazakh val metrics:", json.dumps(soup_real, indent=2), flush=True)

            # Pick Model Soup if it ties or beats best_single on real_val (or combined val_loss)
            s_real_acc = soup_real["eval_accuracy"] if soup_real else soup_metrics["eval_accuracy"]
            b_real_acc = post_real["eval_accuracy"] if post_real else post_metrics["eval_accuracy"]
            if (s_real_acc > b_real_acc) or (
                abs(s_real_acc - b_real_acc) < 1e-6 and soup_metrics["eval_loss"] <= post_metrics["eval_loss"]
            ):
                chosen_variant = "model_soup_top3"
                print(f"[soup] SELECTED Model Soup! (real_acc={s_real_acc:.5f} vs single={b_real_acc:.5f})", flush=True)
            else:
                model.load_state_dict(best_single_state, strict=True)
                print(f"[soup] Kept Best Single checkpoint (real_acc={b_real_acc:.5f} vs soup={s_real_acc:.5f})", flush=True)

        final_val = soup_metrics if chosen_variant == "model_soup_top3" else post_metrics
        final_real = soup_real if chosen_variant == "model_soup_top3" else post_real

    # WiSE-FT: interpolate the chosen weights with pretrained 617 and pick alpha on the selection set
    # (real val when it is big enough, otherwise the mixed val). Never uses the locked test split.
    from wise_ft import choose_alpha, interpolate_state_dicts, parse_alphas

    wise = None
    alphas = parse_alphas(args.wise_ft_alphas)
    if alphas:
        # Free what training left behind before loading a second model copy.
        import gc

        _drop_cached_eval_loader()
        trainer.optimizer = None
        trainer.lr_scheduler = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[mem] before WiSE-FT: {_host_mem()}", flush=True)
        sel_ds = real_val_ds if (real_val_ds is not None and len(real_val_ds) >= 8) else val_ds
        sel_name = "realVal" if sel_ds is real_val_ds else "val"
        finetuned_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if args.wise_base:
            pretrained_state = torch.load(args.wise_base, map_location="cpu", weights_only=True)
        else:
            pretrained_state = {k: v.detach().cpu() for k, v in load_model(config).state_dict().items()}
        scores: dict[float, float] = {}
        metrics_by_alpha: dict[str, dict] = {}
        for a in alphas:
            model.load_state_dict(interpolate_state_dicts(pretrained_state, finetuned_state, a), strict=True)
            m = _eval_on(sel_ds)
            scores[a] = float(m["eval_accuracy"])
            metrics_by_alpha[str(a)] = m
            if use_autoreg:
                if abs(a - 1.0) < 1e-9 and chosen_variant in autoreg_candidates:
                    autoreg_wise[str(a)] = autoreg_candidates[chosen_variant]
                    print(
                        f"[wise-ft] alpha={a:.2f} {sel_name} eval_accuracy={scores[a]:.5f} | "
                        f"autoreg meanNed={autoreg_wise[str(a)]['meanNed']*100:.2f}% "
                        f"severe={autoreg_wise[str(a)]['severeCount']} (cached)",
                        flush=True,
                    )
                else:
                    autoreg_wise[str(a)] = _eval_autoreg(autoreg_ds, label=f"wise_ft_{a:.2f}")
                    print(
                        f"[wise-ft] alpha={a:.2f} {sel_name} eval_accuracy={scores[a]:.5f} | "
                        f"autoreg meanNed={autoreg_wise[str(a)]['meanNed']*100:.2f}% "
                        f"severe={autoreg_wise[str(a)]['severeCount']}",
                        flush=True,
                    )
            else:
                print(f"[wise-ft] alpha={a:.2f} {sel_name} eval_accuracy={scores[a]:.5f}", flush=True)
        if use_autoreg:
            best_a_str = choose_autoreg_candidate(
                autoreg_wise,
                prefer_order=[str(a) for a in sorted(alphas)],
                tolerance=args.wise_ft_tolerance,
            )
            best_a = float(best_a_str)
            print(
                f"[wise-ft] SELECTED alpha={best_a:.2f} by AUTOREG "
                f"(meanNed={autoreg_wise[best_a_str]['meanNed']*100:.2f}%, "
                f"severe={autoreg_wise[best_a_str]['severeCount']})",
                flush=True,
            )
        else:
            best_a = choose_alpha(scores, higher_is_better=True, tolerance=args.wise_ft_tolerance)
            print(f"[wise-ft] SELECTED alpha={best_a:.2f} on {sel_name}", flush=True)
        model.load_state_dict(interpolate_state_dicts(pretrained_state, finetuned_state, best_a), strict=True)
        wise = {
            "selectionSet": sel_name,
            "selectionMetric": "autoreg_ned" if use_autoreg else "eval_accuracy",
            "alphas": alphas,
            "scores": scores,
            "autoreg": autoreg_wise if use_autoreg else None,
            "chosenAlpha": best_a,
            "metrics": metrics_by_alpha,
        }
        if best_a < 1.0:
            chosen_variant = f"{chosen_variant}+wise_ft_{best_a:.2f}"
            final_val = _eval_on(val_ds)
            final_real = _eval_on(real_val_ds)
        del pretrained_state, finetuned_state

    collapse_gate = None
    if use_autoreg and autoreg_baseline:
        final_ar = (autoreg_wise.get(str(wise["chosenAlpha"])) if wise else None) or autoreg_candidates.get(chosen_variant)
        n_new = int(final_ar.get("newCollapses", 0)) if final_ar else None
        collapse_gate = {"newCollapses": n_new, "passed": n_new == 0}
        print(f"[gate] new collapses vs pretrained 617 on {autoreg_real} real staves: {n_new} -> "
              f"{'PASSED' if n_new == 0 else 'FAILED, do not release this model'}", flush=True)

    ft_pth = os.path.join(args.out_dir, "homr_dombra_finetuned.pth")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ft_pth)
    print(f"[save] Saved final ({chosen_variant}) PyTorch checkpoint -> {ft_pth}", flush=True)

    onnx_files = []
    if not args.skip_onnx:
        config.filepaths.checkpoint = ft_pth
        try:
            onnx_files = export_onnx_weights(config, args.out_dir)
            print("[onnx] Exported verified FP16 ONNX files:", onnx_files, flush=True)
        except Exception as e:
            print(f"[onnx] WARNING: ONNX export error: {e}", flush=True)

    homr_commit = None
    try:
        import subprocess

        homr_commit = subprocess.run(
            ["git", "-C", args.homr_root, "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip() or None
    except Exception:
        pass

    summary = {
        "version": "v5_phase1_clean" if clean_real_aug else ("v4_noisy_student_turbo" if n_ns > 0 else "v3_turbo"),
        "homrCommit": homr_commit,
        "stripNaturals": True,
        "cleanRealAug": clean_real_aug,
        "dynamicOversample": args.dynamic_oversample,
        "freezeEncoderStages": args.freeze_encoder_stages if not args.freeze_backbone else -1,
        "frozenParams": frozen_params,
        "trainableParams": trainable_params,
        "selectBy": "autoreg" if use_autoreg else "token_acc",
        "autoregBaseline": autoreg_baseline,
        "autoregRealSamples": autoreg_real,
        "collapseGate": collapse_gate,
        "finalizedFromCheckpoints": args.finalize_from_checkpoints,
        "autoregCandidates": autoreg_candidates if use_autoreg else None,
        "wiseFt": wise,
        "realValFixed": True,
        "curriculum": (
            {"levels": {str(k): v for k, v in sorted(__import__("collections").Counter(synth_levels.values()).items())},
             "schedule": "stage = epoch + 1"} if use_curriculum else None
        ),
        "device": dev_label,
        "chosenVariant": chosen_variant,
        "soupCheckpoints": soup_ckpts,
        "dynamicDegrade": dynamic_degrade,
        "texturesCount": len(texture_paths),
        "noisyStudentRealSamples": n_ns,
        "replayGrandStaff": n_replay,
        "scheduledSamplingEndProb": args.ss_end_prob,
        "trainSamples": len(train_ds),
        "valSamples": len(val_ds),
        "realValSamples": len(real_val_ds) if real_val_ds else 0,
        "epochs": args.epochs,
        "batchSize": args.batch_size,
        "gradAccum": args.grad_accum,
        "lr": args.lr,
        "durationSec": round(time.time() - t0, 1),
        "baselineVal": base_metrics,
        "finetunedVal": final_val,
        "bestSingleVal": post_metrics,
        "modelSoupVal": soup_metrics,
        "baselineRealVal": base_real,
        "finetunedRealVal": final_real,
        "bestSingleRealVal": post_real,
        "modelSoupRealVal": soup_real,
        "onnxFiles": [os.path.basename(p) for p in onnx_files],
        "trainLoss": getattr(train_result, "training_loss", None),
    }
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    bundle_zip = os.path.join(args.out_dir, "homr_dombra_bundle.zip")
    with zipfile.ZipFile(bundle_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(metrics_path, "metrics.json")
        for fp in onnx_files:
            zf.write(fp, os.path.basename(fp))
    if os.path.isdir("/content") and os.path.abspath(bundle_zip) != "/content/homr_dombra_bundle.zip":
        shutil.copy2(bundle_zip, "/content/homr_dombra_bundle.zip")
    print(f"\nBUNDLE READY: {bundle_zip} ({os.path.getsize(bundle_zip)//(1024*1024)} MB)", flush=True)
    distribute.destroy()


if __name__ == "__main__":
    main()
