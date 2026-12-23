#!/usr/bin/env python3
"""
Pure, unit-testable helpers for clean Kazakh Dombra TrOMR fine-tuning (Phase 1 fixes):
  1. Light real-scan augmentation (no CoarseDropout holes, no double Augraphy, no fake text).
  2. Selective ConvNeXt stage freezing (`stem` + `stages.0..N-1`) to preserve low-level staff/note detectors.
  3. Free-running autoregressive validation scoring (normalized symbol edit distance + collapse count)
     and candidate/WiSE-FT selection.
"""

from __future__ import annotations

import random
import statistics
from typing import Any

import numpy as np

SPECIAL_RHYTHMS = frozenset({"PAD", "BOS", "EOS", "[PAD]", "[BOS]", "[EOS]"})


def light_real_scan_augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """
    Light, musically faithful augmentation for already-scanned real Kazakh PDFs.
    Avoids CoarseDropout note erasures, text injection, heavy camera warp, and double Augraphy.
    Returns a 3-channel uint8 BGR image.
    """
    import cv2

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()

    # 1. Slight scan tilt (-1.2 to +1.2 deg)
    if rng.random() < 0.55:
        h, w = gray.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rng.uniform(-1.2, 1.2), 1.0)
        gray = cv2.warpAffine(gray, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    # 2. Mild contrast / brightness shift
    if rng.random() < 0.40:
        alpha = rng.uniform(0.88, 1.12)
        beta = rng.uniform(-12.0, 12.0)
        gray = np.clip(gray.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 3. Very mild Gaussian blur (simulates slight focus / DPI variation without smearing beams)
    if rng.random() < 0.25:
        gray = cv2.GaussianBlur(gray, (3, 3), rng.uniform(0.3, 0.7))

    # 4. Slight white-margin padding jitter to cover crop-height variation across books/prepare_staff_image
    if rng.random() < 0.30:
        top = rng.randint(0, 12)
        bot = rng.randint(0, 12)
        left = rng.randint(0, 16)
        right = rng.randint(0, 16)
        if top or bot or left or right:
            gray = cv2.copyMakeBorder(gray, top, bot, left, right, cv2.BORDER_CONSTANT, value=255)

    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def freeze_encoder_stages(model: Any, num_stages: int) -> tuple[int, int]:
    """
    Freeze ConvNeXt `stem` and `stages.0 .. stages.{num_stages-1}` on `model.encoder.model`
    so low-level stroke/staff-line detectors do not drift during small-data fine-tuning.
    Returns (frozen_param_count, trainable_param_count).
    """
    if num_stages <= 0:
        total = sum(p.numel() for _, p in model.named_parameters() if p.requires_grad)
        return 0, total

    prefixes = ("encoder.model.stem.",) + tuple(
        f"encoder.model.stages.{idx}." for idx in range(num_stages)
    )
    frozen = 0
    trainable = 0
    for name, param in model.named_parameters():
        if name.startswith(prefixes):
            param.requires_grad = False
        if param.requires_grad:
            trainable += param.numel()
        else:
            frozen += param.numel()
    return frozen, trainable


def symbol_keys(symbols: list[Any]) -> list[tuple[str, str, str]]:
    """Extract core musical (rhythm, pitch, lift) keys, ignoring BOS/EOS/PAD."""
    out: list[tuple[str, str, str]] = []
    for sym in symbols:
        if isinstance(sym, tuple) and len(sym) >= 3:
            r, p, l = str(sym[0]), str(sym[1]), str(sym[2])
        else:
            r = str(getattr(sym, "rhythm", ""))
            p = str(getattr(sym, "pitch", ""))
            l = str(getattr(sym, "lift", ""))
        if r in SPECIAL_RHYTHMS or not r:
            continue
        out.append((r, p, l))
    return out


def _levenshtein(a: list, b: list) -> int:
    try:
        import editdistance

        return int(editdistance.eval(a, b))
    except ImportError:
        pass
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def normalized_symbol_edit_distance(pred_syms: list[Any], gt_syms: list[Any]) -> float:
    """Normalized Levenshtein distance on core (rhythm, pitch, lift) symbols."""
    pk = symbol_keys(pred_syms)
    gk = symbol_keys(gt_syms)
    if not pk and not gk:
        return 0.0
    return _levenshtein(pk, gk) / float(max(1, len(gk)))


def summarize_autoreg_eval(
    per_sample_neds: list[float],
    truncated_flags: list[bool],
    severe_threshold: float = 0.35,
) -> dict[str, Any]:
    if not per_sample_neds:
        return {
            "numSamples": 0,
            "meanNed": 1.0,
            "medianNed": 1.0,
            "maxNed": 1.0,
            "severeCount": 0,
            "truncatedCount": 0,
        }
    severe_flags = [
        bool(trunc or ned >= severe_threshold)
        for ned, trunc in zip(per_sample_neds, truncated_flags, strict=True)
    ]
    severe = sum(severe_flags)
    return {
        "numSamples": len(per_sample_neds),
        "severeFlags": severe_flags,
        "meanNed": round(sum(per_sample_neds) / len(per_sample_neds), 5),
        "medianNed": round(statistics.median(per_sample_neds), 5),
        "maxNed": round(max(per_sample_neds), 5),
        "severeCount": severe,
        "truncatedCount": sum(1 for t in truncated_flags if t),
    }


def count_new_collapses(baseline: dict[str, Any] | None, candidate: dict[str, Any], num_real: int) -> int:
    """
    Real validation staves (the first `num_real`) that the candidate collapses on while the pretrained
    model does not. v11 and v12 had one in every checkpoint, and nothing compared it with the baseline.
    """
    if not baseline:
        return 0
    before = baseline.get("severeFlags") or []
    after = candidate.get("severeFlags") or []
    return sum(1 for b, a in zip(before[:num_real], after[:num_real]) if a and not b)


def boost_dynamic_entries(entries: list[str], factor: int) -> tuple[list[str], int]:
    """
    Oversample real training entries whose `.tokens` file contains at least one `dynamic_*` token
    so zero-dynamic classical replay (e.g. GrandStaff `**kern`) does not suppress dynamics like `ff`.
    Returns (extra_entries, count_of_unique_dynamic_staves).
    """
    if factor <= 1:
        return [], 0
    extra: list[str] = []
    dyn_count = 0
    for entry in entries:
        parts = entry.strip().split(",")
        if len(parts) < 2:
            continue
        tok_path = parts[1]
        try:
            with open(tok_path, "r", encoding="utf-8") as fh:
                txt = fh.read()
        except OSError:
            continue
        if "dynamic_" in txt:
            dyn_count += 1
            extra.extend([entry] * (factor - 1))
    return extra, dyn_count


def choose_autoreg_candidate(
    results: dict[str, dict[str, Any]],
    prefer_order: list[str] | None = None,
    tolerance: float = 0.0005,
) -> str:
    """
    Pick the candidate with fewest new collapses (staves the pretrained model reads, see
    `count_new_collapses`), then fewest severe collapses, then lowest meanNed.
    Among candidates tying on `severeCount` and within `tolerance` of the lowest `meanNed`,
    prefer the earliest name in `prefer_order` (e.g. smaller WiSE-FT alpha).
    """
    if not results:
        raise ValueError("results must not be empty")
    def _rank(m: dict[str, Any]) -> tuple[int, int]:
        return int(m.get("newCollapses", 0)), int(m["severeCount"])

    min_rank = min(_rank(m) for m in results.values())
    elig = {k: v for k, v in results.items() if _rank(v) == min_rank}
    best_ned = min(float(m["meanNed"]) for m in elig.values())
    within = [k for k, v in elig.items() if float(v["meanNed"]) <= best_ned + tolerance]
    if prefer_order:
        for name in prefer_order:
            if name in within:
                return name
    return min(within, key=lambda k: float(elig[k]["meanNed"]))


def bend_staff(gray, rng, unit: float = 13.0):
    """
    What is left of a bent book page after homr has straightened the staff: the lines still wave a little, the notes are
    narrower towards the fold and lean over, and every printed shape is slightly different. Same size, 2-D uint8.
    """
    import cv2
    import numpy as np

    h, w = gray.shape[:2]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    u = x / w if rng.random() < 0.5 else 1 - x / w  # 0 at the fold
    side = 1.0 if u[0, 0] == 0 else -1.0
    wave = unit * rng.uniform(0.05, 0.3) * np.sin(2 * np.pi * (x / w * rng.uniform(0.3, 1.4) + rng.random()))
    curl = unit * rng.uniform(-0.6, 0.6) * np.exp(-u / rng.uniform(0.05, 0.15))
    squeeze = side * w * rng.uniform(0.0, 0.03) * np.exp(-u / rng.uniform(0.08, 0.2))
    lean = np.tan(np.deg2rad(rng.uniform(-5, 5))) * (y - h / 2)
    grid = (max(2, int(h / (3 * unit))), max(2, int(w / (3 * unit))))
    noise = np.random.default_rng(rng.randrange(2**31)).normal(0, unit * rng.uniform(0.0, 0.06), (2, *grid)).astype(np.float32)
    nx, ny = (cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) for n in noise)
    out = cv2.remap(gray, (x - squeeze + lean + nx).astype(np.float32), (y + wave + curl + ny).astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.3:  # the shadow of the fold
        out = np.clip(out * (1 - rng.uniform(0.1, 0.4) * np.exp(-u / 0.05)), 0, 255).astype(np.uint8)
    return out


def paper_textures(count: int, seed: int = 5) -> list:
    """Blank paper in many tones, from white to grey and brown: uneven light, grain, stains, dust. 2-D uint8 pictures."""
    import cv2
    import numpy as np

    rng, out = np.random.default_rng(seed), []
    for _ in range(count):
        h, w = 260, 1400
        page = np.full((h, w), rng.uniform(165, 252), np.float32)
        page += cv2.resize(rng.normal(0, rng.uniform(1, 9), (3, 8)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        page += cv2.GaussianBlur(rng.normal(0, rng.uniform(4, 22), (h, w)).astype(np.float32), (0, 0), rng.uniform(0.6, 2.5))
        for _ in range(rng.integers(0, 4)):
            layer = np.zeros((h, w), np.float32)
            cv2.circle(layer, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(20, 160)), 1.0, -1)
            page -= rng.uniform(4, 26) * cv2.GaussianBlur(layer, (0, 0), rng.uniform(6, 30))
        page[rng.random((h, w)) < rng.uniform(0, 0.0006)] -= 90
        out.append(np.clip(page, 90, 255).astype(np.uint8))
    return out
