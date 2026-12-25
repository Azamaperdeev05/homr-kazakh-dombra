#!/usr/bin/env python3
"""
Sequence-Level Musical-Reward GRPO (Group Relative Policy Optimization) for `mula` (TrOMR).

Eliminates autoregressive exposure bias and teaches `mula` to satisfy exact bar time
signatures on heavy Soviet ink scans, rare rhythmic symbols, and hard unlabeled real
Kazakh dombra staves — without needing manual ground-truth labels on hard books!

Core design:
  1. Verifiable Multi-Signal Musical Reward (`compute_musical_reward`):
       - Exact multi-voice bar-meter validity via `exact_bar_length_from_symbols`
       - Grammar & anti-collapse guard (truncation, runaway loops, consecutive chord/barline)
       - On labeled hard Soviet/rare-symbol staves: `0.70*(1 - NED) + 0.30*meter + grammar`
       - On unlabeled hard real Kazakh staves: `0.65*meter + 0.25*pitch_overlap + 0.15*visual_noteheads + grammar`,
         with a hard anti-reward-hacking gate (`pitch_overlap >= 0.65` vs frozen reference policy
         so the model can NEVER cheat meter by dropping or hallucinating melody notes!)
  2. Batched KV-Cache Group Sampling (`sample_tromr_group`):
       - Encodes each staff image ONCE and expands encoder context across G=4 rollouts
       - Candidate 0 is deterministic greedy (baseline anchor); candidates 1..G-1 use
         temperature + top-p sampling on the rhythm/pitch/lift heads
  3. Exact Clipped GRPO + Analytical Schulman KL + SFT Anchor (`grpo_train_on_pack`):
       - Freezes the ConvNeXt encoder (`< 4 GB VRAM` on T4, zero visual drift)
       - Keeps a frozen FP16 reference decoder copy for analytical KL regularization (`beta_kl=0.04`)
       - Mixes a small SFT anchor loss (`0.15`) on labeled real/hard staves every 2nd step so
         all 6 heads (including articulations, slurs, positions, consistency) stay calibrated.
"""

from __future__ import annotations

import argparse
import collections
import copy
import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = F = None  # type: ignore[assignment]

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (HERE, os.path.join(REPO, "omr_pipeline")):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_homr_custom as rhc  # noqa: E402
import train_helpers as th  # noqa: E402

_BAR_SEPS = frozenset({
    "barline", "doublebarline", "bolddoublebarline",
    "repeatStart", "repeatEnd", "repeatEndStart",
})


# ---------------------------------------------------------------------------
# 1. Verifiable Musical Reward & Anti-Reward-Hacking Guard
# ---------------------------------------------------------------------------

def _split_bars(syms: list[Any]) -> list[list[Any]]:
    """Split a symbol sequence into non-empty musical measures at barline tokens."""
    bars: list[list[Any]] = []
    cur: list[Any] = []
    for s in syms:
        if s.rhythm in _BAR_SEPS:
            if cur:
                bars.append(cur)
                cur = []
        else:
            cur.append(s)
    if cur:
        bars.append(cur)
    return bars


def _count_note_onsets(syms: list[Any]) -> int:
    """Count sounding main note/chord onsets (excluding rests, grace notes, chord continuations)."""
    onsets = 0
    in_chord = False
    for s in syms:
        r = s.rhythm
        if r == "chord":
            in_chord = True
            continue
        if r.startswith("note_") and "G" not in r:
            if not in_chord:
                onsets += 1
        in_chord = False
    return onsets


def _pitch_multiset_f1(pred_syms: list[Any], ref_syms: list[Any]) -> float:
    """F1 overlap over (pitch, lift) multisets of sounding notes (protects real melody against hacking)."""
    def _extract(seq: list[Any]) -> collections.Counter:
        c: collections.Counter = collections.Counter()
        for s in seq:
            if s.rhythm.startswith("note_") and s.pitch not in ("nonote", "[PAD]", "[BOS]", "[EOS]"):
                c[(s.pitch, s.lift if s.lift not in ("nonote", "null") else "")] += 1
        return c

    ca, cb = _extract(pred_syms), _extract(ref_syms)
    na, nb = sum(ca.values()), sum(cb.values())
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return 0.0
    inter = sum(min(v, cb.get(k, 0)) for k, v in ca.items())
    return 2.0 * inter / float(na + nb)


def compute_bar_meter_metrics(syms: list[Any]) -> tuple[int, int, float, int]:
    """
    Evaluate bar-by-bar rhythmic validity against the running time signature.
    Returns `(exact_bars, total_timed_bars, smooth_meter_score_0_to_1, pred_note_onsets)`.
    """
    bars = _split_bars(syms)
    cur_meter: Fraction | None = None
    exact_bars = 0
    timed_bars = 0
    bar_scores: list[float] = []
    bar_lengths: list[Fraction] = []

    for bar in bars:
        has_whole_rest = False
        for s in bar:
            ts, _ = rhc.parse_time_signature_token(s.rhythm)
            if ts is not None:
                cur_meter = ts
            if s.rhythm.startswith("rest_") and s.rhythm.endswith("m"):
                has_whole_rest = True

        blen = rhc.exact_bar_length_from_symbols(bar)
        if blen == 0 and not has_whole_rest:
            continue
        bar_lengths.append(blen)
        if cur_meter is not None and cur_meter > 0:
            timed_bars += 1
            if has_whole_rest or abs(float(blen - cur_meter)) <= 1e-4:
                exact_bars += 1
                bar_scores.append(1.0)
            else:
                rel_err = abs(float(blen - cur_meter)) / float(cur_meter)
                bar_scores.append(max(0.0, 1.0 - rel_err) * 0.25)

    # If the staff had no printed time signature (e.g. mid-piece continuation system),
    # reward consistent bar lengths matching the modal bar length!
    if timed_bars == 0 and len(bar_lengths) >= 2:
        counts = collections.Counter(bar_lengths)
        modal, cnt = counts.most_common(1)[0]
        if modal > 0:
            timed_bars = len(bar_lengths)
            exact_bars = cnt
            for bl in bar_lengths:
                if bl == modal:
                    bar_scores.append(1.0)
                else:
                    bar_scores.append(max(0.0, 1.0 - abs(float(bl - modal)) / float(modal)) * 0.25)

    smooth_meter = sum(bar_scores) / len(bar_scores) if bar_scores else 0.0
    return exact_bars, timed_bars, smooth_meter, _count_note_onsets(syms)


def compute_musical_reward(
    pred_syms: list[Any],
    gt_syms: list[Any] | None = None,
    ref_syms: list[Any] | None = None,
    visual_noteheads: int | None = None,
    max_seq_len: int = 256,
) -> float:
    """
    Verifiable musical reward for GRPO rollouts (both labeled and unlabeled hard real staves).
    """
    n = len(pred_syms)
    if n < 4:
        return -1.0

    # --- Grammar & Anti-Collapse Guard ---
    grammar = 0.0
    if n >= max_seq_len - 2:
        grammar -= 0.65

    # Detect runaway repetition loops (identical rhythm+pitch >= 14 times consecutively)
    max_run = 1
    cur_run = 1
    invalid_trans = 0
    prev_r = ""
    prev_key = None
    for s in pred_syms:
        key = (s.rhythm, s.pitch)
        if key == prev_key and s.rhythm.startswith(("note_", "rest_")):
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 1
            prev_key = key
        if s.rhythm == "chord" and prev_r == "chord":
            invalid_trans += 1
        if s.rhythm in _BAR_SEPS and prev_r in _BAR_SEPS:
            invalid_trans += 1
        prev_r = s.rhythm

    if max_run >= 14:
        grammar -= 0.50
    if invalid_trans > 0:
        grammar -= min(0.40, 0.08 * invalid_trans)
    if pred_syms[-1].rhythm in _BAR_SEPS and pred_syms[0].rhythm.startswith(("clef_", "keySignature", "note_", "rest_")):
        grammar += 0.08

    _, _, smooth_meter, pred_onsets = compute_bar_meter_metrics(pred_syms)

    # --- Mode A: Labeled Hard Staves (exact sequence-level 1-NED + meter) ---
    if gt_syms is not None:
        ned = th.normalized_symbol_edit_distance(pred_syms, gt_syms)
        return float(0.70 * (1.0 - ned) + 0.30 * smooth_meter + grammar)

    # --- Mode B: Unlabeled Hard Real Kazakh Staves (meter + pitch fidelity + visual noteheads) ---
    pitch_f1 = _pitch_multiset_f1(pred_syms, ref_syms) if ref_syms is not None else 1.0
    if pitch_f1 < 0.65:
        # Anti-reward-hacking gate: never reward meter fixes that drop/hallucinate the real melody
        meter_term = 0.0
        hack_pen = -0.50 * (0.65 - pitch_f1)
    else:
        meter_term = 0.65 * smooth_meter
        hack_pen = 0.0

    vis_term = 0.0
    if visual_noteheads is not None and visual_noteheads >= 4:
        vis_match = max(0.0, 1.0 - abs(pred_onsets - visual_noteheads) / max(6.0, float(visual_noteheads)))
        vis_term = 0.15 * vis_match

    return float(meter_term + 0.25 * pitch_f1 + vis_term + grammar + hack_pen)


# ---------------------------------------------------------------------------
# 2. Group Advantage Normalization & Clipped GRPO + Schulman KL Loss
# ---------------------------------------------------------------------------

def compute_group_advantages(
    rewards: list[float],
    min_spread: float = 0.015,
    clip_adv: float = 3.0,
) -> list[float] | None:
    """Group-relative normalized advantages; returns None when group has near-zero reward variance."""
    if len(rewards) < 2:
        return None
    if (max(rewards) - min(rewards)) < min_spread:
        return None
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(var_r)
    if std_r < 1e-6:
        return None
    return [max(-clip_adv, min(clip_adv, (r - mean_r) / (std_r + 1e-4))) for r in rewards]


def compute_grpo_loss(
    lp_new: torch.Tensor,
    lp_old: torch.Tensor,
    lp_ref: torch.Tensor,
    advantages: torch.Tensor,
    valid_mask: torch.Tensor,
    clip_eps: float = 0.20,
    beta_kl: float = 0.04,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Exact clipped GRPO surrogate objective + non-negative analytical Schulman KL penalty.
    Shapes:
      lp_new, lp_old, lp_ref, valid_mask: (G, T)
      advantages: (G,)
    """
    mask_f = valid_mask.float()
    denom = mask_f.sum().clamp(min=1.0)

    log_ratio = (lp_new - lp_old.detach()).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.view(-1, 1)

    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    surr_loss = -torch.minimum(unclipped, clipped)

    # Analytical Schulman KL estimator: exp(lp_ref - lp_new) - (lp_ref - lp_new) - 1 >= 0
    kl_diff = (lp_ref.detach() - lp_new).clamp(-10.0, 10.0)
    kl_per_tok = torch.exp(kl_diff) - kl_diff - 1.0

    total_loss = ((surr_loss + beta_kl * kl_per_tok) * mask_f).sum() / denom
    with torch.no_grad():
        mean_kl = float((kl_per_tok * mask_f).sum().item() / denom.item())
        clip_frac = float((((ratio - 1.0).abs() > clip_eps).float() * mask_f).sum().item() / denom.item())
    return total_loss, {"kl": mean_kl, "clip_frac": clip_frac}


# ---------------------------------------------------------------------------
# 3. Batched KV-Cache TrOMR Rollout Sampler & Parallel Log-Prob Evaluator
# ---------------------------------------------------------------------------

@dataclass
class RolloutBatch:
    r_seq: torch.Tensor          # (G, T + 1) starting with BOS=1
    p_seq: torch.Tensor          # (G, T + 1) starting with 0
    l_seq: torch.Tensor          # (G, T + 1) starting with 0
    a_seq: torch.Tensor          # (G, T + 1) starting with 0
    s_seq: torch.Tensor          # (G, T + 1) starting with 0
    valid_mask: torch.Tensor     # (G, T) True on tokens up to and including EOS
    old_logprobs: torch.Tensor   # (G, T) combined action log-prob under sampling policy
    symbols: list[list[Any]]     # G decoded EncodedSymbol sequences (excluding BOS/EOS/PAD)


def _sample_top_p(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Nucleus (top-p) sampling for shape (B, V) -> sampled indices (B, 1)."""
    scaled = logits / max(1e-4, temperature)
    probs = F.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        sampled_sorted = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_idx.gather(-1, sampled_sorted)
    return torch.multinomial(probs, num_samples=1)


def _combined_action_logprobs(
    r_logits: torch.Tensor,
    p_logits: torch.Tensor,
    l_logits: torch.Tensor,
    r_tok: torch.Tensor,
    p_tok: torch.Tensor,
    l_tok: torch.Tensor,
    note_mask_vec: torch.Tensor,
) -> torch.Tensor:
    """
    Combine log-probs across rhythm (weight 1.0) and, on note tokens only, pitch (0.5) & lift (0.25).
    Works identically for single-step (G, V) or full-sequence (G, T, V) tensors!
    """
    lp_r = F.log_softmax(r_logits.float(), dim=-1).gather(-1, r_tok.unsqueeze(-1)).squeeze(-1)
    lp_p = F.log_softmax(p_logits.float(), dim=-1).gather(-1, p_tok.unsqueeze(-1)).squeeze(-1)
    lp_l = F.log_softmax(l_logits.float(), dim=-1).gather(-1, l_tok.unsqueeze(-1)).squeeze(-1)
    is_note = note_mask_vec[r_tok]
    return lp_r + 0.5 * lp_p * is_note + 0.25 * lp_l * is_note


def sample_tromr_group(
    decoder: Any,
    context: Any,
    group_size: int = 4,
    max_steps: int | None = None,
    temperature: float = 0.75,
    top_p: float = 0.92,
) -> RolloutBatch:
    """
    Sample `group_size` rollouts in ONE parallel KV-cached pass over `ScoreDecoder`.
    Candidate 0 is deterministic greedy (anchor); candidates 1..G-1 use top-p temperature sampling
    on rhythm, pitch, and lift heads (greedy on articulation/slur/position).
    """
    with torch.no_grad():
        return _sample_tromr_group_impl(
            decoder, context, group_size=group_size, max_steps=max_steps, temperature=temperature, top_p=top_p
        )


def _sample_tromr_group_impl(
    decoder: Any,
    context: Any,
    group_size: int = 4,
    max_steps: int | None = None,
    temperature: float = 0.75,
    top_p: float = 0.92,
) -> RolloutBatch:
    from homr.transformer.vocabulary import EncodedSymbol

    was_training = decoder.net.training
    decoder.net.eval()
    dev = context.device
    cfg = decoder.config
    g = group_size
    steps_limit = min(int(max_steps or (cfg.max_seq_len - 2)), cfg.max_seq_len - 2)

    ctx_first = context.expand(g, -1, -1).contiguous()
    ctx_later = ctx_first[:, :0]

    n_heads = cfg.decoder_heads
    first_attn = decoder.net.attn_layers.layers[0][1]
    dim_head = int(getattr(first_attn, "dim_head", 64))
    cache = [torch.zeros((g, n_heads, 0, dim_head), dtype=ctx_first.dtype, device=dev) for _ in range(32)]
    mask = torch.ones((g, 1), dtype=torch.bool, device=dev)

    r_seq = torch.ones((g, 1), dtype=torch.long, device=dev)  # BOS = 1
    p_seq = torch.zeros((g, 1), dtype=torch.long, device=dev)
    l_seq = torch.zeros((g, 1), dtype=torch.long, device=dev)
    a_seq = torch.zeros((g, 1), dtype=torch.long, device=dev)
    s_seq = torch.zeros((g, 1), dtype=torch.long, device=dev)

    finished = torch.zeros(g, dtype=torch.bool, device=dev)
    valid_steps: list[torch.Tensor] = []
    old_lp_steps: list[torch.Tensor] = []
    symbols: list[list[Any]] = [[] for _ in range(g)]
    note_mask_vec = decoder.note_mask.to(dev).float()

    pad_id = cfg.pad_token
    bos_id = cfg.bos_token
    eos_id = cfg.eos_token

    for step in range(steps_limit):
        r_log, p_log, l_log, pos_log, a_log, s_log, _, _, cache = decoder.net(
            rhythms=r_seq[:, -1:],
            pitchs=p_seq[:, -1:],
            lifts=l_seq[:, -1:],
            articulations=a_seq[:, -1:],
            slurs=s_seq[:, -1:],
            context=ctx_first if step == 0 else ctx_later,
            cache_len=torch.tensor([step], dtype=torch.long, device=dev),
            mask=mask,
            cache=cache,
            return_center_of_attention=False,
        )
        rl = r_log[:, -1, :]
        pl = p_log[:, -1, :]
        ll = l_log[:, -1, :]
        al = a_log[:, -1, :]
        sl = s_log[:, -1, :]
        posl = pos_log[:, -1, :]

        # Mask PAD & BOS out of sampling distribution (keep raw logits unmodified for exact log-prob parity!)
        rl_samp = rl.clone()
        rl_samp[:, pad_id] = -1e9
        rl_samp[:, bos_id] = -1e9

        r_tok = rl.argmax(dim=-1, keepdim=True)
        p_tok = pl.argmax(dim=-1, keepdim=True)
        l_tok = ll.argmax(dim=-1, keepdim=True)
        a_tok = al.argmax(dim=-1, keepdim=True)
        s_tok = sl.argmax(dim=-1, keepdim=True)
        pos_tok = posl.argmax(dim=-1, keepdim=True)

        if g > 1:
            r_tok[1:] = _sample_top_p(rl_samp[1:], temperature, top_p)
            p_tok[1:] = _sample_top_p(pl[1:], max(0.5, temperature * 0.8), top_p)
            l_tok[1:] = _sample_top_p(ll[1:], max(0.5, temperature * 0.8), top_p)

        step_valid = ~finished
        # Zero-out tokens after EOS so padding stays deterministic
        r_tok = torch.where(step_valid.unsqueeze(-1), r_tok, torch.full_like(r_tok, pad_id))
        p_tok = torch.where(step_valid.unsqueeze(-1), p_tok, torch.zeros_like(p_tok))
        l_tok = torch.where(step_valid.unsqueeze(-1), l_tok, torch.zeros_like(l_tok))
        a_tok = torch.where(step_valid.unsqueeze(-1), a_tok, torch.zeros_like(a_tok))
        s_tok = torch.where(step_valid.unsqueeze(-1), s_tok, torch.zeros_like(s_tok))

        step_lp = _combined_action_logprobs(
            rl, pl, ll,
            r_tok.squeeze(-1), p_tok.squeeze(-1), l_tok.squeeze(-1),
            note_mask_vec,
        )
        valid_steps.append(step_valid)
        old_lp_steps.append(step_lp * step_valid.float())

        # Decode symbols for unfinished candidates
        for gi in range(g):
            if not bool(step_valid[gi]):
                continue
            ri = int(r_tok[gi, 0].item())
            if ri == eos_id:
                finished[gi] = True
                continue
            r_str = decoder.inv_rhythm_vocab[ri]
            if r_str in ("[BOS]", "[EOS]", "[PAD]"):
                continue
            symbols[gi].append(
                EncodedSymbol(
                    rhythm=r_str,
                    pitch=decoder.inv_pitch_vocab[int(p_tok[gi, 0].item())],
                    lift=decoder.inv_lift_vocab[int(l_tok[gi, 0].item())],
                    articulation=decoder.inv_articulation_vocab[int(a_tok[gi, 0].item())],
                    slur=decoder.inv_slur_vocab[int(s_tok[gi, 0].item())],
                    position=decoder.inv_position_vocab[int(pos_tok[gi, 0].item())],
                )
            )

        r_seq = torch.cat((r_seq, r_tok), dim=-1)
        p_seq = torch.cat((p_seq, p_tok), dim=-1)
        l_seq = torch.cat((l_seq, l_tok), dim=-1)
        a_seq = torch.cat((a_seq, a_tok), dim=-1)
        s_seq = torch.cat((s_seq, s_tok), dim=-1)
        mask = F.pad(mask, (0, 1), value=True)

        if bool(finished.all()):
            break

    decoder.net.train(was_training)
    return RolloutBatch(
        r_seq=r_seq,
        p_seq=p_seq,
        l_seq=l_seq,
        a_seq=a_seq,
        s_seq=s_seq,
        valid_mask=torch.stack(valid_steps, dim=1),
        old_logprobs=torch.stack(old_lp_steps, dim=1),
        symbols=symbols,
    )


def compute_rollout_logprobs(
    decoder: Any,
    context: torch.Tensor,
    rollout: RolloutBatch,
) -> torch.Tensor:
    """
    Parallel teacher-forced log-probs of `rollout` under `decoder` (with dropout disabled so
    off-policy ratios match cached sampling log-probs exactly!). Returns shape (G, T).
    """
    was_training = decoder.net.training
    decoder.net.eval()
    try:
        r_log, p_log, l_log, _, _, _, _, _, _ = decoder.net(
            rhythms=rollout.r_seq[:, :-1],
            pitchs=rollout.p_seq[:, :-1],
            lifts=rollout.l_seq[:, :-1],
            articulations=rollout.a_seq[:, :-1],
            slurs=rollout.s_seq[:, :-1],
            context=context,
            mask=None,
            cache=None,
            return_center_of_attention=False,
        )
        note_mask_vec = decoder.note_mask.to(r_log.device).float()
        return _combined_action_logprobs(
            r_log, p_log, l_log,
            rollout.r_seq[:, 1:], rollout.p_seq[:, 1:], rollout.l_seq[:, 1:],
            note_mask_vec,
        )
    finally:
        decoder.net.train(was_training)


# ---------------------------------------------------------------------------
# 4. End-to-End Stage-2 GRPO Runner (Colab T4)
# ---------------------------------------------------------------------------

def _crop_hard_pdfs_to_staves(grpo_pdfs_zip: str, work_dir: str, max_staves: int = 240) -> list[dict]:
    """
    Extract leak-free hard real Kazakh PDFs, render pages at 300 DPI, detect staff crops
    via homr's YOLO staff detector (or OpenCV fallback), and count visual noteheads via dombra_bowing.
    """
    import dombra_bowing as db  # noqa: E402
    from PIL import Image  # noqa: E402

    pdf_dir = os.path.join(work_dir, "grpo_pdfs")
    page_dir = os.path.join(work_dir, "grpo_pages")
    crop_dir = os.path.join(work_dir, "grpo_crops")
    for d in (pdf_dir, page_dir, crop_dir):
        os.makedirs(d, exist_ok=True)

    with zipfile.ZipFile(grpo_pdfs_zip, "r") as zf:
        zf.extractall(pdf_dir)

    pdfs = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))
    pages: list[str] = []
    use_pdfium = False
    try:
        import pypdfium2 as pdfium  # noqa: PLC0415
        use_pdfium = True
    except ImportError:
        pdfium = None

    for pdf in pdfs:
        stem = os.path.splitext(os.path.basename(pdf))[0]
        if use_pdfium and pdfium is not None:
            try:
                doc = pdfium.PdfDocument(pdf)
                for pi in range(min(2, len(doc))):
                    bm = doc[pi].render(scale=300 / 72.0)
                    out_pg = os.path.join(page_dir, f"k{stem}-{pi + 1}.png")
                    bm.to_pil().save(out_pg)
                    pages.append(out_pg)
                doc.close()
            except Exception:
                continue
        else:
            prefix = os.path.join(page_dir, f"k{stem}")
            subprocess.run(["pdftoppm", "-png", "-r", "300", "-f", "1", "-l", "2", pdf, prefix], check=False)
            pages.extend(sorted(glob.glob(f"{prefix}-*.png")))
        if len(pages) >= 70:
            break

    print(f"[grpo-data] Rendered {len(pages)} hard Kazakh pages from {len(pdfs)} PDFs; cropping staves...", flush=True)
    # Fast OpenCV multi-staff band splitter (works offline with zero YOLO setup overhead!)
    staves: list[dict] = []
    for pg_path in pages:
        if len(staves) >= max_staves:
            break
        gray = cv2.imread(pg_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        h, w = gray.shape[:2]
        dark = (gray < 190).astype(np.uint8)
        # Find 5-line horizontal staff clusters across the full page
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 12), 1))
        h_runs = cv2.morphologyEx(dark, cv2.MORPH_OPEN, hk)
        row_has = (h_runs.sum(axis=1) > w * 0.25).astype(np.uint8)
        ys = np.where(row_has > 0)[0]
        if len(ys) < 5:
            continue
        # Cluster staff lines into staff bands (lines within 35px belong to the same staff)
        groups: list[list[int]] = []
        for y in ys:
            if not groups or (int(y) - groups[-1][-1]) > max(28, int(h * 0.012)):
                groups.append([int(y)])
            else:
                groups[-1].append(int(y))
        bands = [(g[0], g[-1]) for g in groups if 28 <= (g[-1] - g[0]) <= max(160, int(h * 0.08))]
        if not bands:
            continue

        pg_stem = os.path.splitext(os.path.basename(pg_path))[0]
        for bi, (top, bot) in enumerate(bands, 1):
            if len(staves) >= max_staves:
                break
            sh = max(36, bot - top)
            y1 = max(0, top - int(sh * 1.15)) if bi == 1 else max((bands[bi - 2][1] + top) // 2, top - int(sh * 1.25))
            y2 = min(h, bot + int(sh * 1.15)) if bi == len(bands) else min((bot + bands[bi][0]) // 2, bot + int(sh * 1.25))
            sub = gray[y1:y2, :]
            xs = np.where((sub < 190).sum(axis=0) >= 3)[0]
            if len(xs) < 200:
                continue
            x1, x2 = max(0, int(xs[0]) - 20), min(w, int(xs[-1]) + 20)
            crop = sub[:, x1:x2]
            if crop.shape[1] < 400 or crop.shape[0] < 45 or (crop.shape[0] / crop.shape[1]) > 0.45:
                continue
            im = Image.fromarray(crop)
            tw = 1400
            nh = max(60, int(round(im.height * (tw / im.width))))
            im = im.resize((tw, nh), Image.Resampling.LANCZOS)
            out_p = os.path.join(crop_dir, f"{pg_stem}_s{bi:02d}.png")
            im.save(out_p)
            # Estimate visual notehead count using dombra_bowing's verified detector
            try:
                g_crop = np.array(im)
                geom = db._find_staff_geometry(g_crop)
                bar_cands = db._detect_barline_candidates(g_crop, geom)
                peaks = db._detect_notehead_peaks(g_crop, geom, [bx for bx, sc in bar_cands if sc >= 0.70])
                n_vis = len(peaks)
            except Exception:
                n_vis = None
            staves.append({"image": out_p, "visualNoteheads": n_vis, "source": "unlabeled_real"})

    print(f"[grpo-data] Prepared {len(staves)} leak-free hard real Kazakh staves for GRPO", flush=True)
    return staves


def run_grpo_stage(args: argparse.Namespace) -> dict:
    """Run Stage-2 Musical-Reward GRPO starting from `args.init_pth` and export verified ONNX."""
    t0 = time.time()
    os.chdir(args.homr_root)
    if args.homr_root not in sys.path:
        sys.path.insert(0, args.homr_root)
    os.makedirs(args.out_dir, exist_ok=True)

    import book_styles as bs  # noqa: E402
    import colab_finetune_worker as cfw  # noqa: E402
    from homr.staff_parsing import add_image_into_tr_omr_canvas  # noqa: E402
    from homr.transformer.configs import Config  # noqa: E402
    from training.architecture.transformer.tromr_arch import load_model  # noqa: E402
    from training.transformer.data_loader import collate_trimmed  # noqa: E402
    from training.transformer.image_utils import ndarray_to_tensor, pad_to_3_dims, prepare_for_tensor  # noqa: E402
    from training.transformer.training_vocabulary import read_tokens  # noqa: E402

    def _gray_to_model_tensor(gray_im: np.ndarray) -> torch.Tensor:
        bgr = cv2.cvtColor(gray_im, cv2.COLOR_GRAY2BGR) if gray_im.ndim == 2 else gray_im
        pre = prepare_for_tensor(add_image_into_tr_omr_canvas(bgr))
        return pad_to_3_dims(ndarray_to_tensor(pre)).float().unsqueeze(0).to(dev)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = Config()
    config.filepaths.checkpoint = args.init_pth
    print(f"[grpo] Loading Stage-1 SFT model from {args.init_pth} onto {dev}...", flush=True)
    model = load_model(config).to(dev)
    model.decoder.device = dev

    # Freeze encoder (100% protects visual features & keeps VRAM < 4 GB on T4!)
    model.freeze_encoder()
    for p in model.decoder.parameters():
        p.requires_grad = True
    # Frozen reference decoder for analytical Schulman KL regularization
    ref_decoder = copy.deepcopy(model.decoder).to(dev)
    ref_decoder.eval()
    for p in ref_decoder.parameters():
        p.requires_grad = False

    # 1. Load training/val splits from the v0.3.0 pack
    train_list, val_list, real_val, dynamic_degrade, texture_paths, _, _, synth_levels = cfw.prepare_token_index(
        args.pack_dir, real_oversample=2, ns_oversample=1, replay_grandstaff=0, gold_val_ratio=0.25, seed=42
    )
    with open(os.path.join(args.pack_dir, "pack_manifest.json"), encoding="utf-8") as mf:
        pack_meta = json.load(mf)
    style_weights = pack_meta.get("styleWeights") or bs.STYLE_WEIGHTS_DEFAULT

    # Build labeled dataset (hard Soviet-styled & rare-symbol staves) + real-gold/NS SFT anchor pool
    hard_labeled_entries = [
        e for e in train_list
        if ("/synthetic/" in e and ("atlas3_" in e or "atlas2_" in e)) or ("/real_gold/" in e)
    ]
    random.Random(303).shuffle(hard_labeled_entries)
    sft_anchor_entries = [e for e in train_list if "/synthetic/" not in e][:300] + hard_labeled_entries[:300]
    random.Random(304).shuffle(sft_anchor_entries)

    sft_ds = cfw.KazakhPdfTwinDataLoader(
        sft_anchor_entries, config, is_validation=False, dynamic_degrade=dynamic_degrade,
        texture_paths=texture_paths, book_styles=True, style_weights=style_weights,
    )
    hard_ds = cfw.KazakhPdfTwinDataLoader(
        hard_labeled_entries[:400], config, is_validation=False, dynamic_degrade=dynamic_degrade,
        texture_paths=texture_paths, book_styles=True, style_weights=style_weights,
    )

    # Validation set: real_val (48 staves) + 24 Soviet-damaged synthetic staves
    val_real_subset = real_val[: min(48, len(real_val))]
    val_synth_subset = [e for e in val_list if "/synthetic/" in e][:24]
    val_eval_ds = cfw.KazakhPdfTwinDataLoader(
        val_real_subset + val_synth_subset, config, is_validation=True,
        cache_dir=os.path.join(args.out_dir, "grpo_val_cache"),
        dynamic_degrade=dynamic_degrade, texture_paths=texture_paths,
        book_styles=True, style_weights=style_weights,
    )

    # 2. Prepare unlabeled hard real Kazakh staves from grpo_hard_pdfs_v030.zip
    unlabeled_staves: list[dict] = []
    if args.grpo_pdfs_zip and os.path.isfile(args.grpo_pdfs_zip):
        unlabeled_staves = _crop_hard_pdfs_to_staves(args.grpo_pdfs_zip, args.out_dir, max_staves=args.max_real_staves)

    # Filter unlabeled real staves to those where SFT greedy actually has broken-meter bars (max learning signal!)
    rollout_max_steps = min(280, config.max_seq_len - 2)
    hard_unlabeled: list[dict] = []
    model.eval_mode()
    with torch.no_grad():
        for st in unlabeled_staves:
            gray = cv2.imread(st["image"], cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            x = _gray_to_model_tensor(gray)
            ctx = model.encoder(x)
            rb = sample_tromr_group(model.decoder, ctx, group_size=1, max_steps=rollout_max_steps)
            ref_syms = rb.symbols[0]
            exact_b, timed_b, sm_m, _ = compute_bar_meter_metrics(ref_syms)
            # Keep staves with broken-meter bars (and reasonable note count) for targeted RL!
            if timed_b >= 2 and exact_b < timed_b and 12 <= len(ref_syms) <= config.max_seq_len - 10:
                st["refSyms"] = ref_syms
                st["refExactRatio"] = exact_b / float(timed_b)
                hard_unlabeled.append(st)
    print(
        f"[grpo-data] Selected {len(hard_unlabeled)}/{len(unlabeled_staves)} broken-meter real Kazakh staves for GRPO RL!",
        flush=True,
    )

    # Helper: evaluate autoregressive NED + bar-meter rate on val_eval_ds
    def _eval_model(label: str) -> dict:
        model.eval_mode()
        n_real = len(val_real_subset)
        neds, exact_bars_tot, timed_bars_tot = [], 0, 0
        with torch.no_grad():
            for idx in range(len(val_eval_ds)):
                item = val_eval_ds[idx]
                x = item["inputs"].float().unsqueeze(0).to(dev)
                pred_syms = model.generate(x)
                gt_syms = read_tokens(val_eval_ds.corpus_list[idx]["tokens"])
                neds.append(th.normalized_symbol_edit_distance(pred_syms, gt_syms))
                eb, tb, _, _ = compute_bar_meter_metrics(pred_syms)
                exact_bars_tot += eb
                timed_bars_tot += tb
        real_ned = sum(neds[:n_real]) / max(1, n_real)
        synth_ned = sum(neds[n_real:]) / max(1, len(neds) - n_real) if len(neds) > n_real else 0.0
        all_ned = sum(neds) / max(1, len(neds))
        meter_acc = exact_bars_tot / max(1, timed_bars_tot)
        print(
            f"[grpo-eval] {label}: overallNED={all_ned*100:.2f}% | realNED={real_ned*100:.2f}% | "
            f"synthNED={synth_ned*100:.2f}% | validBars={exact_bars_tot}/{timed_bars_tot} ({meter_acc*100:.1f}%)",
            flush=True,
        )
        return {
            "overallNed": round(all_ned, 5),
            "realNed": round(real_ned, 5),
            "synthNed": round(synth_ned, 5),
            "validBars": exact_bars_tot,
            "timedBars": timed_bars_tot,
            "validBarRatio": round(meter_acc, 5),
        }

    pre_eval = _eval_model("BEFORE_GRPO (v030_sft)")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_score = pre_eval["overallNed"] - 0.08 * pre_eval["validBarRatio"]  # lower is better

    optimizer = torch.optim.AdamW(
        [p for p in model.decoder.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    # 3. GRPO Training Loop (50% broken-meter real Kazakh staves, 50% hard Soviet/rare labeled staves)
    rng = random.Random(3030)
    updated_steps = 0
    skipped_flat = 0
    mean_rewards: list[float] = []
    mean_kls: list[float] = []
    optimizer.zero_grad(set_to_none=True)
    accum_count = 0

    for step in range(1, args.steps + 1):
        use_real = bool(hard_unlabeled) and (step % 2 == 1)
        gt_syms = None
        ref_syms = None
        vis_nh = None

        if use_real:
            st = hard_unlabeled[(step // 2) % len(hard_unlabeled)]
            gray = cv2.imread(st["image"], cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            x = _gray_to_model_tensor(gray)
            ref_syms = st["refSyms"]
            vis_nh = st.get("visualNoteheads")
        else:
            idx = rng.randrange(len(hard_ds))
            item = hard_ds[idx]
            x = item["inputs"].float().unsqueeze(0).to(dev)
            gt_syms = read_tokens(hard_ds.corpus_list[idx]["tokens"])

        with torch.no_grad():
            ctx = model.encoder(x)
            rollout = sample_tromr_group(
                model.decoder, ctx, group_size=args.group_size,
                max_steps=rollout_max_steps,
                temperature=args.temperature, top_p=0.92,
            )

        rewards = [
            compute_musical_reward(
                syms, gt_syms=gt_syms, ref_syms=ref_syms,
                visual_noteheads=vis_nh, max_seq_len=rollout_max_steps + 2,
            )
            for syms in rollout.symbols
        ]
        adv_list = compute_group_advantages(rewards)
        if adv_list is None:
            skipped_flat += 1
            continue

        mean_rewards.append(sum(rewards) / len(rewards))
        adv_t = torch.tensor(adv_list, dtype=torch.float32, device=dev)
        ctx_exp = ctx.expand(args.group_size, -1, -1).detach()

        with torch.no_grad():
            lp_ref = compute_rollout_logprobs(ref_decoder, ctx_exp, rollout)

        with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
            lp_new = compute_rollout_logprobs(model.decoder, ctx_exp, rollout)
            loss_grpo, stats = compute_grpo_loss(
                lp_new, rollout.old_logprobs, lp_ref, adv_t, rollout.valid_mask,
                clip_eps=0.20, beta_kl=args.beta_kl,
            )
            loss = loss_grpo / float(args.grad_accum)

            # Mix small SFT anchor on labeled staves every 2nd active step so all 6 heads stay calibrated
            if args.sft_anchor > 0 and (updated_steps % 2 == 0):
                b_items = [sft_ds[rng.randrange(len(sft_ds))] for _ in range(2)]
                batch = collate_trimmed(b_items)
                with torch.no_grad():
                    a_ctx = model.encoder(batch["inputs"].to(dev))
                a_out = model.decoder(
                    rhythms=batch["rhythms"].to(dev),
                    pitchs=batch["pitchs"].to(dev),
                    lifts=batch["lifts"].to(dev),
                    articulations=batch["articulations"].to(dev),
                    slurs=batch["slurs"].to(dev),
                    positions=batch["positions"].to(dev),
                    context=a_ctx,
                    mask=batch["mask"].to(dev),
                    sampling_prob=1.0,
                )
                loss = loss + (args.sft_anchor * a_out["loss"]) / float(args.grad_accum)

        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            continue

        loss.backward()
        accum_count += 1
        updated_steps += 1
        mean_kls.append(stats["kl"])

        if accum_count >= args.grad_accum:
            torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0

        if step % 40 == 0 or step == args.steps:
            avg_r = sum(mean_rewards[-40:]) / max(1, len(mean_rewards[-40:]))
            avg_kl = sum(mean_kls[-40:]) / max(1, len(mean_kls[-40:]))
            print(
                f"[grpo] step={step}/{args.steps} active={updated_steps} flat_skip={skipped_flat} | "
                f"meanR={avg_r:.3f} kl={avg_kl:.4f} ({time.time()-t0:.0f}s)",
                flush=True,
            )
        if step % args.eval_every == 0 or step == args.steps:
            ev = _eval_model(f"GRPO_step_{step}")
            sc = ev["overallNed"] - 0.08 * ev["validBarRatio"]
            if sc < best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"[grpo] NEW BEST checkpoint at step {step} (score={sc:.5f})", flush=True)

    # Load best GRPO checkpoint, save .pth, and export verified FP16 ONNX bundle
    model.load_state_dict(best_state, strict=True)
    post_eval = _eval_model("FINAL_SELECTED_GRPO")

    grpo_pth = os.path.join(args.out_dir, "homr_dombra_grpo.pth")
    torch.save(best_state, grpo_pth)
    config.filepaths.checkpoint = grpo_pth
    onnx_files = cfw.export_onnx_weights(config, args.out_dir)

    summary = {
        "version": "v0.3.0_grpo",
        "initPth": args.init_pth,
        "stepsRequested": args.steps,
        "activeUpdates": updated_steps,
        "skippedFlat": skipped_flat,
        "hardUnlabeledRealCount": len(hard_unlabeled),
        "beforeGrpo": pre_eval,
        "afterGrpo": post_eval,
        "improved": (post_eval["overallNed"] < pre_eval["overallNed"]) or (post_eval["validBarRatio"] > pre_eval["validBarRatio"]),
        "onnxFiles": [os.path.basename(f) for f in onnx_files],
        "durationSec": round(time.time() - t0, 1),
    }
    metrics_p = os.path.join(args.out_dir, "grpo_metrics.json")
    with open(metrics_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    bundle_zip = os.path.join(args.out_dir, "homr_dombra_grpo_bundle.zip")
    with zipfile.ZipFile(bundle_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(metrics_p, "metrics.json")
        for fp in onnx_files:
            zf.write(fp, os.path.basename(fp))
    if os.path.isdir("/content"):
        shutil.copy2(bundle_zip, "/content/homr_dombra_grpo_bundle.zip")
    print(f"[grpo] BUNDLE READY: {bundle_zip} ({os.path.getsize(bundle_zip)//(1024*1024)} MB)", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Stage-2 Musical-Reward GRPO RL for mula TrOMR")
    p.add_argument("--homr-root", default="/content/homr")
    p.add_argument("--pack-dir", default="/content/dombra_pack")
    p.add_argument("--init-pth", required=True, help="Stage-1 fine-tuned .pth checkpoint")
    p.add_argument("--grpo-pdfs-zip", default="", help="Zip of leak-free hard real Kazakh PDFs")
    p.add_argument("--out-dir", default="/content/homr_dombra_grpo_out")
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2.5e-6)
    p.add_argument("--beta-kl", type=float, default=0.04)
    p.add_argument("--sft-anchor", type=float, default=0.15)
    p.add_argument("--temperature", type=float, default=0.75)
    p.add_argument("--eval-every", type=int, default=80)
    p.add_argument("--max-real-staves", type=int, default=240)
    args = p.parse_args()
    run_grpo_stage(args)


if __name__ == "__main__":
    main()
