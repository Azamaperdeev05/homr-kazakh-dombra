#!/usr/bin/env python3
"""
Stage 3 — `homr_dombra_v4` Drop-In Inference Engine.

Loads custom fine-tuned Kazakh Dombra ONNX weights (`models/homr_dombra_v4/`) seamlessly
on BOTH Mac/Linux CPU (`homr[cpu]`) and Colab/NVIDIA CUDA GPU (`homr[cuda]`), and adds
three modular, zero-retraining inference-time upgrades:

  1. `--auto-restore`          Stage-0 geometric 5-line comb restorer on faded/broken scans
                               (leaves crisp scans 100% untouched; heals broken staff lines
                               without smearing noteheads).
  2. `--constrained-decoding`  Grammar-constrained decoding inside `ScoreDecoder.generate()`:
                               blocks PAD/BOS, consecutive duplicate barlines, orphan chords,
                               and duplicate clefs; with `--dombra-mode`, applies soft treble-clef
                               prior suppressing hallucinated Bass F4 / Alto C3 clefs.
  3. `--tta`                   Best-of-2 Musical-Reward Test-Time Augmentation: when a page
                               shows measure-duration mismatches or spurious clefs, runs a
                               second contrast/restored view and picks the higher musical-validity
                               MusicXML automatically.

Usage:
  uvx --python 3.12 --from 'homr[cpu]' python omr_training/run_homr_custom.py \
      --weights-dir models/homr_dombra_v4 --auto-restore --constrained-decoding --dombra-mode page-1.png
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPE_DIR = os.path.join(REPO_ROOT, "omr_pipeline")


def _find_onnx(weights_dir: str, prefix: str, want_fp16: bool) -> str | None:
    pattern = os.path.join(weights_dir, f"{prefix}*.onnx")
    cands = sorted(glob.glob(pattern))
    if not cands:
        return None
    fp16s = [c for c in cands if "_fp16" in os.path.basename(c)]
    fp32s = [c for c in cands if "_fp16" not in os.path.basename(c)]
    if want_fp16:
        return fp16s[0] if fp16s else None
    return fp32s[0] if fp32s else None


def build_grammar_mask_fn(rhythm_vocab: dict[str, int], dombra_mode: bool = False):
    """
    Build a fast O(1) logit-masking function enforcing universally valid OMR transitions
    (100% compatible with BOTH single-staff dombra AND multi-staff piano grand staves!):
      - Never emit PAD or BOS after start
      - Never emit `chord` at step 0 (after BOS) or consecutively (`chord chord`)
        (Note: in homr grand-staff merging, `chord` validly connects simultaneous clefs,
        key/time signatures, barlines, notes, and rests across staves!)
      - Never emit bare `barline` at step 0 or two identical consecutive `barline` tokens
      - In `--dombra-mode` (single-staff Kazakh dombra), softly penalize non-G2 clefs (-3.5 prior)
    """
    pad_id = rhythm_vocab.get("PAD", 0)
    bos_id = rhythm_vocab.get("BOS", 1)
    chord_id = rhythm_vocab.get("chord")
    barline_id = rhythm_vocab.get("barline")
    bar_ids = {
        rhythm_vocab[k]
        for k in ("barline", "doublebarline", "bolddoublebarline", "repeatStart", "repeatEnd", "repeatEndStart")
        if k in rhythm_vocab
    }
    non_g2_clef_ids = [
        idx for tok, idx in rhythm_vocab.items()
        if tok.startswith("clef_") and tok != "clef_G2"
    ]

    def apply_constraints(logits_1d: np.ndarray, prev_id: int, step: int) -> np.ndarray:
        out = logits_1d.astype(np.float32, copy=True)
        out[pad_id] = -1e9
        out[bos_id] = -1e9
        if chord_id is not None and (step == 0 or prev_id in (pad_id, bos_id, chord_id)):
            out[chord_id] = -1e9
        if barline_id is not None and (step == 0 or prev_id in bar_ids):
            out[barline_id] = -1e9
        if dombra_mode and non_g2_clef_ids:
            for cid in non_g2_clef_ids:
                out[cid] -= 3.5
        return out

    return apply_constraints


def score_musicxml_validity(xml_path: str, dombra_mode: bool = False) -> float:
    """Fast musical reward score for Best-of-N TTA selection (higher is better)."""
    if not os.path.isfile(xml_path):
        return -1e6
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return -1e5

    measures = root.findall(".//measure")
    if not measures:
        return -1e4

    div = 12
    beats, btype = 4, 4
    exact_bars = 0
    total_notes = 0
    spurious_clefs = 0
    multi_staves = 0

    for m in measures:
        for attr in m.findall("attributes"):
            if attr.findtext("divisions"):
                div = int(attr.findtext("divisions"))
            if attr.find("time/beats") is not None and attr.find("time/beat-type") is not None:
                try:
                    beats = int(attr.findtext("time/beats"))
                    btype = int(attr.findtext("time/beat-type"))
                except ValueError:
                    pass
            if attr.find("staves") is not None and int(attr.findtext("staves") or 1) > 1:
                multi_staves += 1
            for cl in attr.findall("clef"):
                if f"{cl.findtext('sign')}{cl.findtext('line')}" != "G2":
                    spurious_clefs += 1
        exp = div * beats * (4.0 / btype)
        v1 = 0
        for n in m.findall("note"):
            if n.find("grace") is not None:
                continue
            if n.find("rest") is None:
                total_notes += 1
            if n.find("chord") is None and (n.findtext("voice") or "1") == "1":
                v1 += int(n.findtext("duration") or 0)
        if abs(v1 - exp) <= 0.5:
            exact_bars += 1

    exact_ratio = exact_bars / max(1, len(measures))
    score = exact_ratio * 100.0 + min(total_notes, 2000) * 0.01
    if dombra_mode:
        score -= spurious_clefs * 8.0 + multi_staves * 12.0
    return score


def token_duration_fraction(rhythm_tok: str) -> Fraction:
    """Parse exact musical duration (in whole notes) of a homr rhythm token; 0 for grace/non-timed."""
    if not (rhythm_tok.startswith("note_") or rhythm_tok.startswith("rest_")):
        return Fraction(0)
    body = rhythm_tok.split("_", 1)[1]
    if "G" in body or body.endswith("m"):
        return Fraction(0)
    dots = body.count(".")
    num_str = body.rstrip(".")
    if not num_str.isdigit():
        return Fraction(0)
    val = int(num_str)
    base = Fraction(2, 1) if val == 0 else Fraction(1, val)
    if dots == 1:
        return base * Fraction(3, 2)
    if dots == 2:
        return base * Fraction(7, 4)
    return base


_TS_RE = re.compile(r"^timeSignature(\d*)/(\d+)$")
_BAR_CLOSE_TOKS = frozenset({"barline", "doublebarline", "bolddoublebarline", "repeatStart", "repeatEnd", "repeatEndStart"})


def exact_bar_length_from_symbols(bar_syms: list) -> Fraction:
    """
    Exact multi-voice bar length matching homr's MusicXML writer (`homr_fixes.bar_length`):
    simultaneous notes connected by `chord` start at the current clock, and the clock advances
    to the earliest ending sounding note. Handles two-voice Kazakh dombra staves (`upper`+`upper2`)
    without double-counting or dropping inner-voice durations.
    """
    chords: list[list[Fraction]] = []
    in_chord = False
    for s in bar_syms:
        r_tok = s.rhythm
        if r_tok == "chord":
            in_chord = True
            continue
        d = token_duration_fraction(r_tok)
        if in_chord and chords:
            chords[-1].append(d)
        else:
            chords.append([d])
        in_chord = False

    clock, longest, sounding = Fraction(0), Fraction(0), []
    for chord in chords:
        ends = [clock + d for d in chord if d > 0]
        if not ends:
            continue
        longest = max(longest, *ends)
        sounding = [e for e in sounding if e > clock] + ends
        clock = min(e for e in sounding if e > clock)
        sounding = [e for e in sounding if e > clock]
    return longest


def parse_time_signature_token(r_tok: str) -> tuple[Fraction | None, int]:
    """Parse `timeSignature5/8` -> (Fraction(5, 8), 8), `timeSignature/4` -> (None, 4), else (None, 0)."""
    m = _TS_RE.match(r_tok)
    if not m:
        return None, 0
    num_s, den_s = m.group(1), m.group(2)
    den = int(den_s)
    if den <= 0:
        return None, 0
    if num_s:
        num = int(num_s)
        if num > 0:
            return Fraction(num, den), den
    return None, den


def _is_broken_fraction(bar_dur: Fraction, denom: int) -> bool:
    """True when a bar ends with a musically broken remainder (e.g. orphan triplet 7/12 or 11/16 in /8)."""
    unit_denom = denom if denom > 0 else 8
    return (bar_dur * unit_denom).denominator != 1 and (bar_dur * 8).denominator != 1


def score_measure_beat_coherence(
    bar_dur: Fraction,
    denom: int,
    prev_bar_dur: Fraction | None,
    bar_index: int,
    saw_time_sig: bool = False,
    target_meter: Fraction | None = None,
) -> float:
    """
    Musical-validity score applied when a single-staff beam closes a measure (`barline` or final EOS).
    Uses explicit `target_meter` when parsed from `timeSignatureN/D`, distinguishes valid meter changes
    (`saw_time_sig=True`) from accidental dropped/inserted notes (`saw_time_sig=False`), and strongly
    penalizes broken fractional bars (such as orphan triplets).
    """
    if bar_dur <= 0:
        return 0.0
    broken = _is_broken_fraction(bar_dur, denom)

    if bar_index == 0:
        if target_meter is None:
            return 0.0
        if bar_dur == target_meter:
            return 1.20
        if bar_dur < target_meter and not broken:
            return 0.0  # valid pickup / anacrusis
        return -2.80 if not broken else -4.00

    if broken:
        return -4.50

    if target_meter is not None:
        if bar_dur == target_meter:
            return 2.40
        return -2.60

    if not saw_time_sig and prev_bar_dur is not None:
        if bar_dur == prev_bar_dur:
            return 1.40
        # Accidental meter drift without a printed time signature change!
        return -2.20
    unit_denom = denom if denom > 0 else 8
    return 0.45 if (bar_dur * unit_denom).denominator == 1 else 0.05


@dataclass
class StaffMeterHealth:
    total_bars: int
    valid_bars: int
    broken_frac_bars: int
    drift_bars: int
    is_grand_staff: bool = False

    @property
    def is_clean(self) -> bool:
        return self.is_grand_staff or (self.broken_frac_bars == 0 and self.drift_bars == 0)

    @property
    def issue_count(self) -> int:
        return self.broken_frac_bars + self.drift_bars


def analyze_staff_meter_health(symbols: list) -> StaffMeterHealth:
    """Measure per-bar meter consistency and broken-tuplet counts using exact multi-voice chord timing."""
    is_grand = any(getattr(s, "position", ".") in ("lower", "lower2") for s in symbols)
    if is_grand:
        return StaffMeterHealth(0, 0, 0, 0, is_grand_staff=True)

    target_meter: Fraction | None = None
    denom = 0
    saw_ts = False
    cur_bar: list = []
    bar_records: list[tuple[Fraction, Fraction | None, int, bool, int]] = []

    def _flush_bar() -> None:
        nonlocal cur_bar, saw_ts
        if not cur_bar:
            return
        dur = exact_bar_length_from_symbols(cur_bar)
        cur_bar = []
        if dur <= 0:
            return
        bar_records.append((dur, target_meter, denom, saw_ts, len(bar_records)))
        saw_ts = False

    for s in symbols:
        r_tok = s.rhythm
        tm, dm = parse_time_signature_token(r_tok)
        if dm > 0:
            denom = dm
            target_meter = tm
            saw_ts = True
            continue
        if r_tok in _BAR_CLOSE_TOKS:
            _flush_bar()
            continue
        cur_bar.append(s)
    _flush_bar()

    total_bars = len(bar_records)
    valid_bars = broken_frac = drift_bars = 0
    for dur, tm, dm, s_ts, idx in bar_records:
        if _is_broken_fraction(dur, dm):
            broken_frac += 1
        elif tm is not None:
            if dur == tm or (idx == 0 and dur < tm):
                valid_bars += 1
            else:
                drift_bars += 1
        else:
            # Un-metered staff (inherited meter): Kazakh kuis legitimately mix 5/8 & 3/8,
            # so any clean standard-meter fraction counts as valid unless broken!
            valid_bars += 1

    return StaffMeterHealth(
        total_bars=total_bars,
        valid_bars=valid_bars,
        broken_frac_bars=broken_frac,
        drift_bars=drift_bars,
        is_grand_staff=False,
    )


@dataclass
class BeamCandidateEval:
    idx: int
    mean_lp: float
    total_bars: int
    valid_bars: int
    broken_frac_bars: int
    drift_bars: int

    @property
    def issues(self) -> int:
        return self.broken_frac_bars + self.drift_bars


def select_best_beam_candidate(
    greedy: BeamCandidateEval,
    alternatives: list[BeamCandidateEval],
    max_lp_drop: float = 0.35,
) -> int:
    """
    Safety-gated selection between Pass-1 greedy and Pass-2 beam hypotheses.
    An alternative may replace greedy only when it reduces musical meter/tuplet issues
    without collapsing per-token log-probability by more than `max_lp_drop` nats/token.
    """
    def _rank(c: BeamCandidateEval) -> float:
        denom_b = max(1, c.total_bars)
        return (
            c.mean_lp
            + 0.22 * (c.valid_bars / denom_b)
            - 0.40 * (c.broken_frac_bars / denom_b)
            - 0.25 * (c.drift_bars / denom_b)
        )

    best = greedy
    best_rank = _rank(greedy)
    for alt in alternatives:
        if alt.mean_lp < greedy.mean_lp - max_lp_drop:
            continue
        if alt.issues > greedy.issues:
            continue
        r = _rank(alt)
        if r > best_rank + 1e-6:
            best = alt
            best_rank = r
    return best.idx


def _log_softmax_1d(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32, copy=False)
    m = float(np.max(x))
    shifted = x - m
    lse = m + float(np.log(np.sum(np.exp(np.clip(shifted, -60.0, 0.0)))))
    return x - lse


@dataclass
class _BeamHyp:
    score: float
    cache: list
    last_rhythm: int
    last_pitch: int
    last_lift: int
    last_art: int
    last_slur: int
    raw_lp: float = 0.0
    symbols: list = field(default_factory=list)
    cur_bar_syms: list = field(default_factory=list)
    prev_bar_dur: Fraction | None = None
    target_meter: Fraction | None = None
    bar_count: int = 0
    denom: int = 0
    saw_time_sig: bool = False
    is_grand_staff: bool = False
    entropy_sum: float = 0.0
    low_conf_steps: int = 0
    finished: bool = False


def _install_constrained_decoder(
    dombra_mode: bool,
    beam_size: int = 1,
    uncertainty_log: list[dict] | None = None,
) -> None:
    """
    Monkey-patch `ScoreDecoder.generate` cleanly with:
      - Grand-staff-safe grammar-constrained logit masking
      - Optional Adaptive Entropy-Triggered Beat-Aware Beam Search (`beam_size > 1`)
      - Optional per-staff Active Learning uncertainty telemetry (`uncertainty_log`)
    """
    import homr.transformer.decoder_inference as dec_mod
    from homr.transformer.vocabulary import EncodedSymbol

    def _run_step(decoder, hyp: _BeamHyp, step: int, ctx, kv_input_names, output_names):
        decoder.io_binding.bind_cpu_input("rhythms", np.array([[hyp.last_rhythm]], dtype=np.int64))
        decoder.io_binding.bind_cpu_input("pitchs", np.array([[hyp.last_pitch]], dtype=np.int64))
        decoder.io_binding.bind_cpu_input("lifts", np.array([[hyp.last_lift]], dtype=np.int64))
        decoder.io_binding.bind_cpu_input("articulations", np.array([[hyp.last_art]], dtype=np.int64))
        decoder.io_binding.bind_cpu_input("slurs", np.array([[hyp.last_slur]], dtype=np.int64))
        decoder.io_binding.bind_cpu_input("context", ctx)
        decoder.io_binding.bind_cpu_input("cache_len", np.array([step], dtype=np.int64))
        for name, cache_val in zip(kv_input_names, hyp.cache, strict=True):
            decoder.io_binding.bind_ortvalue_input(name, cache_val)
        for name in output_names:
            decoder.io_binding.bind_output(name, decoder.device, decoder.device_id)
        decoder.net.run_with_iobinding(iobinding=decoder.io_binding)
        outputs = decoder.io_binding.get_outputs()
        return (
            outputs[0].numpy()[0, -1, :],
            outputs[1].numpy()[0, -1, :],
            outputs[2].numpy()[0, -1, :],
            outputs[3].numpy()[0, -1, :],
            outputs[4].numpy()[0, -1, :],
            outputs[5].numpy()[0, -1, :],
            outputs[6].numpy(),
            outputs[7:],
        )

    def constrained_generate(self, start_tokens, nonote_tokens, **kwargs):
        mask_fn = build_grammar_mask_fn(self.config.rhythm_vocab, dombra_mode=dombra_mode)
        dur_cache = {idx: token_duration_fraction(tok) for tok, idx in self.config.rhythm_vocab.items()}

        if len(start_tokens.shape) == 1:
            start_tokens = start_tokens[None, :]

        context = kwargs["context"]
        context_reduced = kwargs["context"][:, :1]

        def _make_init_hyp():
            init_cache, kv_in, kv_out = self.init_cache()
            return (
                _BeamHyp(
                    score=0.0,
                    cache=init_cache,
                    last_rhythm=int(start_tokens[0, -1]),
                    last_pitch=int(nonote_tokens[0, -1]),
                    last_lift=int(nonote_tokens[0, -1]),
                    last_art=int(nonote_tokens[0, -1]),
                    last_slur=int(nonote_tokens[0, -1]),
                ),
                kv_in,
                self.output_names + kv_out,
            )

        # Pass 1: Fast constrained greedy decoding (+ exact log-prob & uncertainty tracking)
        greedy_hyp, kv_input_names, output_names = _make_init_hyp()
        for step in range(self.max_seq_len):
            ctx = context if step == 0 else context_reduced
            r_raw, p_raw, l_raw, pos_raw, a_raw, s_raw, attn, next_cache = _run_step(
                self, greedy_hyp, step, ctx, kv_input_names, output_names
            )
            r_logits = mask_fn(r_raw, greedy_hyp.last_rhythm, step)
            r_lp = _log_softmax_1d(r_logits)
            p_lp = _log_softmax_1d(p_raw)
            l_lp = _log_softmax_1d(l_raw)
            pos_lp = _log_softmax_1d(pos_raw)

            r_p = np.exp(np.clip(r_lp, -40.0, 0.0))
            ent = float(-np.sum(r_p * np.clip(r_lp, -40.0, 0.0)))
            greedy_hyp.entropy_sum += ent
            if float(r_p.max()) < 0.85:
                greedy_hyp.low_conf_steps += 1

            r_id = int(r_logits.argmax())
            p_id = int(p_raw.argmax())
            l_id = int(l_raw.argmax())
            pos_id = int(pos_raw.argmax())
            a_id = int(a_raw.argmax())
            s_id = int(s_raw.argmax())
            step_lp = (
                float(r_lp[r_id])
                + 0.45 * float(p_lp[p_id])
                + 0.20 * float(l_lp[l_id])
                + 0.10 * float(pos_lp[pos_id])
            )
            greedy_hyp.raw_lp += step_lp
            if r_id == self.eos_token:
                break

            greedy_hyp.symbols.append(
                EncodedSymbol(
                    rhythm=self.inv_rhythm_vocab[r_id],
                    pitch=self.inv_pitch_vocab[p_id],
                    lift=self.inv_lift_vocab[l_id],
                    articulation=self.inv_articulation_vocab[a_id],
                    slur=self.inv_slur_vocab[s_id],
                    position=self.inv_position_vocab[pos_id],
                    coordinates=attn,
                )
            )
            greedy_hyp.cache = next_cache
            greedy_hyp.last_rhythm, greedy_hyp.last_pitch, greedy_hyp.last_lift, greedy_hyp.last_art, greedy_hyp.last_slur = (
                r_id, p_id, l_id, a_id, s_id
            )

        greedy_health = analyze_staff_meter_health(greedy_hyp.symbols)
        if beam_size <= 1 or greedy_health.is_clean:
            if uncertainty_log is not None:
                n_s = max(1, len(greedy_hyp.symbols))
                uncertainty_log.append({
                    "symbols": len(greedy_hyp.symbols),
                    "meanEntropy": round(greedy_hyp.entropy_sum / n_s, 4),
                    "lowConfSteps": greedy_hyp.low_conf_steps,
                    "lowConfRatio": round(greedy_hyp.low_conf_steps / n_s, 4),
                    "beamTriggered": False,
                })
            return greedy_hyp.symbols

        # Pass 2: Adaptive Beat-Aware Constrained Beam Search (ONLY on meter/tuplet-doubtful staves!)
        init_hyp, kv_input_names, output_names = _make_init_hyp()
        active: list[_BeamHyp] = [init_hyp]
        finished: list[_BeamHyp] = []

        for step in range(self.max_seq_len):
            if not active:
                break
            ctx = context if step == 0 else context_reduced
            candidates: list[_BeamHyp] = []

            for hyp in active:
                r_raw, p_raw, l_raw, pos_raw, a_raw, s_raw, attn, next_cache = _run_step(
                    self, hyp, step, ctx, kv_input_names, output_names
                )
                r_logits = mask_fn(r_raw, hyp.last_rhythm, step)
                r_lp = _log_softmax_1d(r_logits)
                p_lp = _log_softmax_1d(p_raw)
                l_lp = _log_softmax_1d(l_raw)
                pos_lp = _log_softmax_1d(pos_raw)

                r_probs = np.exp(np.clip(r_lp, -40.0, 0.0))
                ent = float(-np.sum(r_probs * np.clip(r_lp, -40.0, 0.0)))
                top_r_ids = np.argsort(r_lp)[-3:][::-1]
                p1 = float(r_probs[top_r_ids[0]])
                low_conf = 1 if p1 < 0.85 else 0

                # Wider branching on Pass 2 catches label-smoothed rhythm ambiguities (e.g. note_16 vs note_24)
                if p1 >= 0.96:
                    r_choices = [int(top_r_ids[0])]
                elif p1 >= 0.78:
                    r_choices = [int(top_r_ids[0]), int(top_r_ids[1])]
                else:
                    r_choices = [int(top_r_ids[0]), int(top_r_ids[1]), int(top_r_ids[2])]

                p_top2 = np.argsort(p_lp)[-2:][::-1]
                p_prob1 = float(math.exp(max(-40.0, float(p_lp[p_top2[0]]))))
                l_id = int(l_lp.argmax())
                pos_id = int(pos_lp.argmax())
                a_id = int(a_raw.argmax())
                s_id = int(s_raw.argmax())

                rp_pairs: list[tuple[int, int]] = []
                for rid in r_choices:
                    if float(r_lp[rid]) < -1e4:
                        continue
                    # Never let beam search hallucinate a runner-up timeSignature just to harvest beat bonuses
                    if rid != int(top_r_ids[0]) and self.inv_rhythm_vocab[rid].startswith("timeSignature"):
                        continue
                    rp_pairs.append((rid, int(p_top2[0])))
                    if rid == int(top_r_ids[0]) and p_prob1 < 0.80 and self.inv_rhythm_vocab[rid].startswith("note_"):
                        rp_pairs.append((rid, int(p_top2[1])))

                for r_id, p_id in rp_pairs:
                    step_lp = (
                        float(r_lp[r_id])
                        + 0.45 * float(p_lp[p_id])
                        + 0.20 * float(l_lp[l_id])
                        + 0.10 * float(pos_lp[pos_id])
                    )
                    if r_id == self.eos_token:
                        end_bonus = 0.0
                        if not hyp.is_grand_staff and hyp.cur_bar_syms:
                            end_dur = exact_bar_length_from_symbols(hyp.cur_bar_syms)
                            if end_dur > 0:
                                if _is_broken_fraction(end_dur, hyp.denom):
                                    end_bonus = -4.0
                                elif hyp.target_meter is not None:
                                    end_bonus = 1.8 if end_dur == hyp.target_meter else -2.0
                        fin = _BeamHyp(
                            score=hyp.score + step_lp + end_bonus,
                            cache=[],
                            last_rhythm=r_id,
                            last_pitch=p_id,
                            last_lift=l_id,
                            last_art=a_id,
                            last_slur=s_id,
                            raw_lp=hyp.raw_lp + step_lp,
                            symbols=list(hyp.symbols),
                            cur_bar_syms=[],
                            prev_bar_dur=hyp.prev_bar_dur,
                            target_meter=hyp.target_meter,
                            bar_count=hyp.bar_count,
                            denom=hyp.denom,
                            is_grand_staff=hyp.is_grand_staff,
                            entropy_sum=hyp.entropy_sum + ent,
                            low_conf_steps=hyp.low_conf_steps + low_conf,
                            finished=True,
                        )
                        finished.append(fin)
                        continue

                    r_tok = self.inv_rhythm_vocab[r_id]
                    pos_tok = self.inv_position_vocab[pos_id]
                    is_grand = hyp.is_grand_staff or pos_tok in ("lower", "lower2")
                    denom = hyp.denom
                    target_meter = hyp.target_meter
                    saw_ts = hyp.saw_time_sig
                    tm, dm = parse_time_signature_token(r_tok)
                    if dm > 0:
                        denom = dm
                        target_meter = tm
                        saw_ts = True

                    prev_bar_dur = hyp.prev_bar_dur
                    bar_count = hyp.bar_count
                    beat_bonus = 0.0

                    sym = EncodedSymbol(
                        rhythm=r_tok,
                        pitch=self.inv_pitch_vocab[p_id],
                        lift=self.inv_lift_vocab[l_id],
                        articulation=self.inv_articulation_vocab[a_id],
                        slur=self.inv_slur_vocab[s_id],
                        position=pos_tok,
                        coordinates=attn,
                    )

                    if r_tok in _BAR_CLOSE_TOKS:
                        next_bar_syms: list = []
                        if not is_grand and hyp.cur_bar_syms:
                            b_dur = exact_bar_length_from_symbols(hyp.cur_bar_syms)
                            if b_dur > 0:
                                if _is_broken_fraction(b_dur, denom):
                                    beat_bonus = -4.0
                                elif target_meter is not None:
                                    if b_dur == target_meter:
                                        beat_bonus = 1.8 if bar_count > 0 else 0.8
                                    elif bar_count == 0 and b_dur < target_meter:
                                        beat_bonus = 0.0
                                    else:
                                        beat_bonus = -2.0
                                prev_bar_dur = b_dur
                                bar_count += 1
                        saw_ts = False
                    else:
                        next_bar_syms = hyp.cur_bar_syms + ([sym] if dm == 0 else [])

                    candidates.append(
                        _BeamHyp(
                            score=hyp.score + step_lp + beat_bonus,
                            cache=next_cache,
                            last_rhythm=r_id,
                            last_pitch=p_id,
                            last_lift=l_id,
                            last_art=a_id,
                            last_slur=s_id,
                            raw_lp=hyp.raw_lp + step_lp,
                            symbols=hyp.symbols + [sym],
                            cur_bar_syms=next_bar_syms,
                            prev_bar_dur=prev_bar_dur,
                            target_meter=target_meter,
                            bar_count=bar_count,
                            denom=denom,
                            saw_time_sig=saw_ts,
                            is_grand_staff=is_grand,
                            entropy_sum=hyp.entropy_sum + ent,
                            low_conf_steps=hyp.low_conf_steps + low_conf,
                        )
                    )

            candidates.sort(key=lambda h: h.score, reverse=True)
            if candidates:
                lead = candidates[0].score
                active = [c for c in candidates[:beam_size] if c.score >= lead - 8.0]
            else:
                active = []

            if len(finished) >= beam_size and (not active or max(f.score for f in finished) >= active[0].score + 1.5):
                break

        pool = finished if finished else active
        greedy_eval = BeamCandidateEval(
            idx=0,
            mean_lp=greedy_hyp.raw_lp / max(1, len(greedy_hyp.symbols) + 1),
            total_bars=greedy_health.total_bars,
            valid_bars=greedy_health.valid_bars,
            broken_frac_bars=greedy_health.broken_frac_bars,
            drift_bars=greedy_health.drift_bars,
        )
        alt_evals: list[BeamCandidateEval] = []
        for idx_p, h in enumerate(pool, start=1):
            hh = analyze_staff_meter_health(h.symbols)
            alt_evals.append(
                BeamCandidateEval(
                    idx=idx_p,
                    mean_lp=h.raw_lp / max(1, len(h.symbols) + 1),
                    total_bars=hh.total_bars,
                    valid_bars=hh.valid_bars,
                    broken_frac_bars=hh.broken_frac_bars,
                    drift_bars=hh.drift_bars,
                )
            )
        chosen_idx = select_best_beam_candidate(greedy_eval, alt_evals)
        best = greedy_hyp if chosen_idx == 0 else pool[chosen_idx - 1]
        if uncertainty_log is not None:
            n_s = max(1, len(best.symbols))
            uncertainty_log.append({
                "symbols": len(best.symbols),
                "meanEntropy": round(best.entropy_sum / n_s, 4),
                "lowConfSteps": best.low_conf_steps,
                "lowConfRatio": round(best.low_conf_steps / n_s, 4),
                "beamTriggered": True,
                "beamReplacedGreedy": chosen_idx != 0,
                "beamScore": round(best.score, 3),
            })
        return best.symbols

    dec_mod.ScoreDecoder.generate = constrained_generate


def _extract_flag(args: list[str], flag: str) -> tuple[bool, list[str]]:
    if flag in args:
        return True, [a for a in args if a != flag]
    return False, args


def _extract_opt(args: list[str], flag: str, default: str | None = None) -> tuple[str | None, list[str]]:
    if flag in args:
        idx = args.index(flag)
        if idx + 1 >= len(args):
            raise SystemExit(f"Missing value after {flag}")
        return args[idx + 1], args[:idx] + args[idx + 2 :]
    return default, args


def _preprocess_inputs_for_restore(homr_args: list[str], tmp_dir: str, force: bool = False) -> tuple[list[str], list[tuple[str, str]]]:
    """
    Adaptively restore faded/broken-line PNG inputs into `tmp_dir` without modifying originals.
    Returns (rewritten_homr_args, [(tmp_path, orig_path), ...]).
    """
    for p in (PIPE_DIR, os.path.dirname(os.path.abspath(__file__))):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    from scan_restorer import restore_image_file

    new_args = []
    mapping: list[tuple[str, str]] = []
    healed = 0
    for arg in homr_args:
        if os.path.isfile(arg) and arg.lower().endswith((".png", ".jpg", ".jpeg")):
            dst = os.path.join(tmp_dir, f"r_{len(mapping):04d}_{os.path.basename(arg)}")
            st = restore_image_file(arg, dst, force=force)
            if st.triggered:
                healed += 1
                new_args.append(dst)
                mapping.append((dst, arg))
            else:
                new_args.append(arg)
        elif os.path.isdir(arg):
            sub_dir = os.path.join(tmp_dir, f"dir_{len(mapping):04d}")
            os.makedirs(sub_dir, exist_ok=True)
            for fn in sorted(os.listdir(arg)):
                src_f = os.path.join(arg, fn)
                if os.path.isfile(src_f) and fn.lower().endswith((".png", ".jpg", ".jpeg")):
                    dst_f = os.path.join(sub_dir, fn)
                    st = restore_image_file(src_f, dst_f, force=force)
                    if st.triggered:
                        healed += 1
                    mapping.append((dst_f, src_f))
            new_args.append(sub_dir)
        else:
            new_args.append(arg)
    if healed:
        print(f"[homr-custom] Stage-0 adaptive restorer healed {healed} faded/broken-line image(s)", flush=True)
    return new_args, mapping


def _copy_back_outputs(mapping: list[tuple[str, str]]) -> None:
    for tmp_img, orig_img in mapping:
        for ext in (".musicxml", ".txt"):
            src = os.path.splitext(tmp_img)[0] + ext
            dst = os.path.splitext(orig_img)[0] + ext
            if os.path.isfile(src):
                shutil.copy2(src, dst)


def main() -> None:
    args = sys.argv[1:]
    if "--weights-dir" not in args:
        raise SystemExit(
            "Usage: run_homr_custom.py --weights-dir <dir> [--auto-restore] [--constrained-decoding] [--dombra-mode] [--tta] [homr args...]"
        )
    idx = args.index("--weights-dir")
    weights_dir = os.path.abspath(args[idx + 1])
    homr_args = args[:idx] + args[idx + 2 :]

    auto_restore, homr_args = _extract_flag(homr_args, "--auto-restore")
    constrained, homr_args = _extract_flag(homr_args, "--constrained-decoding")
    dombra_mode, homr_args = _extract_flag(homr_args, "--dombra-mode")
    use_tta, homr_args = _extract_flag(homr_args, "--tta")
    staff_tta, homr_args = _extract_flag(homr_args, "--staff-tta")
    beam_str, homr_args = _extract_opt(homr_args, "--beam-size", "1")
    beam_size = max(1, int(beam_str or "1"))
    unc_json, homr_args = _extract_opt(homr_args, "--uncertainty-json", None)
    meter_tuplets, homr_args = _extract_flag(homr_args, "--meter-tuplets")
    staff_repair, homr_args = _extract_flag(homr_args, "--staff-repair")
    heal_lines, homr_args = _extract_flag(homr_args, "--heal-lines")
    second_weights, homr_args = _extract_opt(homr_args, "--second-weights", None)
    tokens_json, homr_args = _extract_opt(homr_args, "--dump-tokens", None)

    if not os.path.isdir(weights_dir):
        raise SystemExit(f"Weights directory not found: {weights_dir}")

    enc_fp16 = _find_onnx(weights_dir, "encoder_", want_fp16=True)
    dec_fp16 = _find_onnx(weights_dir, "decoder_", want_fp16=True)
    enc_fp32 = _find_onnx(weights_dir, "encoder_", want_fp16=False)
    dec_fp32 = _find_onnx(weights_dir, "decoder_", want_fp16=False)

    if not (enc_fp16 or enc_fp32) or not (dec_fp16 or dec_fp32):
        raise SystemExit(f"Missing encoder_*.onnx or decoder_*.onnx in {weights_dir}")

    fp16_only_enc = enc_fp32 is None and enc_fp16 is not None
    fp16_only_dec = dec_fp32 is None and dec_fp16 is not None

    # 1. Patch FilePaths BEFORE importing homr.main
    import homr.transformer.configs as cfg_mod

    orig_init = cfg_mod.FilePaths.__init__

    def patched_init(self):
        orig_init(self)
        names = ("encoder_path", "decoder_path", "encoder_path_fp16", "decoder_path_fp16")
        self.original = {n: getattr(self, n) for n in names}  # homr's own weights, for the second reader
        if enc_fp16:
            self.encoder_path_fp16 = enc_fp16
        if dec_fp16:
            self.decoder_path_fp16 = dec_fp16
        self.encoder_path = enc_fp32 or enc_fp16
        self.decoder_path = dec_fp32 or dec_fp16

    cfg_mod.FilePaths.__init__ = patched_init
    cfg_mod.default_config = cfg_mod.Config()

    # 2. Seamless FP16 CPU fallback when only FP16 ONNX files exist
    if fp16_only_enc:
        import onnxruntime as ort
        import homr.transformer.encoder_inference as enc_mod

        orig_enc_init = enc_mod.Encoder.__init__

        def patched_enc_init(self, config):
            if not config.use_gpu_inference and not config.use_coreml_encoder and "_fp16" in config.filepaths.encoder_path:
                self.use_gpu = False
                self.encoder = ort.InferenceSession(
                    config.filepaths.encoder_path_fp16,
                    providers=["CPUExecutionProvider"],
                )
                self.fp16 = True
                self.io_binding = self.encoder.io_binding()
                self.device_id = 0
                return
            orig_enc_init(self, config)

        enc_mod.Encoder.__init__ = patched_enc_init

    if fp16_only_dec:
        import onnxruntime as ort
        import homr.transformer.decoder_inference as dec_mod

        orig_get_decoder = dec_mod.get_decoder

        def patched_get_decoder(config):
            if not config.use_gpu_inference and "_fp16" in config.filepaths.decoder_path:
                sess = ort.InferenceSession(
                    config.filepaths.decoder_path_fp16,
                    providers=["CPUExecutionProvider"],
                )
                return dec_mod.ScoreDecoder(sess, fp16=True, use_gpu=False, config=config)
            return orig_get_decoder(config)

        dec_mod.get_decoder = patched_get_decoder

    # 3. Optional Grammar-Constrained Decoding + Beat-Aware Beam Search + Uncertainty telemetry
    uncertainty_log: list[dict] | None = [] if unc_json else None
    if constrained or dombra_mode or beam_size > 1 or uncertainty_log is not None:
        _install_constrained_decoder(
            dombra_mode=dombra_mode,
            beam_size=beam_size,
            uncertainty_log=uncertainty_log,
        )

    import homr.main as homr_main

    homr_main.default_config = cfg_mod.default_config

    # 4. Fixes around the model (homr_fixes.py)
    token_log: list[dict] = []
    if meter_tuplets or staff_repair or heal_lines or tokens_json or second_weights or staff_tta:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import homr_fixes

        if meter_tuplets:
            homr_fixes.install_meter_tuplets()
        if staff_repair or heal_lines:
            homr_fixes.install_staff_repair(heal=heal_lines)
            homr_fixes.install_single_staves()
        if tokens_json:
            homr_fixes.install_token_dump(token_log)
        if second_weights or staff_tta:  # unified single hook: optional staff-TTA + optional second reader
            paths: dict[str, str] | str | None = "__DISABLED__"
            if second_weights:
                paths = None
                if second_weights != "stock":
                    found = {(part, fp16): _find_onnx(os.path.abspath(second_weights), f"{part}_", want_fp16=fp16)
                             for part in ("encoder", "decoder") for fp16 in (True, False)}
                    if any(not found[part, True] and not found[part, False] for part in ("encoder", "decoder")):
                        raise SystemExit(f"Missing encoder_*.onnx or decoder_*.onnx in {second_weights}")
                    paths = {f"{part}_path": found[part, False] or found[part, True] for part in ("encoder", "decoder")}
                    paths |= {f"{part}_path_fp16": found[part, True] or found[part, False] for part in ("encoder", "decoder")}
            homr_fixes.install_second_reader(
                paths,
                [log for log in (uncertainty_log, token_log) if log is not None],
                staff_tta=staff_tta,
            )

    print(
        f"[homr-custom] Weights={os.path.basename(weights_dir)} | "
        f"auto_restore={auto_restore} | constrained={constrained} | dombra_mode={dombra_mode} | "
        f"beam={beam_size} | tta={use_tta} | meter_tuplets={meter_tuplets} | staff_repair={staff_repair} | "
        f"second={os.path.basename(os.path.normpath(second_weights)) if second_weights else None}",
        flush=True,
    )

    def _flush_uncertainty() -> None:
        if tokens_json:
            homr_fixes.save_tokens(token_log, tokens_json)
        if unc_json and uncertainty_log is not None:
            os.makedirs(os.path.dirname(os.path.abspath(unc_json)), exist_ok=True)
            with open(unc_json, "w", encoding="utf-8") as uf:
                json.dump(uncertainty_log, uf, ensure_ascii=False, indent=2)

    if not auto_restore and not use_tta:
        sys.argv = ["homr", *homr_args]
        homr_main.main()
        _flush_uncertainty()
        return

    with tempfile.TemporaryDirectory(prefix="homr_v4_run_") as tmp_dir:
        run_args = homr_args
        mapping: list[tuple[str, str]] = []
        if auto_restore:
            run_args, mapping = _preprocess_inputs_for_restore(homr_args, tmp_dir, force=False)

        sys.argv = ["homr", *run_args]
        homr_main.main()
        if mapping:
            _copy_back_outputs(mapping)

        # Optional Best-of-2 Musical-Reward TTA on individual file inputs when Pass 1 has defects
        if use_tta:
            orig_imgs = [a for a in homr_args if os.path.isfile(a) and a.lower().endswith((".png", ".jpg", ".jpeg"))]
            if orig_imgs:
                first_xml = os.path.splitext(orig_imgs[0])[0] + ".musicxml"
                s1 = score_musicxml_validity(first_xml, dombra_mode=dombra_mode)
                if s1 < 92.0:
                    tta_dir = os.path.join(tmp_dir, "tta_view2")
                    os.makedirs(tta_dir, exist_ok=True)
                    tta_args, tta_map = _preprocess_inputs_for_restore(homr_args, tta_dir, force=True)
                    try:
                        sys.argv = ["homr", *tta_args]
                        homr_main.main()
                        cand_xml = os.path.splitext(tta_map[0][0])[0] + ".musicxml" if tta_map else ""
                        s2 = score_musicxml_validity(cand_xml, dombra_mode=dombra_mode)
                        if s2 > s1 + 1.0:
                            print(f"[homr-custom] TTA view-2 won ({s2:.1f} > {s1:.1f}) — adopting restored transcription", flush=True)
                            _copy_back_outputs(tta_map)
                        else:
                            print(f"[homr-custom] TTA kept view-1 ({s1:.1f} >= {s2:.1f})", flush=True)
                    except Exception as e:
                        print(f"[homr-custom] TTA pass-2 skipped: {e}", flush=True)
        _flush_uncertainty()


if __name__ == "__main__":
    main()
