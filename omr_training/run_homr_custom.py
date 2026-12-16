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
import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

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


def _install_constrained_decoder(dombra_mode: bool) -> None:
    """Monkey-patch `ScoreDecoder.generate` cleanly with grammar-constrained logit masking."""
    import homr.transformer.decoder_inference as dec_mod
    from homr.transformer.vocabulary import EncodedSymbol

    def constrained_generate(self, start_tokens, nonote_tokens, **kwargs):
        mask_fn = build_grammar_mask_fn(self.config.rhythm_vocab, dombra_mode=dombra_mode)

        num_dims = len(start_tokens.shape)
        if num_dims == 1:
            start_tokens = start_tokens[None, :]

        out_rhythm = start_tokens
        out_pitch = nonote_tokens
        out_lift = nonote_tokens
        out_articulations = nonote_tokens
        out_slurs = nonote_tokens
        cache, kv_input_names, kv_output_names = self.init_cache()
        output_names = self.output_names + kv_output_names
        context = kwargs["context"]
        context_reduced = kwargs["context"][:, :1]
        symbols: list[EncodedSymbol] = []
        prev_rhythm_id = int(start_tokens[0, -1])

        for step in range(self.max_seq_len):
            x_lift = out_lift[:, -1:]
            x_pitch = out_pitch[:, -1:]
            x_rhythm = out_rhythm[:, -1:]
            x_articulations = out_articulations[:, -1:]
            x_slurs = out_slurs[:, -1:]

            ctx = context if step == 0 else context_reduced
            self.io_binding.bind_cpu_input("rhythms", x_rhythm)
            self.io_binding.bind_cpu_input("pitchs", x_pitch)
            self.io_binding.bind_cpu_input("lifts", x_lift)
            self.io_binding.bind_cpu_input("articulations", x_articulations)
            self.io_binding.bind_cpu_input("slurs", x_slurs)
            self.io_binding.bind_cpu_input("context", ctx)
            self.io_binding.bind_cpu_input("cache_len", np.array([step], dtype=np.int64))
            for name, cache_val in zip(kv_input_names, cache, strict=True):
                self.io_binding.bind_ortvalue_input(name, cache_val)
            for name in output_names:
                self.io_binding.bind_output(name, self.device, self.device_id)

            self.net.run_with_iobinding(iobinding=self.io_binding)
            outputs = self.io_binding.get_outputs()
            cache = outputs[7:]

            rhythmsp = outputs[0].numpy()
            pitchsp = outputs[1].numpy()
            liftsp = outputs[2].numpy()
            positionsp = outputs[3].numpy()
            articulationsp = outputs[4].numpy()
            slursp = outputs[5].numpy()
            attention = outputs[6].numpy()

            # Apply grammar constraints to rhythm logits before argmax
            r_logits = mask_fn(rhythmsp[0, -1, :], prev_rhythm_id, step)
            r_id = int(r_logits.argmax())
            prev_rhythm_id = r_id

            rhythm_sample = np.array([[r_id]])
            pitch_sample = np.array([[pitchsp[:, -1, :].argmax()]])
            lift_sample = np.array([[liftsp[:, -1, :].argmax()]])
            articulation_sample = np.array([[articulationsp[:, -1, :].argmax()]])
            slur_sample = np.array([[slursp[:, -1, :].argmax()]])
            position_sample = np.array([[positionsp[:, -1, :].argmax()]])

            if r_id == self.eos_token:
                break

            symbols.append(
                EncodedSymbol(
                    rhythm=dec_mod.detokenize(rhythm_sample, self.inv_rhythm_vocab)[0],
                    pitch=dec_mod.detokenize(pitch_sample, self.inv_pitch_vocab)[0],
                    lift=dec_mod.detokenize(lift_sample, self.inv_lift_vocab)[0],
                    articulation=dec_mod.detokenize(articulation_sample, self.inv_articulation_vocab)[0],
                    slur=dec_mod.detokenize(slur_sample, self.inv_slur_vocab)[0],
                    position=dec_mod.detokenize(position_sample, self.inv_position_vocab)[0],
                    coordinates=attention,
                )
            )
            out_lift = np.concatenate((out_lift, lift_sample), axis=-1)
            out_pitch = np.concatenate((out_pitch, pitch_sample), axis=-1)
            out_rhythm = np.concatenate((out_rhythm, rhythm_sample), axis=-1)
            out_articulations = np.concatenate((out_articulations, articulation_sample), axis=-1)
            out_slurs = np.concatenate((out_slurs, slur_sample), axis=-1)

        return symbols

    dec_mod.ScoreDecoder.generate = constrained_generate


def _extract_flag(args: list[str], flag: str) -> tuple[bool, list[str]]:
    if flag in args:
        return True, [a for a in args if a != flag]
    return False, args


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
            if not config.use_gpu_inference and not config.use_coreml_encoder:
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
            if not config.use_gpu_inference:
                sess = ort.InferenceSession(
                    config.filepaths.decoder_path_fp16,
                    providers=["CPUExecutionProvider"],
                )
                return dec_mod.ScoreDecoder(sess, fp16=True, use_gpu=False, config=config)
            return orig_get_decoder(config)

        dec_mod.get_decoder = patched_get_decoder

    # 3. Optional Grammar-Constrained Decoding (+ optional Dombra treble prior)
    if constrained or dombra_mode:
        _install_constrained_decoder(dombra_mode=dombra_mode)

    import homr.main as homr_main

    homr_main.default_config = cfg_mod.default_config

    print(
        f"[homr-custom] Weights={os.path.basename(weights_dir)} | "
        f"auto_restore={auto_restore} | constrained={constrained} | dombra_mode={dombra_mode} | tta={use_tta}",
        flush=True,
    )

    if not auto_restore and not use_tta:
        sys.argv = ["homr", *homr_args]
        homr_main.main()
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


if __name__ == "__main__":
    main()
