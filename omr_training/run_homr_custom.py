#!/usr/bin/env python3
"""
Drop-in launcher for `homr` using custom fine-tuned Kazakh Dombra ONNX weights
(e.g. `models/homr_dombra_v2/`) without modifying stock `homr` installations.

Works seamlessly on BOTH:
  - Local Mac / Linux CPU (`homr[cpu]`), even when only `*_fp16.onnx` files exist
  - Colab / NVIDIA CUDA GPU (`homr[cuda]`) with native FP16 Tensor Cores

Usage (local Mac CPU):
  uvx --python 3.12 --from 'homr[cpu]' python omr_training/run_homr_custom.py \
      --weights-dir models/homr_dombra_v2 page-1.png page-2.png

Usage (Colab CUDA GPU):
  uvx --python 3.12 --from 'homr[cuda]' python omr_training/run_homr_custom.py \
      --weights-dir /content/homr_dombra_v2 page-1.png
"""

from __future__ import annotations

import glob
import os
import sys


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


def main() -> None:
    args = sys.argv[1:]
    if "--weights-dir" not in args:
        raise SystemExit("Usage: run_homr_custom.py --weights-dir <dir> [homr args...]")
    idx = args.index("--weights-dir")
    weights_dir = os.path.abspath(args[idx + 1])
    homr_args = args[:idx] + args[idx + 2 :]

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

    # 1. Patch FilePaths BEFORE importing homr.main so default_config picks up custom paths
    import homr.transformer.configs as cfg_mod

    orig_init = cfg_mod.FilePaths.__init__

    def patched_init(self):
        orig_init(self)
        if enc_fp16:
            self.encoder_path_fp16 = enc_fp16
        if dec_fp16:
            self.decoder_path_fp16 = dec_fp16
        # Set encoder_path/decoder_path too so homr's download_weights() sees they exist
        self.encoder_path = enc_fp32 or enc_fp16
        self.decoder_path = dec_fp32 or dec_fp16

    cfg_mod.FilePaths.__init__ = patched_init
    cfg_mod.default_config = cfg_mod.Config()

    # 2. If only FP16 ONNX files are provided, ensure CPU inference binds float16 tensors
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

    import homr.main as homr_main

    homr_main.default_config = cfg_mod.default_config

    print(f"[homr-custom] Loaded custom Kazakh Dombra weights from: {weights_dir}", flush=True)
    print(f"  encoder: {os.path.basename(enc_fp16 or enc_fp32)} (fp16_only={fp16_only_enc})", flush=True)
    print(f"  decoder: {os.path.basename(dec_fp16 or dec_fp32)} (fp16_only={fp16_only_dec})", flush=True)

    sys.argv = ["homr", *homr_args]
    homr_main.main()


if __name__ == "__main__":
    main()
