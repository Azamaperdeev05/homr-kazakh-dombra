#!/usr/bin/env python3
"""
Colab T4 GPU worker: Fine-tunes `homr` (`pytorch_model_617`) on Kazakh Dombra dataset
(real verified gold staves + synthetic Kazakh dombra staves), evaluates Before vs After
accuracy, and exports drop-in ONNX weights for `homr`.

Run inside the cloned `/content/homr` repository using Python 3.12 with homr dev+cuda deps.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import shutil
import sys
import time
import urllib.request
import zipfile

os.environ["MPLBACKEND"] = "Agg"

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
        # Find extracted .pth file
        pths = glob.glob(os.path.join(ckpt_dir, "*.pth"))
        if not pths:
            raise RuntimeError(f"No .pth found inside {CKPT_URL}")
        shutil.move(pths[0], ckpt_pth)
    print(f"[ckpt] Ready: {ckpt_pth} ({os.path.getsize(ckpt_pth)//(1024*1024)} MB)", flush=True)
    return ckpt_pth


def prepare_token_index(pack_dir: str, homr_root: str, real_oversample: int = 4, val_ratio: float = 0.15, seed: int = 42):
    from training.omr_datasets.music_xml_parser import (
        music_xml_file_to_tokens,
        normalize_barlines_and_repeats,
    )
    from training.transformer.data_loader import MAX_ALLOWED_LEDGER_LINES
    from training.transformer.training_vocabulary import (
        max_ledger_lines,
        read_tokens,
        token_lines_to_str,
    )
    from homr.transformer.configs import default_config

    manifest_path = os.path.join(pack_dir, "pack_manifest.json")
    manifest = json.load(open(manifest_path, "r", encoding="utf-8"))
    tok_dir = os.path.join(pack_dir, "tokens")
    os.makedirs(tok_dir, exist_ok=True)

    real_entries = []
    synth_entries = []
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
            syms = normalize_barlines_and_repeats(parts[0])
            if not syms:
                skipped += 1
                continue
            tok_text = token_lines_to_str(syms)
            with open(tok_abs, "w", encoding="utf-8") as f:
                f.write(tok_text)
            # Round-trip validate with homr's own reader & limits
            parsed = read_tokens(tok_abs)
            if len(parsed) > default_config.max_seq_len - 2 or max_ledger_lines(parsed) > MAX_ALLOWED_LEDGER_LINES:
                skipped += 1
                continue
        except Exception as e:
            skipped += 1
            if skipped <= 5:
                print(f"[warn] Skipped {item['sampleId']}: {e}", flush=True)
            continue

        # DataLoader joins entry["image"] with git_root; using absolute path works cleanly with os.path.join
        entry = f"{img_abs},{tok_abs}"
        if item["source"] == "real_gold":
            real_entries.append(entry)
        else:
            synth_entries.append(entry)

    rng = random.Random(seed)
    rng.shuffle(real_entries)
    rng.shuffle(synth_entries)

    # Hold out ~20% of real gold (at least 2 if available) + val_ratio of synthetic for validation
    n_real_val = max(2, int(round(len(real_entries) * 0.25))) if len(real_entries) >= 4 else 0
    real_val = real_entries[:n_real_val]
    real_train = real_entries[n_real_val:]

    n_synth_val = max(4, int(round(len(synth_entries) * val_ratio))) if len(synth_entries) >= 10 else 0
    synth_val = synth_entries[:n_synth_val]
    synth_train = synth_entries[n_synth_val:]

    train_list = synth_train + (real_train * max(1, real_oversample))
    val_list = real_val + synth_val
    rng.shuffle(train_list)

    print(
        f"[data] Converted samples: real={len(real_entries)} (train={len(real_train)}x{real_oversample}, val={len(real_val)}), "
        f"synth={len(synth_entries)} (train={len(synth_train)}, val={len(synth_val)}), skipped={skipped}",
        flush=True,
    )
    return train_list, val_list, real_val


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
    parser = argparse.ArgumentParser(description="Fine-tune homr TrOMR on Kazakh Dombra dataset")
    parser.add_argument("--homr-root", default="/content/homr")
    parser.add_argument("--pack-dir", default="/content/dombra_pack")
    parser.add_argument("--out-dir", default="/content/homr_dombra_out")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--real-oversample", type=int, default=4)
    parser.add_argument("--freeze-backbone", action="store_true", help="Keep ConvNeXt vision backbone frozen")
    parser.add_argument("--skip-onnx", action="store_true")
    args = parser.parse_args()

    os.chdir(args.homr_root)
    if args.homr_root not in sys.path:
        sys.path.insert(0, args.homr_root)
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    ckpt_pth = ensure_checkpoint(args.homr_root)

    from homr.transformer.configs import Config
    from training.architecture.transformer.tromr_arch import load_model
    from training.transformer.data_loader import DataLoader, collate_trimmed, label_names
    from training.transformer.distribute import Distribute
    from training.transformer.metrics import HomrTrainer

    train_list, val_list, real_val = prepare_token_index(
        args.pack_dir, args.homr_root, real_oversample=args.real_oversample
    )
    if not train_list or not val_list:
        raise RuntimeError(f"Insufficient training data: train={len(train_list)}, val={len(val_list)}")

    config = Config()
    config.filepaths.checkpoint = ckpt_pth

    train_ds = DataLoader(train_list, config, is_validation=False)
    val_ds = DataLoader(val_list, config, is_validation=True, cache_dir=os.path.join(args.out_dir, "val_cache"))
    real_val_ds = DataLoader(real_val, config, is_validation=True, cache_dir=os.path.join(args.out_dir, "real_val_cache")) if real_val else None

    print("[model] Loading pretrained pytorch_model_617 onto GPU...", flush=True)
    model = load_model(config)
    if args.freeze_backbone and hasattr(model, "freeze_backbone"):
        print("[model] Freezing encoder ConvNeXt backbone", flush=True)
        model.freeze_backbone()

    # T4 (CC 7.5) runs native fast Tensor Cores in fp16 (not bf16)
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    use_fp16 = torch.cuda.is_available() and not use_bf16
    print(f"[gpu] device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} | fp16={use_fp16} | bf16={use_bf16}", flush=True)

    run_dir = os.path.join(args.out_dir, "trainer_ckpts")
    train_args = TrainingArguments(
        output_dir=run_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=min(16, max(4, args.batch_size)),
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        weight_decay=0.05,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        report_to=[],
        logging_steps=5,
        label_names=label_names,
        fp16=use_fp16,
        bf16=use_bf16,
        dataloader_pin_memory=True,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )

    distribute = Distribute()
    trainer = HomrTrainer(
        model,
        train_args,
        train_dataset=train_ds,
        data_collator=collate_trimmed,
        eval_dataset=val_ds,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=4)],
        distribute=distribute,
    )

    print("\n=== STEP 1: BASELINE EVALUATION (pretrained pytorch_model_617 BEFORE fine-tuning) ===", flush=True)
    base_metrics = trainer.evaluate(eval_dataset=val_ds)
    print("Baseline val metrics:", json.dumps(base_metrics, indent=2), flush=True)
    base_real = trainer.evaluate(eval_dataset=real_val_ds) if real_val_ds else None
    if base_real:
        print("Baseline REAL-GOLD val metrics:", json.dumps(base_real, indent=2), flush=True)

    print(f"\n=== STEP 2: FINE-TUNING ON KAZAKH DOMBRA ({len(train_ds)} train, {len(val_ds)} val, {args.epochs} epochs) ===", flush=True)
    train_result = trainer.train()

    print("\n=== STEP 3: POST-FINETUNE EVALUATION ===", flush=True)
    post_metrics = trainer.evaluate(eval_dataset=val_ds)
    print("Fine-tuned val metrics:", json.dumps(post_metrics, indent=2), flush=True)
    post_real = trainer.evaluate(eval_dataset=real_val_ds) if real_val_ds else None
    if post_real:
        print("Fine-tuned REAL-GOLD val metrics:", json.dumps(post_real, indent=2), flush=True)

    # Save fine-tuned PyTorch weights
    ft_pth = os.path.join(args.out_dir, "homr_dombra_finetuned.pth")
    torch.save(model.state_dict(), ft_pth)
    print(f"[save] Saved fine-tuned PyTorch checkpoint -> {ft_pth}", flush=True)

    # Export to ONNX drop-in weights
    onnx_files = []
    if not args.skip_onnx:
        # Point config.filepaths.checkpoint to our fine-tuned .pth for export
        config.filepaths.checkpoint = ft_pth
        try:
            onnx_files = export_onnx_weights(config, args.out_dir)
            print("[onnx] Exported files:", onnx_files, flush=True)
        except Exception as e:
            print(f"[onnx] WARNING: ONNX export error: {e}", flush=True)

    summary = {
        "trainSamples": len(train_ds),
        "valSamples": len(val_ds),
        "realValSamples": len(real_val_ds) if real_val_ds else 0,
        "epochs": args.epochs,
        "lr": args.lr,
        "durationSec": round(time.time() - t0, 1),
        "baselineVal": base_metrics,
        "finetunedVal": post_metrics,
        "baselineRealVal": base_real,
        "finetunedRealVal": post_real,
        "onnxFiles": [os.path.basename(p) for p in onnx_files],
        "trainLoss": getattr(train_result, "training_loss", None),
    }
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Bundle ONNX + metrics (keep zip lightweight — omit huge trainer_ckpts)
    bundle_zip = "/content/homr_dombra_bundle.zip"
    with zipfile.ZipFile(bundle_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(metrics_path, "metrics.json")
        for fp in onnx_files:
            zf.write(fp, os.path.basename(fp))
    print(f"\nBUNDLE READY: {bundle_zip} ({os.path.getsize(bundle_zip)//(1024*1024)} MB)", flush=True)
    distribute.destroy()


if __name__ == "__main__":
    main()
