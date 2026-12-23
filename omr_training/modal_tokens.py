#!/usr/bin/env python3
"""
Read the real staves of a training pack on Modal and keep the raw symbols with their places on the picture.

The places tell where a symbol can be pasted (real_symbols.py) and which printed grace notes the labels lack.
  uvx --offline --python 3.12 --from modal modal run --detach omr_training/modal_tokens.py --pack packs/dombra_train_pack_v14.zip --models v13,v8
Writes omr_training/real_symbols/tokens_<model>.json (sample id -> list of symbols).

  ... modal_tokens.py --blend-parts v16:0.6,v13:0.4 --name v16m
Averages the weights of two exported models (blend_model_soup.py) into outputs/homr_dombra_<name>_bundle.zip.

  ... modal_tokens.py --images DIR --models v13 --flags fixes
Reads the pictures of a local folder (staves or pages) and writes MusicXML to DIR/<model>/ and the raw symbols with
their places to DIR/<model>/tokens.json.
"""

from __future__ import annotations

import json
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
if modal.is_local():
    import sys

    sys.path.insert(0, HERE)
    from homr_pin import HOMR_CUDA_SPEC, HOMR_GIT_TAG, HOMR_GIT_URL
else:
    HOMR_CUDA_SPEC, HOMR_GIT_TAG, HOMR_GIT_URL = "homr[cuda]==1.0.0", "v1.0.0", "https://github.com/liebharc/homr.git"

app = modal.App("homr-staff-tokens")
vol = modal.Volume.from_name("homr-kazakh-dombra-vol")
# Same layers as omr_training/modal_runner.py so the cached image is reused.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "poppler-utils", "libgl1", "libglib2.0-0", "curl", "ca-certificates")
    .pip_install(HOMR_CUDA_SPEC, "editdistance", "opencv-python-headless", "pillow", "numpy")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .run_commands(f"git clone --depth 1 --branch {HOMR_GIT_TAG} {HOMR_GIT_URL} /opt/homr", "python -m homr.main --init --no-title")
    .add_local_file(os.path.join(HERE, "run_homr_custom.py"), "/opt/repo/omr_training/run_homr_custom.py")
    .add_local_file(os.path.join(HERE, "homr_fixes.py"), "/opt/repo/omr_training/homr_fixes.py")
    .add_local_file(os.path.join(HERE, "staff_finder.py"), "/opt/repo/omr_training/staff_finder.py")
    .add_local_file(os.path.join(os.path.dirname(HERE), "omr_pipeline", "scan_restorer.py"), "/opt/repo/omr_pipeline/scan_restorer.py")
)


@app.function(image=image, gpu="A10", cpu=4, memory=8192, timeout=1500, volumes={"/vol": vol})
def read_staves(model: str, pack: str, sources: list[str]) -> dict:
    import shutil
    import subprocess
    import sys
    import zipfile

    work = "/tmp/staves"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    with zipfile.ZipFile(f"/vol/{pack}") as zf:
        for item in json.loads(zf.read("pack_manifest.json"))["samples"]:
            if item["source"] in sources:
                with open(f"{work}/{item['sampleId']}.png", "wb") as f:
                    f.write(zf.read(item["image"]))
    bundle = f"homr_dombra_{model}_bundle.zip"
    with zipfile.ZipFile(next(p for p in (f"/vol/cache/{bundle}", f"/vol/outputs/{bundle}") if os.path.isfile(p))) as zf:
        zf.extractall(f"/tmp/{model}")
    subprocess.run([sys.executable, "-u", "/opt/repo/omr_training/run_homr_custom.py", "--weights-dir", f"/tmp/{model}", "--constrained-decoding",
                    "--dombra-mode", "--no-title", "--dump-tokens", "/tmp/tokens.json", work], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out: dict[str, list] = {}
    with open("/tmp/tokens.json", encoding="utf-8") as f:
        for page in json.load(f):
            out.setdefault(os.path.basename(page["image"])[:-4], []).extend(page["symbols"])
    return out


FLAG_SETS = {
    "plain": ["--constrained-decoding", "--dombra-mode"],
    "fixes": ["--auto-restore", "--constrained-decoding", "--dombra-mode", "--meter-tuplets", "--staff-repair", "--heal-lines"],
    "two": ["--auto-restore", "--constrained-decoding", "--dombra-mode", "--meter-tuplets", "--staff-repair", "--heal-lines", "--second-weights", "stock"],
}


@app.function(image=image, gpu="A10", cpu=4, memory=8192, timeout=2400, volumes={"/vol": vol})
def read_images(model: str, blobs: dict[str, bytes], flags: str) -> dict[str, str]:
    import shutil
    import subprocess
    import sys
    import zipfile

    work = "/tmp/images"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    for name, blob in blobs.items():
        with open(f"{work}/{name}", "wb") as f:
            f.write(blob)
    bundle = f"homr_dombra_{model}_bundle.zip"
    with zipfile.ZipFile(next(p for p in (f"/vol/cache/{bundle}", f"/vol/outputs/{bundle}") if os.path.isfile(p))) as zf:
        zf.extractall(f"/tmp/{model}")
    r = subprocess.run([sys.executable, "-u", "/opt/repo/omr_training/run_homr_custom.py", "--weights-dir", f"/tmp/{model}", *FLAG_SETS[flags],
                        "--dump-tokens", "/tmp/tokens.json", "--no-title", work], check=False, capture_output=True, text=True)
    out = {}
    for name in blobs:
        p = f"{work}/{os.path.splitext(name)[0]}.musicxml"
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                out[os.path.basename(p)] = f.read()
    if not out:
        raise RuntimeError(r.stderr[-1500:])
    if os.path.isfile("/tmp/tokens.json"):
        with open("/tmp/tokens.json", encoding="utf-8") as f:
            pages: dict[str, list] = {}
            for part in json.load(f):
                pages.setdefault(os.path.basename(part["image"]), []).append(part["symbols"])
        out["tokens.json"] = json.dumps(pages)
    return out


blend_image = (
    modal.Image.debian_slim(python_version="3.12").pip_install("onnx", "numpy")
    .add_local_file(os.path.join(HERE, "blend_model_soup.py"), "/opt/repo/omr_training/blend_model_soup.py")
)


@app.function(image=blend_image, cpu=2, memory=8192, timeout=900, volumes={"/vol": vol})
def blend(parts: list[tuple[str, float]], name: str) -> dict:
    import sys
    import zipfile

    sys.path.insert(0, "/opt/repo/omr_training")
    from blend_model_soup import blend_onnx_models

    for model, _ in parts:
        bundle = f"homr_dombra_{model}_bundle.zip"
        with zipfile.ZipFile(next(p for p in (f"/vol/outputs/{bundle}", f"/vol/cache/{bundle}") if os.path.isfile(p))) as zf:
            zf.extractall(f"/tmp/{model}")
    res = blend_onnx_models([(f"/tmp/{m}", w) for m, w in parts], f"/tmp/blend_{name}", f"/vol/outputs/homr_dombra_{name}_bundle.zip")
    vol.commit()
    return res


def _read_folder(folder: str, models: list[str], flags: str) -> None:
    import glob

    blobs = {}
    for p in sorted(glob.glob(os.path.join(folder, "*.png"))):
        with open(p, "rb") as f:
            blobs[os.path.basename(p)] = f.read()
    print(len(blobs), "pictures", flush=True)
    for m, c in {m: read_images.spawn(m, blobs, flags) for m in models}.items():
        res = c.get()
        os.makedirs(os.path.join(folder, m), exist_ok=True)
        for name, xml in res.items():
            with open(os.path.join(folder, m, name), "w", encoding="utf-8") as f:
                f.write(xml)
        print(m, "read", sum(n.endswith(".musicxml") for n in res), flush=True)


@app.local_entrypoint()
def main(pack: str = "", models: str = "v13", sources: str = "noisy_student_real,real_gold", tag: str = "", images: str = "", flags: str = "plain",
         blend_parts: str = "", name: str = "") -> None:
    if blend_parts:
        print(blend.remote([(p.split(":")[0], float(p.split(":")[1])) for p in blend_parts.split(",")], name), flush=True)
        return
    if images:
        _read_folder(images, models.split(","), flags)
        return
    calls = {m: read_staves.spawn(m, pack, sources.split(",")) for m in models.split(",")}
    os.makedirs(os.path.join(HERE, "real_symbols"), exist_ok=True)
    for m, c in calls.items():
        res = c.get()
        with open(os.path.join(HERE, "real_symbols", f"tokens_{m}{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(res, f)
        print(m, len(res), "staves,", sum("G" in s[0] and s[0].startswith("note") for v in res.values() for s in v), "grace notes read", flush=True)
