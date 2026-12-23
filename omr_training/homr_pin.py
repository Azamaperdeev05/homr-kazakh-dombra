"""
Single place that pins the upstream `liebharc/homr` version used for training, mining, benchmarks and
inference. The homr_dombra weights are fine-tuned from `pytorch_model_617`, which ships with homr 1.0.0.
Bump these together, retrain or re-benchmark, and record the result in models/*/metrics.json.
"""

HOMR_VERSION = "1.0.0"
HOMR_GIT_TAG = "v1.0.0"
HOMR_GIT_URL = "https://github.com/liebharc/homr.git"

HOMR_CPU_SPEC = f"homr[cpu]=={HOMR_VERSION}"
HOMR_CUDA_SPEC = f"homr[cuda]=={HOMR_VERSION}"


def git_clone_cmd(dest: str) -> list[str]:
    """Shallow clone of the pinned homr tag."""
    return ["git", "clone", "--depth", "1", "--branch", HOMR_GIT_TAG, HOMR_GIT_URL, dest]
