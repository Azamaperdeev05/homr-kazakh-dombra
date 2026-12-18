"""
WiSE-FT (Wortsman et al., CVPR 2022): interpolate fine-tuned weights with the pretrained weights,
theta(alpha) = (1 - alpha) * theta_pretrained + alpha * theta_finetuned, and pick alpha on a dev set.

This replaces ad-hoc soup weights chosen by looking at test numbers. Smaller alpha stays closer to
the pretrained `pytorch_model_617` (less forgetting); alpha = 1 is plain fine-tuning.

The stock homr ONNX decoder is int8-quantized, so the interpolation is done on PyTorch state dicts
inside the training worker, before ONNX export. Works with torch tensors or numpy arrays.
"""

from __future__ import annotations

from typing import Any, Callable


def _is_float_tensor(v: Any) -> bool:
    fn = getattr(v, "is_floating_point", None)
    if callable(fn):
        return bool(fn())
    dtype = getattr(v, "dtype", None)
    return dtype is not None and getattr(dtype, "kind", "") == "f"


def interpolate_state_dicts(
    pretrained: dict[str, Any],
    finetuned: dict[str, Any],
    alpha: float,
    is_float: Callable[[Any], bool] = _is_float_tensor,
) -> dict[str, Any]:
    """Blend floating tensors with matching keys and shapes; everything else comes from `finetuned`."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    out = {}
    for k, ft in finetuned.items():
        pre = pretrained.get(k)
        if pre is not None and is_float(ft) and is_float(pre) and tuple(pre.shape) == tuple(ft.shape):
            out[k] = pre * (1.0 - alpha) + ft * alpha
        else:
            out[k] = ft
    return out


def choose_alpha(scores: dict[float, float], higher_is_better: bool = True, tolerance: float = 0.0) -> float:
    """
    Pick the best alpha. Among alphas within `tolerance` of the best score, prefer the smallest one,
    because it keeps more of the pretrained model and generalizes better off-distribution.
    """
    if not scores:
        raise ValueError("no scores")
    best = max(scores.values()) if higher_is_better else min(scores.values())
    ok = [a for a, s in scores.items() if (best - s if higher_is_better else s - best) <= tolerance]
    return min(ok)


def parse_alphas(text: str | None) -> list[float]:
    if not text:
        return []
    vals = sorted({float(x) for x in text.split(",") if x.strip()})
    for v in vals:
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"alpha {v} outside [0, 1]")
    return vals
