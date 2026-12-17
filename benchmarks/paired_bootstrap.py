#!/usr/bin/env python3
"""
Paired bootstrap confidence intervals for per-page benchmark results (stdlib only).

Compares two models on the same pages of a suite in `results/world_benchmark_results.json` and
reports the mean difference (B - A, lower is better for error metrics), its 95% CI, and win/loss
counts. A difference whose CI includes 0 is not evidence that one model beats the other.

Usage:
  python3 benchmarks/paired_bootstrap.py --a stock_homr --b homr_dombra_v5
  python3 benchmarks/paired_bootstrap.py --suite PRAIG_SMB --metric nativeNedPct --a stock_homr --b homr_dombra_v5
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS = os.path.join(BENCH_DIR, "results", "world_benchmark_results.json")


def paired_bootstrap(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Bootstrap the mean of per-item differences (b - a)."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    diffs = [y - x for x, y in zip(a, b)]
    if not diffs:
        raise ValueError("no paired samples")
    rng = random.Random(seed)
    n = len(diffs)
    boots = sorted(statistics.fmean(rng.choices(diffs, k=n)) for _ in range(n_boot))
    lo = boots[int((alpha / 2) * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return {
        "n": n,
        "meanA": round(statistics.fmean(a), 3),
        "meanB": round(statistics.fmean(b), 3),
        "meanDiff": round(statistics.fmean(diffs), 3),
        "ciLow": round(lo, 3),
        "ciHigh": round(hi, 3),
        "bBetter": sum(1 for d in diffs if d < 0),
        "bWorse": sum(1 for d in diffs if d > 0),
        "ties": sum(1 for d in diffs if d == 0),
        "significant": not (lo <= 0.0 <= hi),
    }


def _samples(suite: dict, model: str) -> list[dict] | None:
    m = suite.get(model)
    if not isinstance(m, dict):
        return None
    return m.get("samples")


def collect_pairs(suite: dict, model_a: str, model_b: str, metric: str) -> tuple[list[float], list[float]]:
    sa, sb = _samples(suite, model_a), _samples(suite, model_b)
    if sa is None or sb is None:
        return [], []
    by_id_b = {str(x.get("id")): x for x in sb}
    a_vals, b_vals = [], []
    for x in sa:
        y = by_id_b.get(str(x.get("id")))
        if y is None or x.get(metric) is None or y.get(metric) is None:
            continue
        a_vals.append(float(x[metric]))
        b_vals.append(float(y[metric]))
    return a_vals, b_vals


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired bootstrap CIs between two models on per-page results")
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--a", default="stock_homr", help="Baseline model key")
    parser.add_argument("--b", default="homr_dombra_v5", help="Candidate model key")
    parser.add_argument("--suite", action="append", help="Suite key(s); default: every suite with per-page samples")
    parser.add_argument("--metric", default=None, help="Per-sample metric (default: musicdiffOmrNedPct or omrNedPct)")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    with open(args.results, "r", encoding="utf-8") as f:
        benches = json.load(f)["benchmarks"]

    out = {}
    for name, suite in benches.items():
        if args.suite and name not in args.suite:
            continue
        if not isinstance(suite, dict):
            continue
        a_key, b_key = args.a, args.b
        if _samples(suite, a_key) is None and _samples(suite, f"{a_key}_raw") is not None:
            a_key = f"{a_key}_raw"
        if _samples(suite, b_key) is None and _samples(suite, f"{b_key}_raw") is not None:
            b_key = f"{b_key}_raw"
        sample = (_samples(suite, a_key) or [{}])[0]
        metric = args.metric or ("musicdiffOmrNedPct" if "musicdiffOmrNedPct" in sample else "omrNedPct")
        a_vals, b_vals = collect_pairs(suite, a_key, b_key, metric)
        if len(a_vals) < 2:
            continue
        out[name] = {"a": a_key, "b": b_key, "metric": metric, **paired_bootstrap(a_vals, b_vals, n_boot=args.n_boot)}

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return
    if not out:
        print("No suite has per-page samples for both models.")
        return
    for name, r in out.items():
        verdict = "significant" if r["significant"] else "NOT significant (CI includes 0)"
        print(
            f"{name}: {r['b']} - {r['a']} on {r['metric']} = {r['meanDiff']:+.2f} pp "
            f"[95% CI {r['ciLow']:+.2f}, {r['ciHigh']:+.2f}] n={r['n']} "
            f"better/worse/ties={r['bBetter']}/{r['bWorse']}/{r['ties']} -> {verdict}"
        )


if __name__ == "__main__":
    main()
