#!/usr/bin/env python3
"""Score saved predictions (pred/<variant>/) against gold/ and write results/summary.json. Stdlib only."""

from __future__ import annotations

import json
import os
import random
import sys

import score_kuis as sk

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = ("clean", "old", "archive")
KUIS = [f"k{i:02d}" for i in range(1, 11)]


def rows_of(variant: str, kind: str) -> list[dict]:
    out = []
    for k in KUIS:
        p = os.path.join(HERE, "pred", variant, f"{kind}_{k}.musicxml")
        out.append(sk.score(os.path.join(HERE, "gold", k + ".musicxml"), p if os.path.isfile(p) else None))
    return out


def boot(a: list[dict], b: list[dict], n: int = 10000) -> tuple[float, float, float]:
    """Paired bootstrap over kuis: difference in bars read correctly (b - a), percentage points."""
    rng = random.Random(0)
    bars = [r["bars"] for r in a]
    d = [y.get("bars_ok", 0) - x.get("bars_ok", 0) for x, y in zip(a, b)]
    s = sorted(100 * sum(d[i] for i in ix) / sum(bars[i] for i in ix) for ix in ([rng.randrange(len(d)) for _ in d] for _ in range(n)))
    return round(100 * sum(d) / sum(bars), 1), round(s[int(.025 * n)], 1), round(s[int(.975 * n)], 1)


def main() -> None:
    variants = sys.argv[1:] or ["homr", "homr_flags", "v7_plain", "v7"]
    ned = json.load(open(os.path.join(HERE, "results", "runs.json")))["ned"]
    out: dict = {}
    for kind in KINDS:
        rows = {v: rows_of(v, kind) for v in variants}
        print(f"\n== {kind}")
        for v in variants:
            s = sk.summarize(rows[v])
            x = [ned.get(f"{v}/{kind}_{k}", {}) for k in KUIS]
            for f in ("ned", "ned_notes"):
                vals = [y.get(f, 100.0) for y in x]
                s[f] = round(sum(vals) / len(vals), 2) if any(x) else None
            s["bars_ok_per_kui"] = [r.get("bars_ok", 0) for r in rows[v]]
            out[f"{v}/{kind}"] = s
            print(f"{v:14s}", {k: s[k] for k in ("bars_ok_pct", "bars_to_fix", "note_f1", "pitch_f1", "ned", "ned_notes", "lost_bars", "extra_bars",
                                                 "tuplet_bars_ok_pct", "grace_f1", "dyn_f1", "meter_ok_pct", "beat_exact_pct")})
            print(" " * 14, s["bars_ok_per_kui"])
        for v in variants[1:]:
            print(f"   {v} - {variants[0]}: %+.1f pp of bars [%.1f; %.1f]" % boot(rows[variants[0]], rows[v]))
    with open(os.path.join(HERE, "results", "summary.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
