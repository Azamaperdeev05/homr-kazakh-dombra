#!/usr/bin/env python3
"""
Leak-free evaluation split helpers (stdlib only, so they run locally, on Colab and in CI).

- `benchmarks/eval_split.json` lists locked test pieces. They must never enter a training pack:
  not as real gold, not as synthetic re-renders and not through noisy-student mining.
- Titles are matched after Kazakh/Latin transliteration, so "Сары жайлау", "Саржайлау" and
  "Sarzhaylau" are the same piece.
- Content fingerprints of MusicXML catch copies that carry a different name.
- `group_split` holds out whole pieces for validation instead of single staves.
"""

from __future__ import annotations

import json
import os
import random
import re
import xml.etree.ElementTree as ET
from fractions import Fraction

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT_CONFIG_PATH = os.path.join(REPO_ROOT, "benchmarks", "eval_split.json")

_CYR_TO_LAT = {
    "а": "a", "ә": "a", "б": "b", "в": "v", "г": "g", "ғ": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "i", "к": "k", "қ": "k", "л": "l", "м": "m", "н": "n",
    "ң": "n", "о": "o", "ө": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ұ": "u",
    "ү": "u", "ф": "f", "х": "kh", "һ": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sh",
    "ъ": "", "ы": "i", "і": "i", "ь": "", "э": "e", "ю": "iu", "я": "ia",
}
_LAT_FOLD = {"q": "k", "y": "i", "j": "zh", "w": "u", "x": "kh", "c": "k"}


def normalize_title(text: str) -> str:
    """Fold a Kazakh/Russian/Latin title into a spacing- and spelling-insensitive key."""
    out = []
    for ch in (text or "").lower():
        if ch in _CYR_TO_LAT:
            out.append(_CYR_TO_LAT[ch])
        elif "a" <= ch <= "z":
            out.append(_LAT_FOLD.get(ch, ch))
    folded = "".join(out)
    return re.sub(r"(.)\1+", r"\1", folded)  # "qossalqa" == "qosalqa"


def load_split_config(path: str = SPLIT_CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def locked_test_piece_ids(config: dict | None = None) -> set[str]:
    cfg = config or load_split_config()
    return {p["pieceId"] for p in cfg.get("lockedTestPieces", [])}


def _alias_keys(entries: list[dict]) -> list[str]:
    keys = []
    for p in entries:
        for alias in [p.get("title", ""), *p.get("titleAliases", [])]:
            key = normalize_title(alias)
            if len(key) >= 4:
                keys.append(key)
    return keys


def title_matches_test_piece(title: str, config: dict | None = None, include_mining_excludes: bool = False) -> bool:
    """True if `title` names a locked test piece (or, optionally, a piece excluded from mining)."""
    cfg = config or load_split_config()
    entries = list(cfg.get("lockedTestPieces", []))
    if include_mining_excludes:
        entries += cfg.get("excludeFromMining", [])
    key = normalize_title(title)
    return any(alias in key for alias in _alias_keys(entries))


def _measure_events(measure: ET.Element, divisions: int) -> tuple:
    events = []
    for n in measure.findall("note"):
        if n.find("grace") is not None:
            continue
        dur = Fraction(int(n.findtext("duration") or 0), max(1, divisions))
        if n.find("rest") is not None:
            events.append(("R", dur))
            continue
        p = n.find("pitch")
        if p is None:
            continue
        alter = p.findtext("alter") or "0"
        events.append((p.findtext("step"), alter.strip(), p.findtext("octave"), dur, n.find("chord") is not None))
    return tuple(events)


def musicxml_measure_fingerprints(path: str) -> list[tuple]:
    """Per-measure (pitch, alter, octave, duration, chord) sequences of the first part, layout ignored."""
    return measure_fingerprints_from_root(ET.parse(path).getroot())


def measure_fingerprints_from_root(root: ET.Element) -> list[tuple]:
    """Same as musicxml_measure_fingerprints, for an in-memory score."""
    part = root.find("part")
    if part is None:
        return []
    divisions = 1
    out = []
    for m in part.findall("measure"):
        div_txt = m.findtext("attributes/divisions")
        if div_txt:
            divisions = int(div_txt)
        out.append(_measure_events(m, divisions))
    return out


def musicxml_fingerprint(path: str) -> tuple:
    """Whole-system content fingerprint: identical music gives identical fingerprints."""
    return tuple(musicxml_measure_fingerprints(path))


def _measure_bigrams(measures: list[tuple], min_events: int = 4) -> set[tuple]:
    return {
        (a, b)
        for a, b in zip(measures, measures[1:])
        if len(a) >= min_events and len(b) >= min_events
    }


class LeakDetector:
    """Detects training samples whose music overlaps a locked test score."""

    def __init__(self, test_musicxml_paths: list[str]) -> None:
        self.exact: dict[tuple, str] = {}
        self.bigrams: dict[tuple, str] = {}
        for p in test_musicxml_paths:
            measures = musicxml_measure_fingerprints(p)
            self.exact[tuple(measures)] = p
            for bg in _measure_bigrams(measures):
                self.bigrams[bg] = p

    def check(self, musicxml_path: str) -> str | None:
        """Return the matching test file if the sample is a copy or shares two consecutive measures."""
        return self.check_measures(musicxml_measure_fingerprints(musicxml_path))

    def check_root(self, root: ET.Element) -> str | None:
        return self.check_measures(measure_fingerprints_from_root(root))

    def check_measures(self, measures: list[tuple]) -> str | None:
        if tuple(measures) in self.exact:
            return self.exact[tuple(measures)]
        for bg in _measure_bigrams(measures):
            if bg in self.bigrams:
                return self.bigrams[bg]
        return None


def group_split(
    entries: list[str],
    groups: list[str],
    val_ratio: float = 0.25,
    seed: int = 42,
    min_groups_for_group_split: int = 3,
) -> tuple[list[str], list[str], str]:
    """
    Split entries into (train, val). With enough distinct groups (pieces), whole groups go to val so
    that validation never sees staves of a piece it trained on. Otherwise fall back to a stave-level
    split and say so in the returned mode string.
    """
    if len(entries) != len(groups):
        raise ValueError("entries and groups must have the same length")
    if len(entries) < 4:
        return list(entries), [], "none"
    rng = random.Random(seed)
    uniq = sorted(set(groups))
    if len(uniq) >= min_groups_for_group_split:
        rng.shuffle(uniq)
        target = max(1, int(round(len(entries) * val_ratio)))
        val_groups: set[str] = set()
        count = 0
        for g in uniq:
            if count >= target or len(val_groups) >= len(uniq) - 1:
                break
            val_groups.add(g)
            count += sum(1 for x in groups if x == g)
        train = [e for e, g in zip(entries, groups) if g not in val_groups]
        val = [e for e, g in zip(entries, groups) if g in val_groups]
        return train, val, f"group({len(val_groups)} of {len(uniq)} pieces)"
    order = list(range(len(entries)))
    rng.shuffle(order)
    n_val = max(2, int(round(len(entries) * val_ratio)))
    val = [entries[i] for i in order[:n_val]]
    train = [entries[i] for i in order[n_val:]]
    return train, val, "stave(fewer than 3 pieces)"
