#!/usr/bin/env python3
"""
Gold-staff normalization for staff-level evaluation (stdlib only).

Gold staves are slices of a full score, so a staff that continues the previous meter starts without a
time signature. homr writes every transcription as a standalone file and always states the meter at
the start, so without normalization a correct transcription is charged for a "time signature error"
on most staves (28 of 30 such differences for v7 on the locked split were this artifact).

The meter in force at the start of each gold staff is taken from:
  1. the full-score gold of the piece when available (`FULL_SCORE_GOLD`), else
  2. the last meter of the previous staff of the same piece, but only if that staff is the directly
     preceding system (no gap), else
  3. nothing: the staff is left unchanged and reported as undetermined.
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BENCH_DIR)

FULL_SCORE_GOLD = {
    "qosalqa_homr": os.path.join(REPO_ROOT, "omr_output", "qosalqa_homr", "qosalqa_homr.musicxml"),
}


def _time_of(attr: ET.Element) -> str | None:
    t = attr.find("time")
    if t is None or not t.findtext("beats") or not t.findtext("beat-type"):
        return None
    return f"{t.findtext('beats')}/{t.findtext('beat-type')}"


def meters_by_measure(path: str) -> dict[int, str | None]:
    """Meter in force at each measure (1-based position in the first part)."""
    part = ET.parse(path).getroot().find("part")
    cur: str | None = None
    out: dict[int, str | None] = {}
    for i, m in enumerate(part.findall("measure") if part is not None else [], 1):
        for attr in m.findall("attributes"):
            cur = _time_of(attr) or cur
        out[i] = cur
    return out


def staff_first_meter(path: str) -> str | None:
    part = ET.parse(path).getroot().find("part")
    first = part.find("measure") if part is not None else None
    if first is None:
        return None
    for attr in first.findall("attributes"):
        if _time_of(attr):
            return _time_of(attr)
    return None


def staff_last_meter(path: str) -> str | None:
    m = meters_by_measure(path)
    return m[max(m)] if m else None


def inherited_meters(rows: list[dict], base_dir: str, full_scores: dict[str, str] | None = None) -> dict[str, str | None]:
    """
    For each gold staff (manifest row) return the meter that must be in force at its first measure
    when the staff itself does not print one. Staves that print their own meter map to that meter.
    """
    full_scores = FULL_SCORE_GOLD if full_scores is None else full_scores
    full_cache: dict[str, dict[int, str | None]] = {}
    out: dict[str, str | None] = {}
    by_piece: dict[str, list[dict]] = {}
    for r in rows:
        by_piece.setdefault(r.get("pieceId", ""), []).append(r)
    for piece, staves in by_piece.items():
        staves.sort(key=lambda r: r.get("systemId", 0))
        prev: dict | None = None
        prev_end_meter: str | None = None  # meter in force at the end of the previous staff
        for r in staves:
            path = os.path.join(base_dir, r["musicxmlRelPath"])
            meter = staff_first_meter(path)
            if meter is None:
                fs = full_scores.get(piece)
                if fs and os.path.isfile(fs) and r.get("startMeasure"):
                    if piece not in full_cache:
                        full_cache[piece] = meters_by_measure(fs)
                    meter = full_cache[piece].get(int(r["startMeasure"]))
                elif prev is not None and r.get("systemId") == prev.get("systemId", -10) + 1:
                    meter = prev_end_meter
            out[r["sampleId"]] = meter
            # The staff's own last printed meter wins; otherwise the inherited one carries through.
            prev_end_meter = staff_last_meter(path) or meter
            prev = r
    return out


def normalize_staff(src: str, dst: str, meter: str | None) -> bool:
    """Write `src` to `dst`, inserting `meter` into the first measure if it states none. Returns True if changed."""
    tree = ET.parse(src)
    root = tree.getroot()
    part = root.find("part")
    first = part.find("measure") if part is not None else None
    changed = False
    if first is not None and meter and staff_first_meter(src) is None:
        attr = first.find("attributes")
        if attr is None:
            attr = ET.Element("attributes")
            first.insert(0, attr)
        beats, beat_type = meter.split("/")
        t = ET.Element("time")
        ET.SubElement(t, "beats").text = beats
        ET.SubElement(t, "beat-type").text = beat_type
        # MusicXML order inside <attributes>: divisions, key, time, staves, clef
        children = list(attr)
        pos = 0
        for i, ch in enumerate(children):
            if ch.tag in ("divisions", "key"):
                pos = i + 1
        attr.insert(pos, t)
        changed = True
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    return changed


def strip_initial_meter(src: str, dst: str) -> bool:
    """Write `src` to `dst` without a time signature in its first measure (for staves whose gold meter
    cannot be determined, so the staff-initial meter is neither credited nor charged)."""
    tree = ET.parse(src)
    part = tree.getroot().find("part")
    first = part.find("measure") if part is not None else None
    changed = False
    if first is not None:
        for attr in first.findall("attributes"):
            for t in attr.findall("time"):
                attr.remove(t)
                changed = True
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    return changed


def normalize_gold_set(rows: list[dict], base_dir: str, out_dir: str) -> tuple[dict[str, str], dict]:
    """Normalize every gold staff into out_dir. Returns ({sampleId: path}, report)."""
    os.makedirs(out_dir, exist_ok=True)
    meters = inherited_meters(rows, base_dir)
    paths: dict[str, str] = {}
    report = {"inserted": [], "undetermined": []}
    for r in rows:
        src = os.path.join(base_dir, r["musicxmlRelPath"])
        dst = os.path.join(out_dir, os.path.basename(src))
        m = meters.get(r["sampleId"])
        if normalize_staff(src, dst, m):
            report["inserted"].append({"sampleId": r["sampleId"], "meter": m})
        elif m is None:
            report["undetermined"].append(r["sampleId"])
        paths[r["sampleId"]] = dst
    return paths, report


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Show the meter each gold staff inherits")
    parser.add_argument("--manifest", default=os.path.join(REPO_ROOT, "dombra_dataset", "manifest.jsonl"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in open(args.manifest, encoding="utf-8") if line.strip()]
    base = os.path.dirname(os.path.abspath(args.manifest))
    for sid, m in inherited_meters(rows, base).items():
        print(sid, m)


if __name__ == "__main__":
    main()
