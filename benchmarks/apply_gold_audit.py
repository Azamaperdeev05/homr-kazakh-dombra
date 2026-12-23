#!/usr/bin/env python3
"""
Apply the musician-reviewed gold corrections (benchmarks/gold_audit, 2026-12-19) to dombra_dataset.

Every correction below is backed either by a musician verdict in gold_audit/audit.json or by the printed
time signature on the scan. The script is idempotent: running it twice changes nothing the second time.

    python3 benchmarks/apply_gold_audit.py            # apply
    python3 benchmarks/apply_gold_audit.py --check    # exit 1 if anything is still to be applied
"""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD_DIR = os.path.join(REPO_ROOT, "dombra_dataset")
MANIFEST = os.path.join(GOLD_DIR, "manifest.jsonl")
AMAN = "aman_bol_sheshem_aman_bol_kuy"

# (sampleId, measure number, meter). The scan prints 8/8 where the transcription wrote 6/8 or 3/8
# ("8" misread as "3"); sys_20 m77 changes to 6/8 (musician verdict, 6 eighths in the bar).
METERS = [
    (f"{AMAN}_sys_01", "1", "8/8"),
    (f"{AMAN}_sys_09", "32", "8/8"),
    (f"{AMAN}_sys_13", "51", "8/8"),
    (f"{AMAN}_sys_20", "77", "6/8"),
    (f"{AMAN}_sys_21", "78", "8/8"),
    (f"{AMAN}_sys_23", "87", "8/8"),
]

# (sampleId, measure, index of the main chord the grace note precedes, step, alter, octave).
# Musician verdict "model is right": the gold missed these grace notes.
GRACES = [
    (f"{AMAN}_sys_02", "5", 2, "A", 0, 4),
    (f"{AMAN}_sys_02", "8", 2, "A", 0, 4),
    (f"{AMAN}_sys_03", "11", 2, "C", 0, 5),
    (f"{AMAN}_sys_03", "12", 2, "C", 0, 5),
]

# The gold of sys_23 starts with a bar from another system (C major, B natural; not on the scan).
DROP_FIRST_MEASURE = {f"{AMAN}_sys_23": "85"}


def gold_path(sample_id: str) -> str:
    return os.path.join(GOLD_DIR, "musicxml", f"{sample_id}.musicxml")


def measure(root, number: str):
    for m in root.iter("measure"):
        if m.get("number") == number:
            return m
    return None


def attributes(m):
    attrs = m.find("attributes")
    if attrs is None:
        attrs = ET.Element("attributes")
        m.insert(0, attrs)
    return attrs


def set_meter(m, meter: str) -> bool:
    beats, beat_type = meter.split("/")
    attrs = attributes(m)
    t = attrs.find("time")
    if t is not None and t.findtext("beats") == beats and t.findtext("beat-type") == beat_type:
        return False
    if t is None:
        t = ET.SubElement(attrs, "time")
        # MusicXML order inside <attributes>: divisions, key, time, ..., clef
        clef = attrs.find("clef")
        if clef is not None:
            attrs.remove(t)
            attrs.insert(list(attrs).index(clef), t)
    for child in list(t):
        t.remove(child)
    ET.SubElement(t, "beats").text = beats
    ET.SubElement(t, "beat-type").text = beat_type
    return True


def add_grace(m, index: int, step: str, alter: int, octave: int) -> bool:
    if any(n.find("grace") is not None for n in m.findall("note")):
        return False
    heads = [n for n in m.findall("note") if n.find("chord") is None]
    target = heads[index]
    g = ET.Element("note")
    ET.SubElement(g, "grace")
    p = ET.SubElement(g, "pitch")
    ET.SubElement(p, "step").text = step
    if alter:
        ET.SubElement(p, "alter").text = str(alter)
    ET.SubElement(p, "octave").text = str(octave)
    ET.SubElement(g, "voice").text = "1"
    ET.SubElement(g, "type").text = "eighth"
    ET.SubElement(g, "staff").text = "1"
    m.insert(list(m).index(target), g)
    return True


def drop_first_measure(root, number: str) -> bool:
    part = root.find("part")
    first = part.find("measure")
    if first is None or first.get("number") != number:
        return False
    nxt = [m for m in part.findall("measure")][1]
    old_attrs, new_attrs = first.find("attributes"), attributes(nxt)
    for tag in ("divisions", "clef"):
        src = old_attrs.find(tag) if old_attrs is not None else None
        if src is not None and new_attrs.find(tag) is None:
            if tag == "divisions":
                new_attrs.insert(0, src)
            else:
                new_attrs.append(src)
    part.remove(first)
    return True


def fix_manifest(check: bool) -> list[str]:
    changed = []
    lines = open(MANIFEST, encoding="utf-8").read().splitlines()
    out = []
    for line in lines:
        if line.strip():
            rec = json.loads(line)
            if rec["sampleId"] in DROP_FIRST_MEASURE:
                start = int(DROP_FIRST_MEASURE[rec["sampleId"]]) + 1
                if rec.get("startMeasure") != start:
                    rec["startMeasure"] = start
                    changed.append(f"manifest {rec['sampleId']}: startMeasure -> {start}")
                line = json.dumps(rec, ensure_ascii=False)
        out.append(line)
    if changed and not check:
        with open(MANIFEST, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
    return changed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="Report pending corrections, change nothing")
    args = ap.parse_args()

    by_file: dict[str, list] = {}
    for sid, num, meter in METERS:
        by_file.setdefault(sid, []).append(("meter", num, meter))
    for sid, num, idx, step, alter, octave in GRACES:
        by_file.setdefault(sid, []).append(("grace", num, (idx, step, alter, octave)))
    for sid, num in DROP_FIRST_MEASURE.items():
        by_file.setdefault(sid, []).insert(0, ("drop", num, None))

    changed: list[str] = []
    for sid, ops in sorted(by_file.items()):
        path = gold_path(sid)
        tree = ET.parse(path)
        root = tree.getroot()
        file_changed = False
        for kind, num, arg in ops:
            if kind == "drop":
                did = drop_first_measure(root, num)
            else:
                m = measure(root, num)
                if m is None:
                    raise SystemExit(f"{sid}: measure {num} not found")
                did = set_meter(m, arg) if kind == "meter" else add_grace(m, *arg)
            if did:
                changed.append(f"{sid} m{num}: {kind} {arg if arg is not None else ''}".rstrip())
                file_changed = True
        if file_changed and not args.check:
            tree.write(path, encoding="utf-8", xml_declaration=True)
    changed += fix_manifest(args.check)

    for line in changed:
        print(("pending: " if args.check else "applied: ") + line)
    if not changed:
        print("gold is up to date with the audit corrections")
    return 1 if (args.check and changed) else 0


if __name__ == "__main__":
    sys.exit(main())
