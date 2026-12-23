#!/usr/bin/env python3
"""
Check the labels of a training pack the way homr reads them: do the bars fill the time signature that is printed?

This would have caught the atlas triplets of v15a/v15b, whose labels said plain 16ths. Needs homr's training code:
  omr_training/_train_venv/bin/python omr_training/check_labels.py omr_training/build_pack_v15
With --drop ZIP, synthetic staves with a wrong bar are taken out of the manifest, in the folder and in the zip.
Exit code 1 if more than one bar in a hundred is wrong (one in ten for the few human-checked staves, where the books
themselves leave out a time signature).
"""

from __future__ import annotations

import collections
import json
import os
import sys
import xml.etree.ElementTree as ET
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "_homr_src")]


def main() -> None:
    import homr.transformer.vocabulary as voc
    from training.omr_datasets.music_xml_parser import music_xml_file_to_tokens, normalize_barlines_and_repeats

    import homr_fixes as hf

    pack = sys.argv[1]
    with open(os.path.join(pack, "pack_manifest.json"), encoding="utf-8") as f:
        samples = json.load(f)["samples"]
    count, bad, tuplets = collections.defaultdict(collections.Counter), collections.defaultdict(list), collections.defaultdict(lambda: [0, 0])
    wrong_staves: set[str] = set()
    headless: list[str] = []  # staves whose label does not begin with a clef and a key
    for s in samples:
        kind = s["sampleId"].split("_")[0] if s["source"] == "synthetic" else s["source"]
        path = os.path.join(pack, s["musicxml"])
        symbols = normalize_barlines_and_repeats(music_xml_file_to_tokens(path)[0])
        if [x.rhythm.split("_")[0] for x in symbols if x.rhythm != "repeatStart"][:2] != ["clef", "keySignature"]:
            headless.append(s["sampleId"])
        tuplets[kind][0] += sum(1 for _ in ET.parse(path).getroot().iter("time-modification"))
        tuplets[kind][1] += sum(x.is_tuplet() for x in symbols if x.rhythm.startswith(("note", "rest")))
        meters, meter = [], None  # homr's label holds only the lower digit of a time signature, so take it from the MusicXML
        for m in ET.parse(path).getroot().iter("measure"):
            if m.findtext("attributes/time/beats"):
                meter = Fraction(int(m.findtext("attributes/time/beats")), int(m.findtext("attributes/time/beat-type")))
            meters.append(meter)
        bars = hf._bars(symbols, {"key": None, "meter": None}, voc)
        if len(bars) != len(meters):
            count[kind]["other number of bars"] += 1
            wrong_staves.add(s["sampleId"])
            continue
        for i, (bar, meter) in enumerate(zip(bars, meters), 1):
            if bar["music"] and meter is not None:
                count[kind]["bars"] += 1
                if bar["length"] != meter:
                    count[kind]["wrong"] += 1
                    wrong_staves.add(s["sampleId"])
                    bad[kind].append(f"{s['sampleId']}:{i} ({bar['length']} in {meter})")
    failed = False
    for kind, c in count.items():
        share = c["wrong"] / max(1, c["bars"])
        print(f"{kind:20s} bars {c['bars']:6d} wrong length {c['wrong']:5d} ({100 * share:.1f}%)  tuplet notes printed {tuplets[kind][0]}, in the label {tuplets[kind][1]}  "
              f"staves with another number of bars {c['other number of bars']}  {bad[kind][:3]}")
        failed |= (kind in ("atlas", "hard", "synth") and share > 0.01) or (kind == "real_gold" and share > 0.1)
        failed |= abs(tuplets[kind][0] - tuplets[kind][1]) > 0.02 * max(1, tuplets[kind][0])
    print("labels without a clef and key at the start:", len(headless), headless[:5])
    failed |= bool(headless)
    if "--drop" in sys.argv and not failed:
        import subprocess

        path = os.path.join(pack, "pack_manifest.json")
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
        before = len(meta["samples"])
        meta["samples"] = [s for s in meta["samples"] if not (s["source"] == "synthetic" and s["sampleId"] in wrong_staves)]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        subprocess.run(["zip", "-q", os.path.abspath(sys.argv[sys.argv.index("--drop") + 1]), "pack_manifest.json"], cwd=pack, check=True)
        print("dropped", before - len(meta["samples"]), "synthetic staves")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
