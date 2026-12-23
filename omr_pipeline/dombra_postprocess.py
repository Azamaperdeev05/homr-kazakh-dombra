#!/usr/bin/env python3
"""
Deterministic post-processor for raw `homr` MusicXML output on Kazakh dombra scores.

Repairs recurring `homr` failure modes observed on vintage printed dombra books:
1. Spurious mid-score non-treble clefs (e.g., C3 alto clef hallucination) + restoring
   diatonically shifted pitches back to Treble (G2) without introducing bogus accidentals.
2. Stray full-bar rests in secondary voices sitting under full chords (e.g., 3/8 dotted quarter).
3. Overflowing 3/8 measures (8th+8th+8th+8th or 8th+8th+16th+8th -> 8th+8th+16th+16th).
4. Missing tuplets on overflowing 2/4 and 3/4 measures:
   - Beat 1 3x8th + 1x4th in 2/4 -> 3/2 triplet on beat 1.
   - 6x16th overflow in 2/4 or two consecutive 3/2 16th-triplets -> single 6/4 sextuplet.
   - 7x16th overflow in 3/4 -> 7/4 septuplet (adjusting divisions to 84 if needed).
5. Explicit upward stems on single-voice beamed chord runs (standard dombra engraving).
6. Clean Kazakh metadata (title, composer, transcriber, part name "Домбыра").
"""

from __future__ import annotations

import argparse
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

STEPS = ["C", "D", "E", "F", "G", "A", "B"]

# Diatonic key-signature sharp/flat pitch classes by fifths
KEY_ALTERS: dict[int, dict[str, int]] = {
    -3: {"B": -1, "E": -1, "A": -1},
    -2: {"B": -1, "E": -1},
    -1: {"B": -1},
    0: {},
    1: {"F": 1},
    2: {"F": 1, "C": 1},
    3: {"F": 1, "C": 1, "G": 1},
}


@dataclass
class FixLog:
    removed_clefs: int = 0
    restored_clef_notes: int = 0
    removed_stray_rests: int = 0
    fixed_3_8_overflows: int = 0
    fixed_tuplets: int = 0
    normalized_stems: int = 0
    slashed_graces: int = 0
    details: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "removed_clefs": self.removed_clefs,
            "restored_clef_notes": self.restored_clef_notes,
            "removed_stray_rests": self.removed_stray_rests,
            "fixed_3_8_overflows": self.fixed_3_8_overflows,
            "fixed_tuplets": self.fixed_tuplets,
            "normalized_stems": self.normalized_stems,
            "slashed_graces": self.slashed_graces,
            "details": self.details,
        }


def shift_pitch_diatonic(pitch_el: ET.Element, delta_steps: int, key_fifths: int) -> None:
    """Shift a MusicXML <pitch> element by delta diatonic steps and reconcile key alter."""
    step_el = pitch_el.find("step")
    oct_el = pitch_el.find("octave")
    if step_el is None or oct_el is None or step_el.text not in STEPS:
        return
    old_step = step_el.text
    old_idx = STEPS.index(old_step) + int(oct_el.text) * 7
    new_oct, new_step_idx = divmod(old_idx + delta_steps, 7)
    new_step = STEPS[new_step_idx]
    step_el.text = new_step
    oct_el.text = str(new_oct)

    # Reconcile <alter>: if old note only had an alter because it matched the key signature
    # on its old step (e.g., F# under K=1 shifted to E -> would become bogus E#!), map it
    # cleanly to the key signature's alter for the NEW step.
    alt_el = pitch_el.find("alter")
    ks_map = KEY_ALTERS.get(key_fifths, {})
    old_ks_alt = ks_map.get(old_step, 0)
    new_ks_alt = ks_map.get(new_step, 0)
    old_alt = int(alt_el.text) if (alt_el is not None and alt_el.text) else 0

    if old_alt == old_ks_alt:
        if new_ks_alt == 0:
            if alt_el is not None:
                pitch_el.remove(alt_el)
        else:
            if alt_el is None:
                alt_el = ET.Element("alter")
                # insert after <step>
                pitch_el.insert(1, alt_el)
            alt_el.text = str(new_ks_alt)


def diatonic_index(pitch_el: ET.Element) -> int:
    step = pitch_el.findtext("step") or "C"
    octv = int(pitch_el.findtext("octave") or "4")
    return STEPS.index(step) + octv * 7


def group_voice_slots(measure: ET.Element, voice_id: str) -> list[list[ET.Element]]:
    """Group consecutive chord notes of a voice into vertical chord slots."""
    slots: list[list[ET.Element]] = []
    for n in measure.findall("note"):
        if (n.findtext("voice") or "1") != voice_id:
            continue
        if n.find("chord") is not None and slots:
            slots[-1].append(n)
        else:
            slots.append([n])
    return slots


def expected_bar_divisions(beats: int, beat_type: int, divisions: int) -> int:
    return int(round(beats * (4.0 / beat_type) * divisions))


def fix_spurious_clefs(root: ET.Element, log: FixLog) -> None:
    """
    Dombra music uses single-staff Treble clef (G2) throughout.
    1. Strip spurious multi-staff (<staves>2</staves>, <staff>2</staff>) artifacts caused by
       scan streaks on left margins.
    2. When `homr` hallucinates Alto clef (C3, delta=+6) or Bass clef (F4, delta=+12),
       remove the spurious clef and restore diatonically shifted notes back to Treble (G2).
    """
    # Normalize spurious multi-staff declarations to single staff
    for m in root.findall(".//measure"):
        for attr in m.findall("attributes"):
            st_el = attr.find("staves")
            if st_el is not None and st_el.text != "1":
                attr.remove(st_el)
        for n in m.findall("note"):
            st_n = n.find("staff")
            if st_n is not None and st_n.text != "1":
                st_n.text = "1"

    cur_clef = ("G", "2")
    cur_fifths = 0

    for m in root.findall(".//measure"):
        mnum = int(m.attrib.get("number", "0"))
        for attr in list(m.findall("attributes")):
            kf = attr.findtext("key/fifths")
            if kf is not None:
                cur_fifths = int(kf)
            for clef in list(attr.findall("clef")):
                sign = clef.findtext("sign") or "G"
                line = clef.findtext("line") or "2"
                cnum = clef.attrib.get("number")
                if cnum and cnum != "1":
                    attr.remove(clef)
                    log.removed_clefs += 1
                    continue
                cur_clef = (sign, line)
                if mnum > 1:
                    attr.remove(clef)
                    log.removed_clefs += 1
                    log.details.append(f"m.{mnum}: removed spurious/redundant clef {sign}{line}")
                elif (sign, line) != ("G", "2"):
                    clef.find("sign").text = "G"
                    clef.find("line").text = "2"
                    log.removed_clefs += 1
                    log.details.append(f"m.{mnum}: forced initial clef {sign}{line} -> G2")
            if len(attr) == 0:
                m.remove(attr)

        delta_map = {("C", "3"): 6, ("F", "4"): 12}
        if cur_clef in delta_map:
            delta = delta_map[cur_clef]
            notes_with_pitch = [n for n in m.findall("note") if n.find("pitch") is not None]
            if not notes_with_pitch:
                continue
            indices = [diatonic_index(n.find("pitch")) for n in notes_with_pitch]
            # Threshold below C4 (idx 28) is impossible in standard Treble dombra notation
            low_thresh = 28 if cur_clef == ("C", "3") else 27
            has_low = any(idx < low_thresh for idx in indices)
            med_idx = sorted(indices)[len(indices) // 2]

            if med_idx <= 30 and has_low:
                for n in notes_with_pitch:
                    shift_pitch_diatonic(n.find("pitch"), +delta, cur_fifths)
                    log.restored_clef_notes += 1
                log.details.append(f"m.{mnum}: shifted full {cur_clef[0]}{cur_clef[1]} measure ({len(notes_with_pitch)} notes) -> G2")
            elif has_low:
                shifted_here = 0
                for v in ("1", "2", "3"):
                    slots = group_voice_slots(m, v)
                    for slot in slots:
                        p_els = [n.find("pitch") for n in slot if n.find("pitch") is not None]
                        if not p_els:
                            continue
                        min_i = min(diatonic_index(p) for p in p_els)
                        max_i = max(diatonic_index(p) for p in p_els)
                        if min_i <= 27 and max_i <= 31:
                            for p in p_els:
                                shift_pitch_diatonic(p, +delta, cur_fifths)
                                shifted_here += 1
                                log.restored_clef_notes += 1
                if shifted_here:
                    log.details.append(f"m.{mnum}: shifted {shifted_here} {cur_clef[0]}{cur_clef[1]} notes -> G2")


def fix_stray_secondary_rests(root: ET.Element, log: FixLog) -> None:
    """Remove secondary voices that contain ONLY rests (common homr artifact under chords)."""
    for m in root.findall(".//measure"):
        mnum = int(m.attrib.get("number", "0"))
        voices: dict[str, list[ET.Element]] = {}
        for n in m.findall("note"):
            v = n.findtext("voice") or "1"
            voices.setdefault(v, []).append(n)
        if len(voices) < 2:
            continue
        for v, v_notes in list(voices.items()):
            if v == "1":
                continue
            if all(n.find("rest") is not None for n in v_notes):
                for n in v_notes:
                    m.remove(n)
                    log.removed_stray_rests += 1
                # Also prune trailing <backup> that preceded the removed voice if no notes follow it
                children = list(m)
                for idx in range(len(children) - 1, -1, -1):
                    if children[idx].tag == "backup":
                        # Check if any <note> appears after this backup
                        if not any(c.tag == "note" for c in children[idx + 1 :]):
                            m.remove(children[idx])
                log.details.append(f"m.{mnum}: removed rest-only stray voice v{v}")


def apply_tuplet_to_slots(
    slots: list[list[ET.Element]],
    actual: int,
    normal: int,
    new_dur: int,
    add_bracket: bool = True,
) -> None:
    """Apply <time-modification> and <tuplet> markers to a contiguous slice of chord slots."""
    for idx, slot in enumerate(slots):
        for j, n in enumerate(slot):
            d_el = n.find("duration")
            if d_el is not None:
                d_el.text = str(new_dur)
            tm = n.find("time-modification")
            if tm is None:
                tm = ET.Element("time-modification")
                # insert after <type> or <voice>
                type_el = n.find("type")
                pos = list(n).index(type_el) + 1 if type_el is not None else len(n)
                n.insert(pos, tm)
            else:
                tm.clear()
            ET.SubElement(tm, "actual-notes").text = str(actual)
            ET.SubElement(tm, "normal-notes").text = str(normal)

            # Only primary note in chord gets <tuplet> notation
            if j == 0:
                nt = n.find("notations")
                if nt is not None:
                    for old_t in list(nt.findall("tuplet")):
                        nt.remove(old_t)
                if add_bracket and idx in (0, len(slots) - 1):
                    if nt is None:
                        nt = ET.SubElement(n, "notations")
                    t_attrs = {"type": "start" if idx == 0 else "stop"}
                    ET.SubElement(nt, "tuplet", t_attrs)


def fix_rhythm_and_tuplets(root: ET.Element, log: FixLog) -> None:
    """Fix recurring 3/8 overflows and missing 3/2, 6/4, 7/4 tuplets."""
    cur_div = 12
    cur_beats, cur_btype = 4, 4

    for m in root.findall(".//measure"):
        mnum = int(m.attrib.get("number", "0"))
        for attr in m.findall("attributes"):
            d = attr.findtext("divisions")
            if d:
                cur_div = int(d)
            tb = attr.findtext("time/beats")
            tt = attr.findtext("time/beat-type")
            if tb and tt:
                cur_beats, cur_btype = int(tb), int(tt)

        exp_dur = expected_bar_divisions(cur_beats, cur_btype, cur_div)
        v1_slots = group_voice_slots(m, "1")
        if not v1_slots:
            continue
        v1_dur = sum(int(s[0].findtext("duration") or "0") for s in v1_slots)
        v1_types = [s[0].findtext("type") or "" for s in v1_slots]

        # Pattern A: 3/8 overflow where 4 slots are [8th, 8th, 8th, 8th] or [8th, 8th, 16th, 8th]
        if (cur_beats, cur_btype) == (3, 8) and len(v1_slots) == 4 and v1_dur > exp_dur:
            if v1_types in (["eighth", "eighth", "eighth", "eighth"], ["eighth", "eighth", "16th", "eighth"]):
                d16 = cur_div // 4
                if d16 > 0:
                    for idx_slot, b2 in [(2, "begin"), (3, "end")]:
                        for j, n in enumerate(v1_slots[idx_slot]):
                            n.find("duration").text = str(d16)
                            n.find("type").text = "16th"
                            if j == 0:
                                # Ensure beam 2 exists
                                b2_el = None
                                for b in n.findall("beam"):
                                    if b.attrib.get("number") == "2":
                                        b2_el = b
                                if b2_el is None:
                                    b2_el = ET.SubElement(n, "beam", {"number": "2"})
                                b2_el.text = b2
                    log.fixed_3_8_overflows += 1
                    log.details.append(f"m.{mnum}: normalized overflowing 3/8 bar to 8th+8th+16th+16th")
                    continue

        # Pattern B: 2/4 with [8th, 8th, 8th, quarter] (v1_dur = 5 eighths) -> beat 1 is 3/2 triplet
        if (cur_beats, cur_btype) == (2, 4) and v1_types == ["eighth", "eighth", "eighth", "quarter"] and v1_dur > exp_dur:
            if cur_div % 3 == 0:
                d_trip = (cur_div // 3)
                for v in ("1", "2"):
                    v_slots = group_voice_slots(m, v)
                    if [s[0].findtext("type") for s in v_slots] == ["eighth", "eighth", "eighth", "quarter"]:
                        apply_tuplet_to_slots(v_slots[:3], 3, 2, d_trip, add_bracket=True)
                # Fix any <backup> duration to match exact 2/4
                for bk in m.findall("backup"):
                    bk.find("duration").text = str(exp_dur)
                log.fixed_tuplets += 1
                log.details.append(f"m.{mnum}: restored missing 3/2 triplet on beat 1 of 2/4")
                continue

        # Pattern C: 2/4 with 3 eighths (triplet) + 6 sixteenths (unmarked sextuplet)
        if (cur_beats, cur_btype) == (2, 4) and len(v1_slots) == 9 and v1_dur > exp_dur:
            if v1_types[:3] == ["eighth"] * 3 and v1_types[3:] == ["16th"] * 6 and cur_div % 6 == 0:
                apply_tuplet_to_slots(v1_slots[3:], 6, 4, cur_div // 6, add_bracket=True)
                log.fixed_tuplets += 1
                log.details.append(f"m.{mnum}: restored missing 6/4 sextuplet on beat 2 of 2/4")
                continue

        # Pattern D: 3/4 with two consecutive 3/2 16th-triplets (6 sixteenths total) -> merge to single 6/4 sextuplet
        if (cur_beats, cur_btype) == (3, 4) and len(v1_slots) == 12:
            if v1_types[:3] == ["eighth"] * 3 and v1_types[3:9] == ["16th"] * 6 and v1_types[9:] == ["eighth"] * 3:
                tms = [s[0].findtext("time-modification/actual-notes") for s in v1_slots[3:9]]
                if tms == ["3"] * 6 and cur_div % 6 == 0:
                    apply_tuplet_to_slots(v1_slots[3:9], 6, 4, cur_div // 6, add_bracket=True)
                    log.fixed_tuplets += 1
                    log.details.append(f"m.{mnum}: merged split 3+3 16th triplets into single 6/4 sextuplet")
                    continue


def normalize_single_voice_stems(root: ET.Element, log: FixLog) -> None:
    """Set explicit <stem>up</stem> on single-voice beamed chord runs in 3/8 and 7/8."""
    cur_beats, cur_btype = 4, 4
    for m in root.findall(".//measure"):
        mnum = int(m.attrib.get("number", "0"))
        for attr in m.findall("attributes"):
            tb = attr.findtext("time/beats")
            tt = attr.findtext("time/beat-type")
            if tb and tt:
                cur_beats, cur_btype = int(tb), int(tt)

        voices = {n.findtext("voice") or "1" for n in m.findall("note")}
        if voices != {"1"}:
            continue
        if (cur_beats, cur_btype) not in ((3, 8), (7, 8)):
            continue
        notes = m.findall("note")
        has_beams = any(n.find("beam") is not None for n in notes)
        has_chords = any(n.find("chord") is not None for n in notes)
        # Skip high-ledger-line bars (e.g. a5-e6) where downward stems are standard
        max_idx = max((diatonic_index(n.find("pitch")) for n in notes if n.find("pitch") is not None), default=0)
        if has_beams and has_chords and max_idx <= 37:  # <= E5
            changed = False
            for n in notes:
                st = n.find("stem")
                if st is None:
                    st = ET.Element("stem")
                    # insert before first <beam> or <notations>
                    insert_pos = len(n)
                    for idx, child in enumerate(list(n)):
                        if child.tag in ("beam", "notations"):
                            insert_pos = idx
                            break
                    n.insert(insert_pos, st)
                    st.text = "up"
                    changed = True
            if changed:
                log.normalized_stems += 1
                log.details.append(f"m.{mnum}: set explicit upward stems on {cur_beats}/{cur_btype} chord run")


def apply_metadata(root: ET.Element, title: str | None, composer: str | None, part_name: str = "Домбыра") -> None:
    if title:
        wt = root.find(".//work/work-title")
        if wt is not None:
            wt.text = title
        mt = root.find(".//movement-title")
        if mt is not None:
            mt.text = title
        for cw in root.findall(".//credit-words"):
            cw.text = title
    if composer:
        ident = root.find("identification")
        if ident is None:
            ident = ET.Element("identification")
            root.insert(1, ident)
        creators = [c for c in ident.findall("creator") if c.attrib.get("type") == "composer"]
        if creators:
            creators[0].text = composer
        else:
            c = ET.SubElement(ident, "creator", {"type": "composer"})
            c.text = composer
    pn = root.find(".//part-list/score-part/part-name")
    if pn is not None and part_name:
        pn.text = part_name


def fix_grace_slashes(root: ET.Element, log: FixLog) -> None:
    """Set slash="yes" on grace notes so acciaccaturas render with the '/' slash used in Kazakh dombra books."""
    for g in root.findall(".//note/grace"):
        if g.attrib.get("slash") != "yes":
            g.set("slash", "yes")
            log.slashed_graces += 1


def postprocess_musicxml(
    in_path: str,
    out_path: str,
    title: str | None = None,
    composer: str | None = None,
    part_name: str = "Домбыра",
) -> FixLog:
    tree = ET.parse(in_path)
    root = tree.getroot()
    log = FixLog()

    apply_metadata(root, title=title, composer=composer, part_name=part_name)
    fix_spurious_clefs(root, log)
    fix_stray_secondary_rests(root, log)
    fix_rhythm_and_tuplets(root, log)
    normalize_single_voice_stems(root, log)
    fix_grace_slashes(root, log)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description="Kazakh Dombra Post-Processor for homr MusicXML")
    parser.add_argument("input", help="Input raw homr MusicXML path")
    parser.add_argument("output", help="Output repaired MusicXML path")
    parser.add_argument("--title", default=None)
    parser.add_argument("--composer", default=None)
    parser.add_argument("--part-name", default="Домбыра")
    parser.add_argument("--report-json", default=None, help="Optional JSON log path")
    args = parser.parse_args()

    log = postprocess_musicxml(args.input, args.output, title=args.title, composer=args.composer, part_name=args.part_name)
    print(json.dumps(log.to_dict(), ensure_ascii=False, indent=2))
    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump(log.to_dict(), f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
