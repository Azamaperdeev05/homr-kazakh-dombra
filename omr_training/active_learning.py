#!/usr/bin/env python3
"""
Phase-2 Active Learning utilities for `homr-kazakh-dombra`.

Provides pure-Python (stdlib-only) helpers used across Modal mining, local CLI tools,
and `omr_review_app/server.py`:
  - Staff musical feature extraction (dynamics, grace notes, tuplets, irregular meters, double-stops)
  - Kazakh bar-by-bar diffing between `v7` and `stock` teachers (including dynamics & meters)
  - Disagreement classification and balanced diverse batch selection across books/kuis
  - LCM-normalized per-bar MusicXML merging (`v7` + `stock` hybrid gold creation)
  - Leak-checked export of human-verified Active Learning staves into `dombra_dataset/`
"""

from __future__ import annotations

import collections
import copy
import json
import math
import os
import re
import shutil
import xml.etree.ElementTree as ET
from datetime import datetime
from fractions import Fraction

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))

STEPS_KZ = {"C": "До", "D": "Ре", "E": "Ми", "F": "Фа", "G": "Соль", "A": "Ля", "B": "Си"}
DUR_KZ = {
    Fraction(0): "форшлаг",
    Fraction(1, 6): "16-лық триоль",
    Fraction(1, 4): "16-лық",
    Fraction(1, 3): "8-лік триоль",
    Fraction(1, 2): "8-лік",
    Fraction(3, 4): "нүктелі 8-лік",
    Fraction(1): "4-тік",
    Fraction(3, 2): "нүктелі 4-тік",
    Fraction(2): "2-лік",
    Fraction(3): "нүктелі 2-лік",
    Fraction(4): "бүтін",
}
CATEGORY_LABELS_KZ = {
    "dynamics": "Динамика",
    "tuplet": "Триоль",
    "grace": "Форшлаг",
    "meter": "Өлшем",
    "double_stop": "Қос ішек",
    "beat_fix": "Такт түзету",
    "collapse_rescue": "Құлауды құтқару",
    "general": "Айырмашылық",
}
AL_VERDICTS = ("", "v7", "stock", "mixed", "both_wrong", "skip")
IRREGULAR_EIGHTH_BEATS = {3, 5, 7, 8, 9, 10, 11, 13}
STRONG_DYNAMICS = {"ff", "fff", "pp", "ppp", "sfz", "fz", "fp", "rfz"}


def _extract_kui_key(page_or_id: str) -> str:
    m = re.search(r"k(\d+)", str(page_or_id or ""))
    if m:
        return f"k{int(m.group(1)):04d}"
    return str(page_or_id or "unknown").split("-")[0]


def _bar_dynamics(measure: ET.Element) -> list[str]:
    out: list[str] = []
    for dy in measure.findall(".//dynamics"):
        for child in dy:
            tag = (child.tag or "").strip()
            if tag:
                out.append(tag)
    return out


def extract_staff_features(root: ET.Element) -> dict:
    """Extract musical complexity & rhythmic exactness features from a single-system MusicXML root."""
    part = root.find("part")
    measures = part.findall("measure") if part is not None else []
    div = 12
    beats, beat_type = 4, 4

    dynamics: list[str] = []
    grace_count = 0
    tuplet_count = 0
    chord_count = 0
    note_count = 0
    rest_count = 0
    exact_bars = 0
    irregular_meters: list[str] = []
    meters: list[str] = []
    spurious_clefs = 0
    multi_staves = 0
    first_is_rest: bool | None = None

    for m in measures:
        for attr in m.findall("attributes"):
            if attr.findtext("divisions"):
                try:
                    div = max(1, int(attr.findtext("divisions") or div))
                except ValueError:
                    pass
            t = attr.find("time")
            if t is not None and t.findtext("beats") and t.findtext("beat-type"):
                try:
                    beats = int(t.findtext("beats") or beats)
                    beat_type = int(t.findtext("beat-type") or beat_type)
                    m_str = f"{beats}/{beat_type}"
                    meters.append(m_str)
                    if (beat_type == 8 and beats in IRREGULAR_EIGHTH_BEATS) or (beat_type == 4 and beats in (5, 7)):
                        irregular_meters.append(m_str)
                except ValueError:
                    pass
            if attr.find("staves") is not None:
                try:
                    if int(attr.findtext("staves") or 1) > 1:
                        multi_staves += 1
                except ValueError:
                    pass
            for cl in attr.findall("clef"):
                if f"{cl.findtext('sign')}{cl.findtext('line')}" != "G2":
                    spurious_clefs += 1

        dynamics.extend(_bar_dynamics(m))

        expected_div = div * beats * (4.0 / max(1, beat_type))
        v1_sum = 0
        for n in m.findall("note"):
            is_grace = n.find("grace") is not None
            is_rest = n.find("rest") is not None
            is_chord = n.find("chord") is not None
            if first_is_rest is None and not is_grace:
                first_is_rest = is_rest
            if is_grace:
                grace_count += 1
                continue
            if n.find("time-modification") is not None:
                tuplet_count += 1
            if is_rest:
                rest_count += 1
            else:
                note_count += 1
                if is_chord:
                    chord_count += 1
            if not is_chord and (n.findtext("voice") or "1") == "1":
                try:
                    v1_sum += int(n.findtext("duration") or 0)
                except ValueError:
                    pass
        if abs(v1_sum - expected_div) <= 0.5:
            exact_bars += 1

    total_bars = len(measures)
    return {
        "measureCount": total_bars,
        "exactBars": exact_bars,
        "mismatchBars": max(0, total_bars - exact_bars),
        "exactBarRatio": round(exact_bars / max(1, total_bars), 4),
        "noteCount": note_count,
        "restCount": rest_count,
        "chordCount": chord_count,
        "graceCount": grace_count,
        "tupletCount": tuplet_count,
        "dynamics": dynamics,
        "meters": meters,
        "irregularMeters": irregular_meters,
        "spuriousClefs": spurious_clefs,
        "multiStaves": multi_staves,
        "firstIsRest": bool(first_is_rest),
    }


def bar_events_from_root(root: ET.Element) -> list[dict]:
    """Per-measure time signature, dynamics, and (onset, duration, pitch) multiset."""
    part = root.find("part")
    div = 1
    out: list[dict] = []
    for m in part.findall("measure") if part is not None else []:
        info = {
            "time": None,
            "dynamics": collections.Counter(_bar_dynamics(m)),
            "events": collections.Counter(),
        }
        for a in m.findall("attributes"):
            if a.findtext("divisions"):
                try:
                    div = max(1, int(a.findtext("divisions") or div))
                except ValueError:
                    pass
            t = a.find("time")
            if t is not None and t.findtext("beats") and t.findtext("beat-type"):
                info["time"] = f"{t.findtext('beats')}/{t.findtext('beat-type')}"
        cur = last = Fraction(0)
        for el in m:
            if el.tag == "backup":
                cur -= Fraction(int(el.findtext("duration") or 0), div)
            elif el.tag == "forward":
                cur += Fraction(int(el.findtext("duration") or 0), div)
            elif el.tag == "note":
                chord = el.find("chord") is not None
                grace = el.find("grace") is not None
                on = last if chord else cur
                dur = Fraction(0) if grace else Fraction(int(el.findtext("duration") or 0), div)
                p = el.find("pitch")
                if el.find("rest") is not None:
                    pitch = "R"
                elif p is not None and p.findtext("step") in STEPS_KZ:
                    pitch = (
                        p.findtext("step"),
                        int(float(p.findtext("alter") or 0)),
                        int(p.findtext("octave") or 4),
                    )
                else:
                    continue
                info["events"][(on, dur, pitch)] += 1
                if not chord:
                    last = cur
                    if not grace:
                        cur += dur
        out.append(info)
    return out


def kz_note_label(ev: tuple) -> str:
    """Format a note event tuple (onset, duration, pitch) in concise Kazakh notation."""
    _, dur, pitch = ev
    d = DUR_KZ.get(dur, f"{dur}")
    if pitch == "R":
        return f"үзіліс ({d})"
    step, alter, octave = pitch
    acc = {1: "♯", -1: "♭", 2: "𝄪", -2: "𝄫"}.get(alter, "")
    return f"{STEPS_KZ.get(step, step)}{acc}{octave} ({d})"


def _event_sort_key(ev: tuple) -> tuple:
    """Total-order sort key for (onset, duration, pitch) events where pitch is 'R' or (step, alter, octave)."""
    on, dur, pitch = ev
    if pitch == "R":
        return (on, dur, 0, "", 0, 0)
    step, alter, octave = pitch
    return (on, dur, 1, str(step), int(alter), int(octave))


def diff_teacher_bars(v7_root: ET.Element, stock_root: ET.Element) -> list[dict]:
    """Return Kazakh-formatted per-bar differences between v7 and stock roots."""
    v7_bars = bar_events_from_root(v7_root)
    st_bars = bar_events_from_root(stock_root)
    diffs: list[dict] = []
    for i in range(max(len(v7_bars), len(st_bars))):
        a = v7_bars[i] if i < len(v7_bars) else {"time": None, "dynamics": collections.Counter(), "events": collections.Counter()}
        b = st_bars[i] if i < len(st_bars) else {"time": None, "dynamics": collections.Counter(), "events": collections.Counter()}
        only_a = a["events"] - b["events"]
        only_b = b["events"] - a["events"]
        dyn_a = a["dynamics"] - b["dynamics"]
        dyn_b = b["dynamics"] - a["dynamics"]
        time_diff = a["time"] != b["time"]
        if only_a or only_b or dyn_a or dyn_b or time_diff:
            v7_tags = [kz_note_label(e) for e in sorted(only_a.elements(), key=_event_sort_key)[:12]]
            st_tags = [kz_note_label(e) for e in sorted(only_b.elements(), key=_event_sort_key)[:12]]
            for d_tok in sorted(dyn_a.elements()):
                v7_tags.insert(0, f"Динамика: {d_tok}")
            for d_tok in sorted(dyn_b.elements()):
                st_tags.insert(0, f"Динамика: {d_tok}")
            diffs.append({
                "bar": i + 1,
                "v7Time": a["time"],
                "stockTime": b["time"],
                "v7Only": v7_tags,
                "stockOnly": st_tags,
            })
    return diffs


def classify_disagreement(
    v7_root: ET.Element,
    stock_root: ET.Element,
    teacher_dist: float,
) -> dict:
    """
    Score and categorize a `v7` vs `stock` disagreement for Active Learning triage.
    Prioritizes the exact error classes diagnosed in Phase 1 (dynamics, tuplets, grace notes,
    irregular meters, dense double-stops, and single-teacher collapses).
    """
    f_v7 = extract_staff_features(v7_root)
    f_st = extract_staff_features(stock_root)
    bar_diffs = diff_teacher_bars(v7_root, stock_root)

    categories: list[str] = []
    score = 0.0

    # 1. Dynamics disagreement (highest priority — directly fixes aman_bol_sys_18 ff suppression)
    dyn_v7 = collections.Counter(f_v7["dynamics"])
    dyn_st = collections.Counter(f_st["dynamics"])
    dyn_sym_diff = (dyn_v7 - dyn_st) + (dyn_st - dyn_v7)
    if dyn_sym_diff:
        categories.append("dynamics")
        score += 45.0
        if any(d in STRONG_DYNAMICS for d in dyn_sym_diff):
            score += 30.0
    elif dyn_v7 or dyn_st:
        # Even if both saw the same dynamic, having a dynamic on a disagreed staff is extra valuable
        score += 12.0

    # 2. Tuplet / triplet disagreement (directly attacks qosalqa_sys_06 35.48% error)
    if f_v7["tupletCount"] != f_st["tupletCount"] or (max(f_v7["tupletCount"], f_st["tupletCount"]) > 0 and teacher_dist > 0):
        categories.append("tuplet")
        score += 38.0

    # 3. Grace-note disagreement (directly attacks aman_bol_sys_03 & sys_08)
    if f_v7["graceCount"] != f_st["graceCount"]:
        categories.append("grace")
        score += 32.0

    # 4. Irregular / mismatched meter disagreement
    meter_diff = any(d["v7Time"] != d["stockTime"] for d in bar_diffs)
    if meter_diff or f_v7["irregularMeters"] != f_st["irregularMeters"]:
        categories.append("meter")
        score += 24.0
    elif f_v7["irregularMeters"] or f_st["irregularMeters"]:
        score += 8.0

    # 5. Dense double-stop / chord disagreement
    if max(f_v7["chordCount"], f_st["chordCount"]) >= 8 and teacher_dist > 0:
        categories.append("double_stop")
        score += 18.0

    # 6. Collapse rescue: one teacher collapsed (huge distance) while the other stayed beat-exact
    v7_exact = f_v7["mismatchBars"] == 0 and f_v7["measureCount"] >= 2
    st_exact = f_st["mismatchBars"] == 0 and f_st["measureCount"] >= 2
    if teacher_dist >= 0.45 and (v7_exact ^ st_exact):
        categories.append("collapse_rescue")
        score += 35.0
    elif v7_exact ^ st_exact:
        categories.append("beat_fix")
        score += 16.0

    if not categories:
        categories.append("general")

    # Fast-review ergonomics bonus: same bar count + at least one teacher beat-exact
    same_bar_count = f_v7["measureCount"] == f_st["measureCount"] and f_v7["measureCount"] >= 2
    if same_bar_count:
        score += 14.0
    if v7_exact or st_exact:
        score += 14.0
    if v7_exact and st_exact:
        score += 6.0

    # Sweet-spot disagreement bonus (localized 1-3 bar diffs are easiest to verify cleanly)
    if 0.015 <= teacher_dist <= 0.35:
        score += 14.0
    elif teacher_dist > 0.65 and "collapse_rescue" not in categories:
        score -= 20.0
    if 1 <= len(bar_diffs) <= 3:
        score += 8.0

    return {
        "categories": categories,
        "priorityScore": round(score, 2),
        "teacherDisagreement": round(float(teacher_dist), 4),
        "sameBarCount": same_bar_count,
        "v7Features": f_v7,
        "stockFeatures": f_st,
        "barDiffs": bar_diffs,
    }


def select_diverse_al_batch(
    candidates: list[dict],
    limit: int = 50,
    max_per_kui: int = 2,
    quotas: dict[str, int] | None = None,
) -> list[dict]:
    """
    Select up to `limit` highest-value Active Learning candidates with balanced category quotas
    and per-kui diversity capping so one kui cannot dominate the review batch.
    """
    if limit <= 0 or not candidates:
        return []
    default_quotas = {
        "dynamics": max(2, int(round(limit * 0.24))),
        "tuplet": max(2, int(round(limit * 0.20))),
        "grace": max(2, int(round(limit * 0.20))),
        "meter": max(2, int(round(limit * 0.16))),
        "double_stop": max(1, int(round(limit * 0.12))),
    }
    cat_quotas = quotas if quotas is not None else default_quotas

    ordered = sorted(
        candidates,
        key=lambda c: (
            float(c.get("priorityScore", 0.0)),
            float(c.get("teacherDisagreement", 0.0)),
            str(c.get("sampleId", "")),
        ),
        reverse=True,
    )

    selected: list[dict] = []
    seen_ids: set[str] = set()
    kui_counts: collections.Counter = collections.Counter()

    def _try_add(cand: dict) -> bool:
        sid = str(cand.get("sampleId", ""))
        if not sid or sid in seen_ids:
            return False
        kkey = _extract_kui_key(cand.get("page") or sid)
        if max_per_kui > 0 and kui_counts[kkey] >= max_per_kui:
            return False
        seen_ids.add(sid)
        kui_counts[kkey] += 1
        selected.append(cand)
        return True

    # Pass 1: Fill category quotas in priority order so rare failure classes (dynamics/tuplets/grace) are guaranteed
    for cat, q_max in cat_quotas.items():
        if len(selected) >= limit:
            break
        added = 0
        for cand in ordered:
            if len(selected) >= limit or added >= q_max:
                break
            if cat in (cand.get("categories") or []) and _try_add(cand):
                added += 1

    # Pass 2: Fill remaining slots by overall priorityScore respecting max_per_kui
    for cand in ordered:
        if len(selected) >= limit:
            break
        _try_add(cand)

    # Pass 3: If still under limit due to strict max_per_kui, relax cap to reach limit
    if len(selected) < limit:
        for cand in ordered:
            if len(selected) >= limit:
                break
            sid = str(cand.get("sampleId", ""))
            if sid and sid not in seen_ids:
                seen_ids.add(sid)
                selected.append(cand)

    # Final ordering: highest priority first (with dynamics/collapse_rescue right at the top for review)
    selected.sort(
        key=lambda c: (
            "dynamics" in (c.get("categories") or []),
            float(c.get("priorityScore", 0.0)),
            str(c.get("sampleId", "")),
        ),
        reverse=True,
    )
    return selected


def _measure_divisions_map(measures: list[ET.Element]) -> list[int]:
    """Return active `<divisions>` integer for each measure in a part."""
    cur = 1
    out: list[int] = []
    for m in measures:
        for a in m.findall("attributes"):
            d_txt = a.findtext("divisions")
            if d_txt:
                try:
                    cur = max(1, int(d_txt))
                except ValueError:
                    pass
        out.append(cur)
    return out


def _scale_measure_durations(measure: ET.Element, factor: int) -> None:
    """Multiply all note/backup/forward `<duration>` values in a measure by `factor`."""
    if factor == 1:
        return
    for el in measure:
        if el.tag in ("note", "backup", "forward"):
            dur_el = el.find("duration")
            if dur_el is not None and dur_el.text:
                try:
                    dur_el.text = str(int(dur_el.text) * factor)
                except ValueError:
                    pass


def _running_header_state(measures: list[ET.Element], up_to_idx: int) -> dict:
    """Track key/time/clef active before measure `up_to_idx` (0-based)."""
    state = {"fifths": "0", "beats": None, "beat_type": None, "sign": "G", "line": "2"}
    for m in measures[: up_to_idx + 1]:
        for a in m.findall("attributes"):
            if a.find("key/fifths") is not None:
                state["fifths"] = a.findtext("key/fifths") or state["fifths"]
            t = a.find("time")
            if t is not None and t.findtext("beats") and t.findtext("beat-type"):
                state["beats"] = t.findtext("beats")
                state["beat_type"] = t.findtext("beat-type")
            cl = a.find("clef")
            if cl is not None and cl.findtext("sign") and cl.findtext("line"):
                state["sign"] = cl.findtext("sign")
                state["line"] = cl.findtext("line")
    return state


def merge_bar_choices(
    v7_xml_path: str,
    stock_xml_path: str,
    bar_choices: dict[int | str, str],
    out_xml_path: str,
    default_teacher: str = "v7",
) -> dict:
    """
    Combine selected 1-based bars from `v7_xml_path` and `stock_xml_path` into a single
    LCM-division-normalized MusicXML file at `out_xml_path`.
    """
    v7_root = ET.parse(v7_xml_path).getroot()
    st_root = ET.parse(stock_xml_path).getroot()
    v7_part = v7_root.find("part")
    st_part = st_root.find("part")
    if v7_part is None or st_part is None:
        raise ValueError("Both MusicXML files must contain a <part> element")

    v7_measures = v7_part.findall("measure")
    st_measures = st_part.findall("measure")
    if len(v7_measures) != len(st_measures) or not v7_measures:
        raise ValueError(
            f"Per-bar merge requires identical non-empty measure counts (v7={len(v7_measures)}, stock={len(st_measures)})"
        )

    norm_choices = {int(k): str(v) for k, v in (bar_choices or {}).items()}
    v7_divs = _measure_divisions_map(v7_measures)
    st_divs = _measure_divisions_map(st_measures)

    used_divs: set[int] = set()
    chosen_pairs: list[tuple[str, int]] = []
    for idx in range(len(v7_measures)):
        bar_no = idx + 1
        src = norm_choices.get(bar_no, default_teacher)
        if src not in ("v7", "stock"):
            src = default_teacher
        chosen_pairs.append((src, idx))
        used_divs.add(v7_divs[idx] if src == "v7" else st_divs[idx])

    target_div = 1
    for d in used_divs:
        target_div = math.lcm(target_div, max(1, d))

    new_root = ET.Element("score-partwise", {"version": "4.0"})
    pl = ET.SubElement(new_root, "part-list")
    sp = ET.SubElement(pl, "score-part", {"id": "P1"})
    ET.SubElement(sp, "part-name").text = ""
    new_part = ET.SubElement(new_root, "part", {"id": "P1"})

    for bar_idx, (src, m_idx) in enumerate(chosen_pairs):
        src_measures = v7_measures if src == "v7" else st_measures
        src_div = v7_divs[m_idx] if src == "v7" else st_divs[m_idx]
        mc = copy.deepcopy(src_measures[m_idx])
        mc.set("number", str(bar_idx + 1))

        # Remove any existing <divisions> inside this measure; we put unified target_div on bar 1
        for a in list(mc.findall("attributes")):
            for d_el in list(a.findall("divisions")):
                a.remove(d_el)
            if len(a) == 0:
                mc.remove(a)

        _scale_measure_durations(mc, target_div // max(1, src_div))

        if bar_idx == 0:
            st0 = _running_header_state(src_measures, 0)
            attr = mc.find("attributes")
            if attr is None:
                attr = ET.Element("attributes")
                mc.insert(0, attr)
            d_el = ET.Element("divisions")
            d_el.text = str(target_div)
            attr.insert(0, d_el)
            if attr.find("key") is None:
                k_el = ET.Element("key")
                ET.SubElement(k_el, "fifths").text = str(st0["fifths"])
                attr.append(k_el)
            if attr.find("time") is None and st0["beats"] and st0["beat_type"]:
                t_el = ET.Element("time")
                ET.SubElement(t_el, "beats").text = str(st0["beats"])
                ET.SubElement(t_el, "beat-type").text = str(st0["beat_type"])
                attr.append(t_el)
            if attr.find("clef") is None:
                c_el = ET.Element("clef")
                ET.SubElement(c_el, "sign").text = str(st0["sign"])
                ET.SubElement(c_el, "line").text = str(st0["line"])
                attr.append(c_el)

        new_part.append(mc)

    os.makedirs(os.path.dirname(os.path.abspath(out_xml_path)), exist_ok=True)
    ET.ElementTree(new_root).write(out_xml_path, encoding="utf-8", xml_declaration=True)
    return extract_staff_features(new_root)


def export_al_verdicts_to_dataset(
    al_dir: str,
    dataset_dir: str,
    split_config_path: str | None = None,
) -> dict:
    """
    Export human-verified Active Learning staves from `al_dir/queue.json` into `dataset_dir/`.

    - Preserves all non-AL entries in `dataset_dir/manifest.jsonl` (including the locked test set).
    - Runs both title-level and MusicXML-bigram leak checks against locked test staves.
    - Supports single-teacher picks (`"v7"`, `"stock"`) and per-bar merges (`"mixed"`).
    """
    import sys

    if TRAIN_DIR not in sys.path:
        sys.path.insert(0, TRAIN_DIR)
    import dataset_split

    queue_path = os.path.join(al_dir, "queue.json")
    if not os.path.isfile(queue_path):
        return {"ok": False, "error": f"Active Learning queue not found: {queue_path}"}

    with open(queue_path, "r", encoding="utf-8") as f:
        queue = json.load(f)

    split_cfg = (
        dataset_split.load_split_config(split_config_path)
        if split_config_path
        else dataset_split.load_split_config()
    )
    test_ids = dataset_split.locked_test_piece_ids(split_cfg)

    img_out_dir = os.path.join(dataset_dir, "images")
    xml_out_dir = os.path.join(dataset_dir, "musicxml")
    os.makedirs(img_out_dir, exist_ok=True)
    os.makedirs(xml_out_dir, exist_ok=True)
    manifest_path = os.path.join(dataset_dir, "manifest.jsonl")

    # Preserve non-AL entries and collect locked test gold XMLs for bigram leak checking
    preserved: dict[str, dict] = {}
    locked_gold_xmls: list[str] = []
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = rec.get("sampleId")
                if not sid:
                    continue
                if rec.get("pieceId") in test_ids or dataset_split.title_matches_test_piece(
                    rec.get("title", ""), split_cfg
                ):
                    xp = os.path.join(dataset_dir, rec.get("musicxmlRelPath", ""))
                    if os.path.isfile(xp):
                        locked_gold_xmls.append(xp)
                if rec.get("source") != "active_learning_gold":
                    preserved[sid] = rec

    leak_detector = dataset_split.LeakDetector(locked_gold_xmls) if locked_gold_xmls else None

    exported = 0
    skipped_leak = 0
    errors: list[str] = []
    now_iso = datetime.now().isoformat(timespec="seconds")

    for it in queue.get("items", []):
        verdict = it.get("verdict", "")
        if verdict not in ("v7", "stock", "mixed"):
            continue
        sid = it["sampleId"]
        title = it.get("title", sid)
        if dataset_split.title_matches_test_piece(title, split_cfg, include_mining_excludes=True):
            skipped_leak += 1
            continue

        scan_src = os.path.join(al_dir, it["scanRelPath"])
        v7_src = os.path.join(al_dir, it["v7XmlRelPath"])
        st_src = os.path.join(al_dir, it["stockXmlRelPath"])
        if not (os.path.isfile(scan_src) and os.path.isfile(v7_src) and os.path.isfile(st_src)):
            errors.append(f"{sid}: missing source files")
            continue

        dst_img = os.path.join(img_out_dir, f"{sid}.png")
        dst_xml = os.path.join(xml_out_dir, f"{sid}.musicxml")
        tmp_xml = dst_xml + ".tmp"
        try:
            if verdict == "v7":
                shutil.copy2(v7_src, tmp_xml)
                model_src = "active_learning (v7)"
            elif verdict == "stock":
                shutil.copy2(st_src, tmp_xml)
                model_src = "active_learning (stock)"
            else:
                merge_bar_choices(v7_src, st_src, it.get("barChoices") or {}, tmp_xml)
                model_src = "active_learning (v7+stock)"

            if leak_detector is not None and leak_detector.check(tmp_xml) is not None:
                os.remove(tmp_xml)
                skipped_leak += 1
                continue

            os.replace(tmp_xml, dst_xml)
            shutil.copy2(scan_src, dst_img)
        except Exception as e:
            if os.path.exists(tmp_xml):
                os.remove(tmp_xml)
            errors.append(f"{sid}: {e}")
            continue

        kkey = _extract_kui_key(it.get("page") or sid)
        preserved[sid] = {
            "sampleId": sid,
            "pieceId": f"al_{kkey}",
            "title": title,
            "composer": it.get("composer", ""),
            "collection": it.get("collection", ""),
            "systemId": int(it.get("system", 1)),
            "page": it.get("page", ""),
            "source": "active_learning_gold",
            "categories": it.get("categories", []),
            "verdict": verdict,
            "imageRelPath": f"images/{sid}.png",
            "musicxmlRelPath": f"musicxml/{sid}.musicxml",
            "modelSource": model_src,
            "exportedAt": now_iso,
        }
        exported += 1

    tmp_manifest = manifest_path + ".tmp"
    with open(tmp_manifest, "w", encoding="utf-8") as f:
        for sid in sorted(preserved.keys()):
            f.write(json.dumps(preserved[sid], ensure_ascii=False) + "\n")
    os.replace(tmp_manifest, manifest_path)

    al_total = sum(1 for r in preserved.values() if r.get("source") == "active_learning_gold")
    return {
        "ok": True,
        "exportedActiveLearning": exported,
        "totalActiveLearningGold": al_total,
        "totalDatasetSamples": len(preserved),
        "skippedLeak": skipped_leak,
        "errors": errors,
        "manifestPath": manifest_path,
    }
