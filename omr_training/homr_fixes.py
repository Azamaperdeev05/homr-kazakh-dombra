#!/usr/bin/env python3
"""
Fixes for homr 1.0.0 that need no training (installed by run_homr_custom.py).

Tuplets, part 1: homr removes the tuplets of every bar that is shorter than the typical bar of the page, because its
model used to invent them. Kuis change meter all the time, so every 2/4 bar on a 3/4 page lost its triplets even
though the model had read them. Here a bar keeps its tuplets when they make it fill its own time signature.
Tuplets, part 2: a triplet the model did miss makes its bar too long. If reading groups of three equal notes as
triplets makes the bar fit exactly, and there is one best way to do it, the bar is corrected. This is only done in
x/4 meters on pages where the model did read triplets: elsewhere a long bar is more likely a missed meter change.

Meter: one smudged digit (3/4 for 2/4) puts every following bar out of step. When the bars after a time signature
agree on another length, the time signature is corrected instead.

Systems: a solo dombra page has single staves, but homr joins two of them into a piano staff now and then, which
mixes two lines of music. Staves are separated unless most of the page really is in systems (voice and dombra).

Second reader: a staff with a bar that does not fill its meter is read again by another model. A bar is replaced only
when the other reading has the same key and meter and does fill it. Staves whose bars all fit are not read twice.
"""

from __future__ import annotations

import copy
import json
import re
from fractions import Fraction

MIN_TRIPLETS_ON_PAGE = 2
_METER = re.compile(r"timeSignature(\d+)/(\d+)$")


def keep_tuplets(with_tuplets: Fraction, without: Fraction, meter: Fraction | None, typical: Fraction) -> bool:
    """Whether a bar keeps its tuplets, given its length read both ways (in whole notes)."""
    if with_tuplets == without:
        return True
    if meter:
        if with_tuplets == meter:
            return True
        if without == meter:
            return False
        return abs(with_tuplets - meter) <= abs(without - meter)
    return with_tuplets >= typical  # homr's own rule when no time signature is known


def missed_triplets(slots: list[tuple[Fraction, bool]], meter: Fraction) -> tuple[int, ...] | None:
    """
    Starts of the triplets that make a too long bar fill `meter` exactly. `slots` are (length in whole notes, may be
    part of a triplet) for every onset. None when no reading fits or when two readings are equally good.
    """
    found: list[tuple[int, ...]] = []

    def walk(i: int, t: Fraction, picked: tuple[int, ...], rest: Fraction) -> None:
        if len(found) > 40 or t + rest * Fraction(2, 3) > meter or t + rest < meter:
            return
        if i == len(slots):
            if t == meter:
                found.append(picked)
            return
        d = slots[i][0]
        group = slots[i:i + 3]
        if (len(group) == 3 and d in (Fraction(1, 8), Fraction(1, 16)) and all(g == (d, True) for g in group)
                and t % (2 * d) == 0):  # an eighth triplet starts on a beat, a 16th triplet on half a beat
            walk(i + 3, t + 2 * d, (*picked, i), rest - 3 * d)
        walk(i + 1, t + d, picked, rest - d)

    walk(0, Fraction(0), (), sum((d for d, _ in slots), Fraction(0)))

    def off_beat(picked: tuple[int, ...]) -> int:
        t, off, i = Fraction(0), 0, 0
        while i < len(slots):
            d = slots[i][0]
            if i in picked:
                t, i = t + 2 * d, i + 3
                continue
            off += d >= Fraction(1, 8) and t % d != 0
            t, i = t + d, i + 1
        return off

    ranked = sorted((off_beat(p), p) for p in found)
    if not ranked or (len(ranked) > 1 and ranked[0][0] == ranked[1][0]):
        return None  # leave the bar for a human
    return ranked[0][1]


def _repair_long_bar(measure: list, meter: Fraction, length: Fraction) -> list:
    """`measure` is a list of chords (lists of homr symbols); returns it with missed triplets read as triplets."""
    onsets = [i for i, chord in enumerate(measure) if any(s.rhythm.startswith(("note_", "rest_")) for s in chord)]
    if length <= meter or any(s.rhythm.endswith("m") for i in onsets for s in measure[i]):
        return measure
    slots = []
    for i in onsets:
        sounding = [s for s in measure[i] if s.rhythm.startswith(("note_", "rest_"))]
        lengths = [s.get_duration().fraction for s in sounding if s.get_duration().fraction > 0]
        if not lengths:  # grace notes take no time
            slots.append((Fraction(0), False))
            continue
        slots.append((min(lengths), all(re.fullmatch(r"(note|rest)_(8|16)", s.rhythm) for s in sounding) and len(set(lengths)) == 1))
    timed = [(i, s) for i, s in zip(onsets, slots) if s[0] > 0]
    picked = missed_triplets([s for _, s in timed], meter)
    if not picked:
        return measure
    change = {timed[p + k][0] for p in picked for k in range(3)}
    for i in change:
        for s in measure[i]:
            m = re.fullmatch(r"(note|rest)_(8|16)", s.rhythm)
            if m:
                s.rhythm = f"{m[1]}_{int(m[2]) * 3 // 2}"
                s._duration = None
    return measure


def corrected_meter(meter: tuple[int, int] | None, denominator: int, lengths: list[Fraction], seen: dict[Fraction, int]) -> tuple[int, int] | None:
    """
    Another reading of a time signature, or None to keep it. `meter` is None when only the lower digit was read,
    `lengths` are the bars that follow (up to the next time signature), `seen` counts the meters read on the page.
    """
    lengths = [x for x in lengths if x > 0]
    if not lengths:
        return None
    common = max(set(lengths), key=lengths.count)
    share = lengths.count(common) / len(lengths)
    if meter and Fraction(*meter) in lengths and lengths.count(Fraction(*meter)) >= 0.2 * len(lengths):
        return None  # some bars do fit what was read
    if meter and common == Fraction(*meter):
        return None
    beats = common * denominator
    if beats.denominator != 1 or not 2 <= beats <= 12:
        return None
    # A short run proves less: notes get lost more often than they are invented, so only a longer bar counts there.
    longer = meter is not None and common > Fraction(*meter)
    trusted = (len(lengths) >= 4 and share >= 0.7) or (share == 1 and longer and seen.get(common, 0) >= 2) or (meter is None and share >= 0.7)
    return (int(beats), denominator) if trusted else None


def separate_systems(sizes: list[int]) -> bool:
    """Whether the systems of a page (number of staves in each) should be taken apart into single staves."""
    return sum(n > 1 for n in sizes) < 0.6 * len(sizes)


def install_single_staves() -> None:
    import homr.main as homr_main
    from homr.model import MultiStaff

    repair = homr_main.repair_systems  # the last step that may join staves

    def repairing(debug, systems, *args, **kwargs):
        systems = repair(debug, systems, *args, **kwargs)
        # a piano staff is one Staff object with ten lines
        sizes = [sum(2 if staff.is_grandstaff else 1 for staff in s.staffs) for s in systems]
        if max(sizes, default=1) == 1 or not separate_systems(sizes):
            return systems
        print(f"[homr-custom] staves were joined by mistake {sizes}: reading them one by one", flush=True)
        single = []
        for staff in (staff for s in systems for staff in s.staffs):
            single.extend((staff.split() if staff.is_grandstaff else None) or [staff])
        for staff in single:
            staff.is_grandstaff = len(staff.grid[0].y) > 5
        return [MultiStaff([staff], []) for staff in sorted(single, key=lambda staff: staff.min_y)]

    homr_main.repair_systems = repairing


def install_meter_tuplets() -> None:
    import homr.transformer.vocabulary as voc

    def _correct_meters(measures: list, voc) -> None:
        runs: list[list] = []  # [time signature symbol, meter or None, denominator, lengths]
        for measure in measures:
            for chord in measure:
                for symbol in chord:
                    m = re.match(r"timeSignature(\d*)/(\d+)$", symbol.rhythm)
                    if m and int(m[2]):
                        runs.append([symbol, (int(m[1]), int(m[2])) if m[1] else None, int(m[2]), []])
            if runs:
                runs[-1][3].append(voc._get_duration_of_measure(measure))
        seen: dict[Fraction, int] = {}
        for _, meter, _, _ in runs:
            if meter:
                seen[Fraction(*meter)] = seen.get(Fraction(*meter), 0) + 1
        for symbol, meter, denominator, lengths in runs:
            new = corrected_meter(meter, denominator, lengths, seen)
            if new and new != meter:
                print(f"[homr-custom] time signature {symbol.rhythm[13:]} corrected to {new[0]}/{new[1]}", flush=True)
                symbol.rhythm = f"timeSignature{new[0]}/{new[1]}"

    def fix(chords):
        measures = voc._group_into_measures(chords)
        typical = voc._get_typical_duration_of_measures(measures)
        _correct_meters(measures, voc)
        meter, denominator, out = None, 0, []
        shown = sum(any(re.match(r"note_(12|24)$", s.rhythm) for s in chord) for chord in chords) // 3
        for measure in measures:
            for chord in measure:
                for symbol in chord:
                    m = _METER.match(symbol.rhythm)
                    if symbol.rhythm.startswith("timeSignature/"):  # the upper digit could not be read
                        meter = None
                    if m and int(m[2]):
                        meter, denominator = Fraction(int(m[1]), int(m[2])), int(m[2])
            plain = voc._remove_tuplets(measure)
            keep = keep_tuplets(voc._get_duration_of_measure(measure), voc._get_duration_of_measure(plain), meter, typical)
            chosen = measure if keep else plain
            if meter and denominator == 4 and shown >= MIN_TRIPLETS_ON_PAGE:
                chosen = _repair_long_bar(chosen, meter, voc._get_duration_of_measure(chosen))
            out.append(chosen)
        return voc._flatten_measures(out)

    voc._fix_over_eager_tuplets = fix


BAR_ENDS = ("barline", "repeat")
SIGNS = ("clef", "keySignature", "timeSignature", "newline")


def bar_length(chords: list[list[tuple[str, Fraction]]]) -> Fraction:
    """
    Length of a bar as homr's MusicXML writer plays it: a chord starts when the earliest note that still sounds ends.
    `chords` are lists of (anything, duration in whole notes).
    """
    clock, longest, sounding = Fraction(0), Fraction(0), []
    for chord in chords:
        ends = [clock + d for _, d in chord if d > 0]
        if not ends:
            continue
        longest = max(longest, *ends)
        sounding = [e for e in sounding if e > clock] + ends
        clock = min(e for e in sounding if e > clock)
        sounding = [e for e in sounding if e > clock]
    return longest


def pair_bars(a: list[dict[str, int]], b: list[dict[str, int]]) -> list[tuple[int, int]]:
    """Which bar of reading `b` is which bar of `a`, by the pitches they share (dynamic programming)."""

    def like(x: dict[str, int], y: dict[str, int]) -> float:
        size = sum(x.values()) + sum(y.values())
        return (2 * sum(min(n, y.get(k, 0)) for k, n in x.items()) / size if size else 0.5) - 0.15

    best = [[0.0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            best[i][j] = max(best[i - 1][j - 1] + like(a[i - 1], b[j - 1]), best[i - 1][j], best[i][j - 1])
    pairs, i, j = [], len(a), len(b)
    while i and j:
        if abs(best[i][j] - best[i - 1][j - 1] - like(a[i - 1], b[j - 1])) < 1e-9:
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif best[i][j] == best[i - 1][j]:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def _staves(symbols: list) -> list[list]:
    """The symbols of one voice, one list per printed line (without the newline symbols)."""
    out: list[list] = [[]]
    for s in symbols:
        if s.rhythm == "newline":
            out.append([])
        else:
            out[-1].append(s)
    return out if out[-1] else out[:-1]


def _bars(staff: list, state: dict, voc) -> list[dict]:
    """Bars of one line with the key and meter that hold in them. `state` carries both from line to line."""
    out = []
    for measure in voc._group_into_measures(voc._group_into_chords(staff)):
        sounding, pitches = [], {}
        for chord in measure:
            for s in chord:
                m = re.match(r"timeSignature(\d*)/(\d+)$", s.rhythm)
                if m:
                    state["meter"] = Fraction(int(m[1]), int(m[2])) if m[1] and int(m[2]) else None
                elif s.rhythm.startswith("keySignature"):
                    state["key"] = s.rhythm
                elif s.rhythm.startswith("note"):
                    pitches[s.pitch] = pitches.get(s.pitch, 0) + 1
            notes = [s for s in chord if s.rhythm.startswith(("note", "rest"))]
            if notes and not any(s.rhythm.endswith("m") for s in notes):
                sounding.append([(s.position, s.get_duration().fraction) for s in notes])
        length = bar_length(sounding)
        out.append({"chords": measure, "pitches": pitches, "key": state["key"], "meter": state["meter"], "length": length,
                    "fits": state["meter"] is not None and length == state["meter"], "music": bool(sounding)})
    return out


def _with_music_of(bar: dict, other: dict) -> list[list]:
    """The other bar's notes between the clef, key, meter and bar line of this one."""
    def kind(chord: list) -> str:
        r = chord[0].rhythm
        return "end" if any(k in r for k in BAR_ENDS) else "sign" if r.startswith(SIGNS) else "music"

    return ([c for c in bar["chords"] if kind(c) == "sign"] + [c for c in other["chords"] if kind(c) == "music"]
            + [c for c in bar["chords"] if kind(c) == "end"])


def _pitch_overlap(a: dict[str, int], b: dict[str, int]) -> float:
    """Dice similarity over pitch multisets so bar takeover only repairs rhythm on the same melody."""
    total = sum(a.values()) + sum(b.values())
    if total == 0:
        return 0.0
    return 2.0 * sum(min(n, b.get(k, 0)) for k, n in a.items()) / total


def merge_voice(main: list, second: list, voc, min_pitch_overlap: float = 0.0) -> tuple[list, int]:
    """Take over bars of the second reading where only that one fills the meter. Returns symbols and number of bars."""
    a, b = _staves(main), _staves(second)
    if len(a) != len(b):
        return main, 0
    state_a, state_b = {"key": None, "meter": None}, {"key": None, "meter": None}
    out, replaced = [], 0
    for x, y in zip(a, b):
        bars, others = _bars(x, state_a, voc), _bars(y, state_b, voc)
        pair = dict(pair_bars([q["pitches"] for q in bars], [q["pitches"] for q in others]))
        chords = []
        for i, bar in enumerate(bars):
            other = others[pair[i]] if i in pair else None
            if (other and bar["music"] and not bar["fits"] and other["fits"] and other["pitches"]
                    and (bar["key"], bar["meter"]) == (other["key"], other["meter"])
                    and _pitch_overlap(bar["pitches"], other["pitches"]) >= min_pitch_overlap):
                chords += _with_music_of(bar, other)
                replaced += 1
            else:
                chords += bar["chords"]
        out += [*voc._flatten_chords(chords), voc.EncodedSymbol("newline")]
    return out, replaced


def make_staff_tta_view(staff_image, mode: str):
    """
    Create a targeted visual view of an already-dewarped staff crop for zero-exposure-bias
    Bar-Level Test-Time Augmentation:
      - 'faded_heal': gentle CLAHE contrast boost + subtle vertical stroke darkening (faded scans)
      - 'crisp_debold': slight ink thinning + 0.96x vertical scale shift (dense Soviet beams / patch shift)
    """
    import cv2
    import numpy as np

    is_color = staff_image.ndim == 3
    gray = cv2.cvtColor(staff_image, cv2.COLOR_BGR2GRAY) if is_color else staff_image.copy()
    h, w = gray.shape[:2]

    if mode == "faded_heal":
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 4))
        out = clahe.apply(gray)
        # Mild vertical darkening connects broken/dotted noteheads & stems without merging beams
        out = cv2.erode(out, np.ones((2, 1), np.uint8), iterations=1)
        out = cv2.addWeighted(gray, 0.35, out, 0.65, 0)
    elif mode == "crisp_debold":
        # Light ink thinning separates fused heavy Soviet double-beams + shifts Swin patch grid cleanly
        thinned = cv2.dilate(gray, np.ones((2, 2), np.uint8), iterations=1)
        blended = cv2.addWeighted(gray, 0.45, thinned, 0.55, 0)
        nh = max(16, int(round(h * 0.95)))
        scaled = cv2.resize(blended, (w, nh), interpolation=cv2.INTER_AREA)
        out = np.full((h, w), 255, dtype=np.uint8)
        top = (h - nh) // 2
        out[top : top + nh, :] = scaled
    else:
        raise ValueError(f"Unknown Staff-TTA mode: {mode}")

    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR) if is_color else out


def install_second_reader(
    weights: dict[str, str] | None,
    logs: list[list],
    staff_tta: bool = False,
    tta_modes: tuple[str, ...] = ("faded_heal", "crisp_debold"),
) -> None:
    """
    Bar-level doubtful-staff repair:
      1. Optional Bar-Level Multi-View Staff TTA (`staff_tta=True`): re-reads ONLY staves with a
         broken-meter bar using `mula` itself under targeted visual views (`faded_heal`, `crisp_debold`),
         taking over broken bars whose alternate reading fills the exact meter (>= 0.50 pitch overlap).
      2. Optional Second Reader (`weights` or `"stock"`): re-reads any remaining doubtful staves with
         the upstream model, taking over remaining broken bars that fill the exact meter.
    All passes share one clean hook on `homr_main.parse_staffs` (no nested monkey-patch conflicts).
    """
    import homr.main as homr_main
    import homr.staff_parsing as sp
    import homr.staff_parsing_tromr as tromr
    import homr.transformer.vocabulary as voc
    from homr.transformer.configs import Config
    from homr.transformer.staff2score import Staff2Score

    parse, read, tromr_fn = homr_main.parse_staffs, sp.parse_staff_image, sp.parse_staff_tromr
    reader: list[Staff2Score] = []

    def other_model(config: Config) -> Staff2Score:
        if not reader:
            other = Config()
            other.use_gpu_inference, other.use_coreml_encoder = config.use_gpu_inference, config.use_coreml_encoder
            for name, path in (weights or other.filepaths.original).items():
                setattr(other.filepaths, name, path)
            if weights and "_fp16" not in other.filepaths.encoder_path_fp16 + other.filepaths.decoder_path_fp16:
                other.use_gpu_inference = other.use_coreml_encoder = False
            if weights is None:
                kept, homr_main.default_config = homr_main.default_config, other
                try:
                    homr_main.download_weights(False, config.use_gpu_inference, config.use_coreml_encoder)
                finally:
                    homr_main.default_config = kept
            reader.append(Staff2Score(other))
        return reader[0]

    def _doubtful_indices(voices: list, first: dict[int, list]) -> set[int]:
        doubtful = []
        for voice in voices:
            state = {"key": None, "meter": None}
            for staff in _staves(voice):
                doubtful.append(any(b["music"] and b["meter"] and not b["fits"] for b in _bars(staff, state, voc)))
        if not any(doubtful):
            return set()
        read_before = [i for i in sorted(first) if first[i]]
        return {i for i, d in zip(read_before, doubtful) if d} if len(read_before) == len(doubtful) else set(first)

    def parsing(debug, staffs, image, *args, **kwargs):
        config = kwargs.get("config") or args[0]
        first: dict[int, list] = {}

        def remember(debug_, index, *a, **k):
            result = read(debug_, index, *a, **k)
            first[index] = copy.deepcopy(result)
            return result

        sp.parse_staff_image = remember
        try:
            voices = parse(debug, staffs, image, *args, **kwargs)
        finally:
            sp.parse_staff_image = read

        # Stage A: Bar-Level Multi-View Staff TTA with the primary model itself
        if staff_tta:
            tta_rereads, tta_replaced = 0, 0
            for mode in tta_modes:
                again = _doubtful_indices(voices, first)
                if not again:
                    break
                tta_rereads += len(again)
                lengths = [len(log) for log in logs]

                def tta_tromr(staff_image, staff, config, _mode=mode):
                    return tromr_fn(staff_image=make_staff_tta_view(staff_image, _mode), staff=staff, config=config)

                def tta_read(debug_, index, *a, **k):
                    return read(debug_, index, *a, **k) if index in again else copy.deepcopy(first[index])

                sp.parse_staff_image, sp.parse_staff_tromr = tta_read, tta_tromr
                try:
                    others = parse(debug, staffs, image, *args, **kwargs)
                finally:
                    sp.parse_staff_image, sp.parse_staff_tromr = read, tromr_fn
                    for log, n in zip(logs, lengths):
                        del log[n:]
                if len(others) == len(voices):
                    merged = [merge_voice(x, y, voc, min_pitch_overlap=0.50) for x, y in zip(voices, others)]
                    voices = [v for v, _ in merged]
                    tta_replaced += sum(n for _, n in merged)
            if tta_rereads:
                print(f"[homr-custom] staff-tta ({','.join(tta_modes)}): {tta_rereads} doubtful staff views read, {tta_replaced} bars repaired", flush=True)

        # Stage B: Second reader model on any remaining broken bars (when enabled)
        if weights != "__DISABLED__":
            again = _doubtful_indices(voices, first)
            if again:
                lengths = [len(log) for log in logs]

                def second_time(debug_, index, *a, **k):
                    return read(debug_, index, *a, **k) if index in again else copy.deepcopy(first[index])

                kept = tromr.inference
                sp.parse_staff_image, tromr.inference = second_time, other_model(config)
                try:
                    others = parse(debug, staffs, image, *args, **kwargs)
                finally:
                    sp.parse_staff_image, tromr.inference = read, kept
                    for log, n in zip(logs, lengths):
                        del log[n:]
                if len(others) == len(voices):
                    merged = [merge_voice(x, y, voc, min_pitch_overlap=0.50) for x, y in zip(voices, others)]
                    print(f"[homr-custom] second reader: {len(again)} of {len(first)} staves read again, {sum(n for _, n in merged)} bars taken over", flush=True)
                    voices = [v for v, _ in merged]

        return voices

    homr_main.parse_staffs = parsing


def install_token_dump(log: list[dict]) -> None:
    """Record what the model read before homr cleans it up, so later fixes can be tried without a GPU."""
    import homr.main as homr_main
    import homr.staff_parsing as sp

    clean = sp._clean_up_voice

    def recording(symbols):
        log.append({"image": current[0], "symbols": [
            [s.rhythm, s.pitch, s.lift, s.articulation, s.slur, s.position, s.image_coordinates] for s in symbols
        ]})
        return clean(symbols)

    current = [""]
    process = homr_main.process_image

    def tracking(image_path, *args, **kwargs):
        current[0] = image_path
        return process(image_path, *args, **kwargs)

    sp._clean_up_voice = recording
    homr_main.process_image = tracking


def save_tokens(log: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(log, f, default=lambda x: float(x))


def install_staff_repair(heal: bool = False) -> None:
    """Replace broken staves and add missed ones after homr's own staff detection (see staff_finder.py)."""
    import homr.main as homr_main
    import numpy as np
    from homr.model import Staff, StaffPoint

    import staff_finder as sf

    load, detect = homr_main.load_and_preprocess_predictions, homr_main.detect_staff
    page = {}

    def loading(*args, **kwargs):
        out = load(*args, **kwargs)
        page["gray"] = out[0].preprocessed
        return out

    def as_staff(found: sf.FoundStaff, width: int) -> Staff:
        points = []
        for x in np.arange(max(0, found.x0), min(width - 1, found.x1), 10.0):
            top = float(found.top(x))
            angle = float(np.degrees(np.arctan(np.polyval(np.polyder(found.fit), x))))
            points.append(StaffPoint(float(x), [top + k * found.unit for k in range(5)], angle))
        return Staff(points)

    def detecting(*args, **kwargs):
        staffs = list(detect(*args, **kwargs))
        gray = page.get("gray")
        if gray is None:
            return staffs
        gray = gray if gray.ndim == 2 else gray[..., :3].mean(-1).astype(np.uint8)
        mid = gray.shape[1] / 2
        rows = [(s.min_x, s.max_x, float(min(s.grid, key=lambda p: abs(p.x - mid)).y[0]), float(s.average_unit_size)) for s in staffs]
        plan = sf.repair_staves(gray, rows)
        added = sum(not isinstance(r, int) for r in plan)
        if added:
            print(f"[homr-custom] staff repair: homr found {len(staffs)}, now {len(plan)} ({added} ours)", flush=True)
        result = [staffs[r] if isinstance(r, int) else as_staff(r, gray.shape[1]) for r in plan]
        if heal and page["gray"].ndim == 2:  # the transformer reads this very array
            kept = [sf.heal_lines(page["gray"], np.array([p.x for p in s.grid]), np.array([p.y for p in s.grid]), float(s.average_unit_size))
                    for s in result if len(s.grid[0].y) == 5]
            print("[homr-custom] printed share of staff lines: " + " ".join(f"{k:.2f}" for k in kept), flush=True)
        return result

    autocrop = homr_main.autocrop_with_offset
    homr_main.autocrop_with_offset = lambda image, *a, **k: autocrop(sf.cut_neighbour_page(image), *a, **k)
    homr_main.load_and_preprocess_predictions = loading
    homr_main.detect_staff = detecting
