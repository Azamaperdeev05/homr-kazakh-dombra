#!/usr/bin/env python3
"""
World-standard Optical Music Recognition (OMR) evaluation metrics for MusicXML scores:
  1. OMR-NED (musicdiff — Greg Chapman / ISMIR 2025 standard):
       - Default (all notation symbols: notes, rests, pitches, durations, beams, accidentals, clefs, signatures)
       - NotesAndRests (isolated musical content without engraving beams/slurs)
  2. SER (Symbol Error Rate — Levenshtein edit distance on linearized musical events)
  3. MV2H-style Note-Level F1 (exact Measure + Onset + Pitch + Duration match, plus Pitch-only F1)
  4. Dombra Structural Audit (spurious Bass F4 / Alto C3 clefs, spurious 2-staff splits, rests, chords)
"""

from __future__ import annotations

import json
import os
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from typing import Any


def _ensure_converter21() -> None:
    import converter21

    if not getattr(_ensure_converter21, "_registered", False):
        converter21.register()
        _ensure_converter21._registered = True


def _levenshtein(seq1: list[Any], seq2: list[Any]) -> int:
    try:
        import editdistance

        return int(editdistance.eval(seq1, seq2))
    except ImportError:
        m, n = len(seq1), len(seq2)
        if m == 0:
            return n
        if n == 0:
            return m
        prev = list(range(n + 1))
        for i in range(1, m + 1):
            curr = [i] + [0] * n
            a = seq1[i - 1]
            for j in range(1, n + 1):
                cost = 0 if a == seq2[j - 1] else 1
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            prev = curr
        return prev[n]


def audit_musicxml_structure(xml_path_or_text: str) -> dict[str, Any]:
    """Audit structural properties & known OMR hallucination patterns on a MusicXML score."""
    if os.path.isfile(xml_path_or_text):
        root = ET.parse(xml_path_or_text).getroot()
    else:
        root = ET.fromstring(xml_path_or_text)

    measures = root.findall(".//measure")
    clefs = Counter()
    times: list[str] = []
    keys: list[str] = []
    notes = 0
    chords = 0
    rests = 0
    multi_staff_tags = 0

    for m in measures:
        for st in m.findall(".//staves"):
            if st.text and int(st.text) > 1:
                multi_staff_tags += 1
        for cl in m.findall(".//clef"):
            clefs[f"{cl.findtext('sign')}{cl.findtext('line')}"] += 1
        for t in m.findall(".//time"):
            b = t.findtext("beats")
            bt = t.findtext("beat-type")
            if b and bt:
                times.append(f"{b}/{bt}")
        for k in m.findall(".//key/fifths"):
            if k.text is not None:
                keys.append(k.text)
        for n in m.findall("note"):
            if n.find("rest") is not None:
                rests += 1
            else:
                notes += 1
                if n.find("chord") is not None:
                    chords += 1

    spurious_clefs = sum(cnt for k, cnt in clefs.items() if k != "G2")
    return {
        "measures": len(measures),
        "clefs": dict(clefs),
        "spuriousClefs": spurious_clefs,
        "spuriousF4": clefs.get("F4", 0),
        "spuriousC3": clefs.get("C3", 0),
        "multiStaffTags": multi_staff_tags,
        "timeSignatures": len(times),
        "keySignatures": len(keys),
        "notes": notes,
        "chords": chords,
        "rests": rests,
    }


def _extract_tokens_and_notes(xml_path: str) -> tuple[list[str], Counter, Counter, Counter]:
    import music21

    score = music21.converter.parse(xml_path)
    tokens: list[str] = []
    note_full = Counter()
    note_pitch = Counter()
    note_rhythm = Counter()

    p0 = score.parts[0] if score.parts else score
    for m_idx, m in enumerate(p0.getElementsByClass("Measure"), 1):
        tokens.append("BAR")
        for cl in m.getElementsByClass("Clef"):
            tokens.append(f"CLEF:{cl.sign}{getattr(cl, 'line', '')}")
        for ks in m.getElementsByClass("KeySignature"):
            tokens.append(f"KEY:{ks.sharps}")
        for ts in m.getElementsByClass("TimeSignature"):
            tokens.append(f"TIME:{ts.ratioString}")

        elems = sorted(
            list(m.flatten().notesAndRests),
            key=lambda e: (round(float(e.offset), 3), 0 if e.isRest else 1),
        )
        for el in elems:
            off = round(float(el.offset) * 4) / 4.0  # 16th-note quantization grid
            dur = round(float(el.duration.quarterLength), 3)
            if el.isRest:
                tokens.append(f"REST:{dur}")
            elif el.isChord:
                mids = sorted(int(p.midi) for p in el.pitches)
                tokens.append(f"CHORD:{','.join(map(str, mids))}:{dur}")
                for mid in mids:
                    note_full[(m_idx, off, mid, dur)] += 1
                    note_pitch[(m_idx, mid)] += 1
                    note_rhythm[(m_idx, off, dur)] += 1
            else:
                mid = int(el.pitch.midi)
                tokens.append(f"NOTE:{mid}:{dur}")
                note_full[(m_idx, off, mid, dur)] += 1
                note_pitch[(m_idx, mid)] += 1
                note_rhythm[(m_idx, off, dur)] += 1

    return tokens, note_full, note_pitch, note_rhythm


def _counter_f1(gt: Counter, pred: Counter) -> dict[str, float]:
    tp = sum((gt & pred).values())
    n_gt = sum(gt.values())
    n_pred = sum(pred.values())
    prec = tp / n_pred if n_pred > 0 else 0.0
    rec = tp / n_gt if n_gt > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1": round(f1 * 100, 2),
        "tp": int(tp),
        "gtCount": int(n_gt),
        "predCount": int(n_pred),
    }


def compute_musicdiff_metrics(gt_path: str, pred_path: str) -> dict[str, Any]:
    """Compute official musicdiff OMR-NED (Default + NotesAndRests)."""
    _ensure_converter21()
    import music21
    from musicdiff.annotation import AnnScore
    from musicdiff.comparison import Comparison
    from musicdiff.detaillevel import DetailLevel

    gt_score = music21.converter.parse(gt_path)
    pred_score = music21.converter.parse(pred_path)

    def _run_level(dl: int) -> dict[str, Any]:
        ann_gt = AnnScore(gt_score, detail=dl)
        ann_pred = AnnScore(pred_score, detail=dl)
        _, ed = Comparison.annotated_scores_diff(ann_pred, ann_gt)
        syntax_fixes = getattr(ann_pred, "num_syntax_errors_fixed", 0)
        gt_syms = ann_gt.notation_size()
        pred_syms = ann_pred.notation_size()
        denom = gt_syms + pred_syms
        ned = ((ed + syntax_fixes) / denom * 100.0) if denom > 0 else 0.0
        return {
            "omrNedPct": round(ned, 2),
            "editDistance": int(ed),
            "syntaxFixes": int(syntax_fixes),
            "gtSymbols": int(gt_syms),
            "predSymbols": int(pred_syms),
        }

    return {
        "default": _run_level(DetailLevel.Default),
        "notesAndRests": _run_level(DetailLevel.NotesAndRests),
    }


def evaluate_musicxml_pair(gt_xml: str, pred_xml: str) -> dict[str, Any]:
    """Full world-standard OMR evaluation between ground-truth and predicted MusicXML."""
    res: dict[str, Any] = {
        "gtAudit": audit_musicxml_structure(gt_xml),
        "predAudit": audit_musicxml_structure(pred_xml),
    }
    try:
        res["musicdiff"] = compute_musicdiff_metrics(gt_xml, pred_xml)
    except Exception as e:
        res["musicdiffError"] = str(e)

    gt_toks, gt_full, gt_pitch, gt_rhythm = _extract_tokens_and_notes(gt_xml)
    pr_toks, pr_full, pr_pitch, pr_rhythm = _extract_tokens_and_notes(pred_xml)

    dist = _levenshtein(gt_toks, pr_toks)
    ser = (dist / max(1, len(gt_toks))) * 100.0
    ned_sym = (dist / max(1, len(gt_toks) + len(pr_toks))) * 100.0

    res["ser"] = {
        "serPct": round(ser, 2),
        "symNedPct": round(ned_sym, 2),
        "editDistance": int(dist),
        "gtTokens": len(gt_toks),
        "predTokens": len(pr_toks),
    }
    res["noteF1"] = {
        "exactPitchRhythm": _counter_f1(gt_full, pr_full),
        "pitchInMeasure": _counter_f1(gt_pitch, pr_pitch),
        "rhythmInMeasure": _counter_f1(gt_rhythm, pr_rhythm),
    }
    return res


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate predicted MusicXML against ground truth")
    parser.add_argument("gt", help="Ground-truth MusicXML path")
    parser.add_argument("pred", help="Predicted MusicXML path")
    args = parser.parse_args()
    out = evaluate_musicxml_pair(args.gt, args.pred)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
