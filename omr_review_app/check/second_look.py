#!/usr/bin/env python3
"""
Second look at the bars of the check page (2026-12-22): Claude compared every bar with the scan after the user's marks.
`ERRORS` are bars whose notes, rests or lengths really differ from the print, by cause. Bars the user marked but that
only differ in engraving (stem direction, beams, spacing) are not errors. Judged from pictures, so single bars may be off.
Run: python3 omr_review_app/check/second_look.py
"""
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ERRORS = {
    "grace": "k0282_s02:3 k0309_s09:5 k1752_s07:1,2,3,5 k1752_s09:1,2 k2225_s01:2,4 k2276_s02:7 k2276_s07:4",
    "rest": "k0178_s07:1 k0229_s07:4 k0282_s03:4 k0309_s02:3 k0309_s09:1,2 k1752_s07:6 k2276_s02:1,2,5",
    "chord note or accidental": "k0004_s06:4 k0004_s10:1 k0178_s06:2 k0309_s02:1 k1214_s02:2 k1464_s08:5 k1464_s12:2 k3259_s06:5,6 k3259_s07:3",
    "smeared thick print": "k0079_s02:1,2,3,4 k0079_s05:1,2 k1580_s01:1,2,3",
    "triplet": "k0890_s01:1,3 k0890_s08:1,2,3,4 k1801_s08:3 k2263_s07:3 k2681_s01:4",
    "two staves joined on a torn page": "k2286_s07:1,2,3,4,5,6",
    "length of plain notes": "k0178_s06:1 k0229_s04:1 k0229_s07:3 k2276_s07:1,2",
    "handwriting": "k2225_s01:1,3 k2225_s08:3,4",
    "page cut off at the edge": "k0079_s02:5 k0079_s05:5",
}


def errors() -> dict[tuple[str, int], str]:
    out = {}
    for cause, text in ERRORS.items():
        for part in text.split():
            sid, bars = part.split(":")
            for b in bars.split(","):
                assert (sid, int(b)) not in out, (sid, b)
                out[sid, int(b)] = cause
    return out


if __name__ == "__main__":
    q = json.load(open(os.path.join(HERE, "queue.json"), encoding="utf-8"))
    marks = json.load(open(os.path.join(HERE, "marks.json"), encoding="utf-8"))
    err, bars = errors(), {(x["id"], i + 1): x["role"] for x in q for i in range(len(x["bars"]))}
    assert set(err) <= set(bars)
    user = {(s, int(i) + 1) for s, m in marks.items() for i in m["wrong"]}
    print("bars", len(bars), "| marked by the user", len(user), "| real errors", len(err))
    print("marked and real", len(user & set(err)), "| marked, only drawn differently", len(user - set(err)), "| real but not marked", len(set(err) - user))
    for c, n in Counter(err.values()).most_common():
        print(f"  {n:3d}  {100 * n / len(err):3.0f}%  {c}")
    print({r: (sum(1 for b in bars if bars[b] == r), sum(1 for b in err if bars[b] == r)) for r in ("exam", "train")})
