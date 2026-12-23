#!/usr/bin/env python3
"""
Two models read a page; a bar of the main one is replaced only when it does not fill its meter and the other one's does.
Measured offline on saved readings (nothing is trained or read here). Run: python3 two_readers.py MAIN SECOND [...]
"""
import glob
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "omr_review_app", "check")]
import exam  # noqa: E402
import score_kuis as sk  # noqa: E402


def merge(main: list[dict], second: list[dict]) -> tuple[list[dict], int]:
    pair, out, n = {a: b for a, b in sk.align(main, second) if a is not None}, [], 0
    for i, bar in enumerate(main):
        other = second[pair[i]] if pair.get(i) is not None else None
        if other and other["notes"] and bar["meter"] == other["meter"] and other["fits"] and not (bar["fits"] and bar["notes"]):
            out.append(other)
            n += 1
        else:
            out.append(bar)
    return out, n


def main() -> None:
    a, b = sys.argv[1:3]
    read = sk.read_bars
    pages = sorted({os.path.basename(p) for p in glob.glob(f"pred/{a}/real_*.musicxml")} & {os.path.basename(p) for p in glob.glob(f"pred/{b}/real_*.musicxml")})
    if pages:
        changed, rows = 0, []
        for n in pages:
            x, y = read(f"pred/{a}/{n}"), read(f"pred/{b}/{n}")
            m, k = merge(x, y)
            changed += k
            rows.append([(sum(bool(q["notes"]) and q["fits"] for q in z), len(z)) for z in (x, m)])
        pct = [100 * sum(r[j][0] for r in rows) / sum(r[j][1] for r in rows) for j in (0, 1)]
        print(f"{len(pages)} real pages: bars that fill their meter {pct[0]:.1f}% -> {pct[1]:.1f}% ({changed} bars replaced; this number can only go up by design)")

        def patched(path: str) -> list[dict]:
            return merge(read(path), read(path.replace(f"/{a}/", f"/{b}/")))[0] if f"/{a}/" in path else read(path)

        one, two = exam.score(a), exam.score(b)
        exam.sk.read_bars = patched
        both = exam.score(a)
        exam.sk.read_bars = read
        for name, z in ((a, one), (b, two), ("both", both)):
            print(f"  hard real exam, {name:16s} bars right {z['bars_ok']}/{z['bars']} = {z['bars_ok_pct']}%  note F1 {z['note_f1']}")
        print("  both -", a, exam.compare(one, both), "| both -", b, exam.compare(two, both))
        print("  repaired", [k for k in one["rows"] if both["rows"][k] and not one["rows"][k]], "spoiled", [k for k in one["rows"] if one["rows"][k] and not both["rows"][k]])
    for kind in ("clean", "old", "archive"):
        ks = [k for k in (f"k{i:02d}" for i in range(1, 11)) if os.path.isfile(f"pred/{a}/{kind}_{k}.musicxml") and os.path.isfile(f"pred/{b}/{kind}_{k}.musicxml")]
        if len(ks) < 10:
            continue
        res = []
        for k in ks:
            gold, x, y = read(f"gold/{k}.musicxml"), read(f"pred/{a}/{kind}_{k}.musicxml"), read(f"pred/{b}/{kind}_{k}.musicxml")
            res.append([len(gold)] + [sum(g is not None and p is not None and gold[g]["notes"] == z[p]["notes"] for g, p in sk.align(gold, z)) for z in (x, y, merge(x, y)[0])])
        t = [sum(r[j] for r in res) for j in range(4)]
        rng, o = random.Random(0), []
        for _ in range(5000):
            s = [rng.choice(res) for _ in res]
            o.append(100 * sum(r[3] - r[1] for r in s) / sum(r[0] for r in s))
        o.sort()
        print(f"{kind:8s} synthetic: {a} {100 * t[1] / t[0]:.1f}%  {b} {100 * t[2] / t[0]:.1f}%  both {100 * t[3] / t[0]:.1f}%  gain {100 * (t[3] - t[1]) / t[0]:+.1f} [{o[125]:+.1f}; {o[4875]:+.1f}]")


if __name__ == "__main__":
    main()
