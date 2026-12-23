"""Keep the notes of v13 + homr and use v15 + homr as the reader of grace notes, on saved readings (nothing is run).

Rules, each one includes the ones before it:
  graces   both read the same main notes in a bar: take the grace notes of v15
  meter    the bar of v13 does not fill its meter and the bar of v15 does: take the bar of v15
  seen     the bar of v15 fills its meter and has more grace notes: take the bar of v15
The rules were chosen on these same 82 bars, so expect a little less on new pages.
Run: python3 grace_reader.py"""
import glob
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "omr_review_app", "check"), HERE]
import exam  # noqa: E402
import score_kuis as sk  # noqa: E402

A, B = "real_v13_two", "real_v15_two"


def read(folder, name):
    path = os.path.join(exam.PRED, folder, name)
    bars = sk.read_bars(path) if os.path.isfile(path) else []
    for b in bars:
        b["notes"] = Counter(set(b["notes"]))
    return bars


def join(a, b, rule):
    out = [dict(x) for x in a]
    for i, j in sk.align(a, b):
        if i is None or j is None:
            continue
        x, y = a[i], b[j]
        if x["notes"] == y["notes"]:
            out[i]["grace"] = y["grace"]
        elif y["fits"] and (rule != "graces" and not x["fits"] or rule == "seen" and sum(y["grace"].values()) > sum(x["grace"].values())):
            out[i] = dict(y)
    return out


def main():
    names = sorted({os.path.basename(p) for p in glob.glob(f"{exam.PRED}/{A}/*.musicxml")} & {os.path.basename(p) for p in glob.glob(f"{exam.PRED}/{B}/*.musicxml")})
    print(len(names), "pages")
    base = {}
    for rule in ("v13", "graces", "meter", "seen", "v15"):
        r, lost, pages = Counter(), [], {}
        for n in names:
            a, b = read(A, n), read(B, n)
            pages[n] = a if rule == "v13" else b if rule == "v15" else join(a, b, rule)
            r["fits"] += sum(bool(x["notes"]) and x["fits"] for x in pages[n])
            r["bars"] += len(pages[n])
        for page, (gold, wanted) in exam.exam_pages().items():
            p = pages[f"real_{page}.musicxml"]
            pair = {g: k for g, k in sk.align(gold, p) if g is not None}
            for i, key, graces in wanted:
                q = p[pair[i]] if pair.get(i) is not None else None
                ok, read_ = q is not None and q["notes"] == gold[i]["notes"], sum(q["grace"].values()) if q else 0
                base.setdefault(key, ok)
                r.update(ok=ok, all=1, graces=min(graces, read_), printed=graces, extra=max(0, read_ - graces))
                if base[key] and not ok:
                    lost.append(key)
        print(f"{rule:7} bars right {r['ok']}/{r['all']}  graces {r['graces']}/{r['printed']}, extra {r['extra']}  "
              f"bars that fill the meter {100 * r['fits'] / r['bars']:.1f}%  lost from v13 {lost}")


if __name__ == "__main__":
    main()
