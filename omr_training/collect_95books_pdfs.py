#!/usr/bin/env python3
"""
Collect a leak-free, maximally diverse batch of Kazakh dombra sheet music PDFs
spanning ALL 95 books of `Azamaperdeev05/qazaq-kuileri` for large-scale
3-way Consensus Self-Training on Google Colab T4.

Strict leakage exclusions:
  - Locked test pieces (`aday`, `aman_bol`, `qosalqa`, `sarzhaylau`) by title substring
  - All `exam_page_ids()` from `omr_training/synthetic_v15.py`
  - All `exam`-role kuis from `omr_review_app/check_v18/queue.json`
  - Non-dombra instruments (kobyz, choir, piano, etc.)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "omr_pipeline"))
sys.path.insert(0, HERE)

import fetch_from_repo as ffr  # noqa: E402
from synthetic_v15 import exam_page_ids  # noqa: E402

LOCKED_TITLE_SUBSTRS = (
    "адай",
    "аман бол",
    "қосалқа",
    "сарыжайлау",
    "саржайлау",
)

NON_DOMBRA_SUBSTRS = (
    "қобыз",
    "хор",
    "романс",
    "сыбызғы",
    "жетіген",
    "фортепиано",
    "скрипка",
    "баян",
    "вальс",
    "әні",
)


def load_excluded_ids() -> set[int]:
    excl: set[int] = set()
    # 1. Old exam page IDs (e.g. "k0004" -> 4)
    for pid in exam_page_ids():
        m = re.search(r"(\d+)", str(pid))
        if m:
            excl.add(int(m.group(1)))
    # 2. New check_v18 exam kui IDs
    q18 = os.path.join(REPO, "omr_review_app", "check_v18", "queue.json")
    if os.path.isfile(q18):
        with open(q18, encoding="utf-8") as f:
            for it in json.load(f):
                if it.get("role") == "exam":
                    m = re.search(r"k(\d+)", it["id"])
                    if m:
                        excl.add(int(m.group(1)))
    return excl


def is_excluded_item(item: dict, excluded_ids: set[int]) -> bool:
    if int(item["id"]) in excluded_ids:
        return True
    t_low = (item.get("t") or "").lower()
    c_low = (item.get("c") or "").lower()
    if any(s in t_low for s in LOCKED_TITLE_SUBSTRS):
        return True
    if any(s in t_low or s in c_low for s in NON_DOMBRA_SUBSTRS):
        return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect diverse leak-free PDFs across all 95 books")
    ap.add_argument("--per-book", type=int, default=5, help="Max kuis to sample per book (95 books * 5 ≈ 450 PDFs)")
    ap.add_argument("--max-pages", type=int, default=2, help="Prefer 1..max-pages PDFs for max book diversity per T4 minute")
    ap.add_argument("--max-total", type=int, default=460, help="Cap total PDFs in zip")
    ap.add_argument("--workers", type=int, default=8, help="Parallel GitHub download threads")
    ap.add_argument("--seed", type=int, default=2026010, help="Deterministic RNG seed")
    ap.add_argument("--out-zip", default=os.path.join(HERE, "consensus_pdfs_95books.zip"))
    args = ap.parse_args()

    cat = ffr.ensure_catalog(refresh=False)
    items = cat["items"]
    excluded_ids = load_excluded_ids()
    print(f"[collect] Catalog={len(items)} kuis | excluded_ids={len(excluded_ids)}", flush=True)

    # Group eligible kuis by book
    by_book: dict[str, list[dict]] = {}
    cached_ids: set[int] = set()
    if os.path.isdir(ffr.PDFS_DIR):
        for fn in os.listdir(ffr.PDFS_DIR):
            if fn[:4].isdigit():
                cached_ids.add(int(fn[:4]))

    for it in items:
        if is_excluded_item(it, excluded_ids):
            continue
        p = int(it.get("p") or 2)
        if not (1 <= p <= args.max_pages):
            continue
        by_book.setdefault(it.get("c") or "unknown", []).append(it)

    # Also allow 3-4 page kuis for books that had zero <=max_pages items so EVERY book is covered!
    all_books = {it.get("c") or "unknown" for it in items}
    for it in items:
        book = it.get("c") or "unknown"
        if book in by_book or is_excluded_item(it, excluded_ids):
            continue
        if int(it.get("p") or 99) <= 4:
            by_book.setdefault(book, []).append(it)

    rng = random.Random(args.seed)
    selected: list[dict] = []
    # Round-robin across ALL books so every single book gets balanced representation
    book_lists: list[tuple[str, list[dict]]] = []
    for book in sorted(by_book):
        cands = list(by_book[book])
        rng.shuffle(cands)
        # Prefer already-cached PDFs first within each book to speed up downloads
        cands.sort(key=lambda x: (0 if int(x["id"]) in cached_ids else 1))
        book_lists.append((book, cands[: args.per_book]))

    for r_idx in range(args.per_book):
        for _book, cands in book_lists:
            if r_idx < len(cands) and len(selected) < args.max_total:
                selected.append(cands[r_idx])

    books_covered = len({x.get("c") for x in selected})
    est_pages = sum(int(x.get("p") or 1) for x in selected)
    already_cached = sum(1 for x in selected if int(x["id"]) in cached_ids)
    print(
        f"[collect] Selected {len(selected)} kuis across {books_covered}/{len(all_books)} books "
        f"(~{est_pages} pages, {already_cached} already cached, {len(selected) - already_cached} to download)",
        flush=True,
    )

    downloaded: list[tuple[dict, str]] = []
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(ffr.download_item, it, 3, 40): it for it in selected}
        for i, fut in enumerate(as_completed(futs), start=1):
            it = futs[fut]
            try:
                p = fut.result()
                downloaded.append((it, p))
            except Exception as e:
                failed += 1
                print(f"[collect] WARN id={it['id']} failed: {e}", flush=True)
            if i % 50 == 0 or i == len(selected):
                print(f"[collect] Progress: {i}/{len(selected)} (ok={len(downloaded)}, failed={failed})", flush=True)

    downloaded.sort(key=lambda x: int(x[0]["id"]))
    manifest = []
    tmp_zip = args.out_zip + ".tmp"
    with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for it, pdf_p in downloaded:
            arcname = f"pdfs/{int(it['id']):04d}.pdf"
            zf.write(pdf_p, arcname)
            manifest.append({
                "id": int(it["id"]),
                "title": it.get("t", ""),
                "author": it.get("a", ""),
                "book": it.get("c", ""),
                "pages": int(it.get("p") or 1),
                "pdf": arcname,
            })
        zf.writestr("manifest.json", json.dumps({
            "totalPdfs": len(manifest),
            "booksCovered": len({m["book"] for m in manifest}),
            "excludedIdsCount": len(excluded_ids),
            "items": manifest,
        }, ensure_ascii=False, indent=2))
    os.replace(tmp_zip, args.out_zip)
    size_mb = os.path.getsize(args.out_zip) / (1024 * 1024)
    print(
        f"[collect] DONE: {args.out_zip} ({size_mb:.1f} MB) | "
        f"{len(manifest)} PDFs across {len({m['book'] for m in manifest})} books | failed={failed}",
        flush=True,
    )


if __name__ == "__main__":
    main()
