#!/usr/bin/env python3
"""
Search and fetch Kazakh dombra sheet music PDFs from Azamaperdeev05/qazaq-kuileri
using the cached data.json (3,259 kuis across 95 books) and `gh api`.

Examples:
  python3 omr_pipeline/fetch_from_repo.py --search "Адай"
  python3 omr_pipeline/fetch_from_repo.py --ids 1 381 3181 1659 1109
  python3 omr_pipeline/fetch_from_repo.py --ids 2 --ingest --backend colab
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.parse

REPO = "Azamaperdeev05/qazaq-kuileri"
PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(PIPELINE_DIR, "repo_cache")
DATA_JSON = os.path.join(CACHE_DIR, "data.json")
PDFS_DIR = os.path.join(CACHE_DIR, "pdfs")


def ensure_catalog(refresh: bool = False) -> dict:
    os.makedirs(CACHE_DIR, exist_ok=True)
    if refresh or not os.path.isfile(DATA_JSON):
        url = subprocess.check_output(
            ["gh", "api", f"repos/{REPO}/contents/data.json", "--jq", ".download_url"],
            text=True,
        ).strip()
        subprocess.run(["curl", "-sL", url, "-o", DATA_JSON], check=True)
    with open(DATA_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def download_item(item: dict) -> str:
    os.makedirs(PDFS_DIR, exist_ok=True)
    rel_path = item["path"]
    safe_name = f"{item['id']:04d}_{os.path.basename(rel_path)}"
    dst = os.path.join(PDFS_DIR, safe_name)
    if os.path.isfile(dst) and os.path.getsize(dst) > 1000:
        return dst
    encoded = urllib.parse.quote(rel_path, safe="/")
    with open(dst, "wb") as out_f:
        subprocess.run(
            ["gh", "api", "-H", "Accept: application/vnd.github.raw", f"repos/{REPO}/contents/{encoded}"],
            stdout=out_f,
            check=True,
        )
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Search and fetch kuis from Azamaperdeev05/qazaq-kuileri")
    parser.add_argument("--search", default=None, help="Search query (matches title, author, collection)")
    parser.add_argument("--max-pages", type=int, default=None, help="Filter search by max page count")
    parser.add_argument("--limit", type=int, default=20, help="Max search results to display")
    parser.add_argument("--ids", type=int, nargs="*", default=None, help="Download specific item IDs")
    parser.add_argument("--ingest", action="store_true", help="Run ingest_kui.py on downloaded PDFs")
    parser.add_argument("--backend", choices=["local", "colab"], default="local", help="Backend for --ingest")
    parser.add_argument("--custom-weights", default=None, help="Optional custom ONNX weights directory for --ingest")
    parser.add_argument("--refresh", action="store_true", help="Refresh cached data.json from GitHub")
    args = parser.parse_args()

    catalog = ensure_catalog(refresh=args.refresh)
    items = catalog["items"]
    by_id = {x["id"]: x for x in items}

    if args.search:
        q = args.search.lower()
        hits = [
            x for x in items
            if (q in x["t"].lower() or q in x["a"].lower() or q in x["c"].lower())
            and (args.max_pages is None or x["p"] <= args.max_pages)
        ]
        print(f"Found {len(hits)} matches for '{args.search}':")
        for x in hits[: args.limit]:
            print(f"  id={x['id']:4d} | {x['p']}p | {x['kb']:4d}KB | {x['t']} — {x['a']}  [{x['c']}]")
        if not args.ids:
            return

    if args.ids:
        for item_id in args.ids:
            item = by_id.get(item_id)
            if not item:
                print(f"[warn] id={item_id} not found", file=sys.stderr)
                continue
            pdf_path = download_item(item)
            print(f"Downloaded id={item_id}: {item['t']} — {item['a']} -> {pdf_path}", flush=True)
            if args.ingest:
                cmd = [
                    sys.executable,
                    os.path.join(PIPELINE_DIR, "ingest_kui.py"),
                    pdf_path,
                    "--title", item["t"],
                    "--composer", item["a"],
                    "--backend", args.backend,
                ]
                if args.custom_weights:
                    cmd.extend(["--custom-weights", args.custom_weights])
                subprocess.run(cmd, check=True)
    else:
        print(f"Catalog loaded: {len(items)} kuis across {len(catalog.get('collections', []))} collections.")
        print("Use --search '<query>' or --ids <id1> <id2> ...")


if __name__ == "__main__":
    main()
