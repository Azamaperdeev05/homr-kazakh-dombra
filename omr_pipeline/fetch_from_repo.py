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


def download_item(item: dict, retries: int = 4, timeout_sec: int = 45) -> str:
    import time

    os.makedirs(PDFS_DIR, exist_ok=True)
    rel_path = item["path"]
    safe_name = f"{item['id']:04d}_{os.path.basename(rel_path)}"
    dst = os.path.join(PDFS_DIR, safe_name)
    if os.path.isfile(dst) and os.path.getsize(dst) > 1000:
        return dst
    encoded = urllib.parse.quote(rel_path, safe="/")
    tmp_dst = dst + ".tmp"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with open(tmp_dst, "wb") as out_f:
                subprocess.run(
                    ["gh", "api", "-H", "Accept: application/vnd.github.raw", f"repos/{REPO}/contents/{encoded}"],
                    stdout=out_f,
                    timeout=timeout_sec,
                    check=True,
                )
            if os.path.getsize(tmp_dst) <= 1000:
                raise RuntimeError(f"Downloaded PDF too small ({os.path.getsize(tmp_dst)} bytes): {rel_path}")
            os.replace(tmp_dst, dst)
            return dst
        except Exception as e:
            last_err = e
            if os.path.exists(tmp_dst):
                os.remove(tmp_dst)
            if attempt < retries:
                print(f"[fetch] id={item['id']} failed (attempt {attempt}/{retries}), retrying...", file=sys.stderr, flush=True)
                time.sleep(3 * attempt)
    raise RuntimeError(f"Failed to download id={item['id']} after {retries} attempts: {last_err}")


def build_ingest_command(
    item: dict,
    pdf_path: str,
    backend: str = "local",
    custom_weights: str | None = None,
    stock: bool = False,
    tab: str | None = None,
    detect_bowing: bool = False,
) -> list[str]:
    cmd = [
        sys.executable,
        os.path.join(PIPELINE_DIR, "ingest_kui.py"),
        pdf_path,
        "--title", item["t"],
        "--composer", item["a"],
        "--backend", backend,
    ]
    if custom_weights:
        cmd.extend(["--custom-weights", custom_weights])
    if stock:
        cmd.append("--stock")
    if detect_bowing:
        cmd.append("--detect-bowing")
    if tab:
        cmd.extend(["--tab", tab])
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Search and fetch kuis from Azamaperdeev05/qazaq-kuileri")
    parser.add_argument("--search", default=None, help="Search query (matches title, author, collection)")
    parser.add_argument("--max-pages", type=int, default=None, help="Filter search by max page count")
    parser.add_argument("--limit", type=int, default=20, help="Max search results to display")
    parser.add_argument("--ids", type=int, nargs="*", default=None, help="Download specific item IDs")
    parser.add_argument("--ingest", action="store_true", help="Run ingest_kui.py on downloaded PDFs")
    parser.add_argument("--backend", choices=["local", "colab"], default="local", help="Backend for --ingest")
    parser.add_argument("--custom-weights", default=None, help="Directory with other ONNX weights for --ingest instead of models/mula")
    parser.add_argument("--stock", action="store_true", help="Use the original upstream weights without any of our steps")
    parser.add_argument("--detect-bowing", action="store_true", help="Pass --detect-bowing to ingest_kui.py")
    parser.add_argument(
        "--tab", default=None, metavar="TUNING",
        help="Pass --tab TUNING to ingest_kui.py (e.g. auto, quart, quint)",
    )
    parser.add_argument("--workers", type=int, default=1, help="Parallel download threads (e.g. 4 for batch mining)")
    parser.add_argument("--skip-failed", action="store_true", help="Warn and continue if individual PDF downloads fail after retries")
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
        requested = []
        for item_id in args.ids:
            item = by_id.get(item_id)
            if not item:
                print(f"[warn] id={item_id} not found", file=sys.stderr)
                continue
            requested.append(item)

        if not requested:
            return

        if args.workers > 1 and not args.ingest:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            ok_count = 0
            fail_count = 0
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                fut_map = {pool.submit(download_item, it): it for it in requested}
                for fut in as_completed(fut_map):
                    it = fut_map[fut]
                    try:
                        pdf_path = fut.result()
                        ok_count += 1
                        print(f"Downloaded id={it['id']}: {it['t']} — {it['a']} -> {pdf_path}", flush=True)
                    except Exception as e:
                        fail_count += 1
                        if args.skip_failed:
                            print(f"[warn] Skipping id={it['id']} ({it['t']}): {e}", file=sys.stderr, flush=True)
                        else:
                            raise
            print(f"[fetch] Done: {ok_count}/{len(requested)} ready, {fail_count} failed", flush=True)
            if ok_count == 0:
                raise SystemExit(1)
        else:
            ok_count = 0
            for item in requested:
                try:
                    pdf_path = download_item(item)
                except Exception as e:
                    if args.skip_failed:
                        print(f"[warn] Skipping id={item['id']} ({item['t']}): {e}", file=sys.stderr, flush=True)
                        continue
                    raise
                ok_count += 1
                print(f"Downloaded id={item['id']}: {item['t']} — {item['a']} -> {pdf_path}", flush=True)
                if args.ingest:
                    cmd = build_ingest_command(
                        item,
                        pdf_path,
                        backend=args.backend,
                        custom_weights=args.custom_weights,
                        stock=args.stock,
                        tab=args.tab,
                        detect_bowing=args.detect_bowing,
                    )
                    subprocess.run(cmd, check=True)
            if ok_count == 0 and requested:
                raise SystemExit(1)
    else:
        print(f"Catalog loaded: {len(items)} kuis across {len(catalog.get('collections', []))} collections.")
        print("Use --search '<query>' or --ids <id1> <id2> ...")


if __name__ == "__main__":
    main()
