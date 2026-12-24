#!/usr/bin/env python3
"""
Stage 1 Orchestrator — Mine Mathematically Verified Real Kazakh Staves (Noisy Student)
across 80+ diverse Kazakh kui books on Colab T4 GPU.

Supports:
  - Incremental round-robin selection across collections (`--exclude-dir`) so subsequent rounds
    mine new books/kuis instead of re-mining previous rounds.
  - Leak-safe merging (`--merge-with`) verified against locked test gold MusicXMLs.
  - Chunked retries (`colab_upload_robust`) and detached execution with keepalive monitoring
    (`run_detached_and_monitor`) so Free Colab WebSocket drops never abort mining.
  - Strictly excludes all locked test pieces (`benchmarks/eval_split.json`).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
PIPE_DIR = os.path.join(REPO_ROOT, "omr_pipeline")
GOLD_DIR = os.path.join(REPO_ROOT, "dombra_dataset")

sys.path.insert(0, TRAIN_DIR)
import dataset_split  # noqa: E402
from colab_utils import colab_upload_robust, run_detached_and_monitor  # noqa: E402
from homr_pin import HOMR_CUDA_SPEC, HOMR_GIT_TAG, HOMR_GIT_URL  # noqa: E402

# Locked test pieces and existing gold pieces come from benchmarks/eval_split.json. Titles are matched
# after transliteration, so spelling variants ("Сары жайлау", "Sarzhaylau") are excluded too.
SPLIT_CONFIG = dataset_split.load_split_config()

_KUI_ID_RE = re.compile(r"(?:^|_)k(\d+)")


def _is_excluded_title(title: str) -> bool:
    return dataset_split.title_matches_test_piece(title, SPLIT_CONFIG, include_mining_excludes=True)


def _extract_kui_id(text: str | None) -> int | None:
    if not text:
        return None
    m = _KUI_ID_RE.search(str(text))
    return int(m.group(1)) if m else None


def collect_mined_kui_ids(dirs: list[str]) -> set[int]:
    """Collect integer kui IDs already accepted or attempted across one or more mined directories."""
    ids: set[int] = set()
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        manifest = os.path.join(d, "manifest.jsonl")
        if os.path.isfile(manifest):
            with open(manifest, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    kid = _extract_kui_id(rec.get("sampleId")) or _extract_kui_id(rec.get("page"))
                    if kid is not None:
                        ids.add(kid)
        attempted = os.path.join(d, "attempted_kui_ids.json")
        if os.path.isfile(attempted):
            try:
                with open(attempted, "r", encoding="utf-8") as af:
                    raw = json.load(af)
                if isinstance(raw, list):
                    for x in raw:
                        if isinstance(x, int) or (isinstance(x, str) and x.isdigit()):
                            ids.add(int(x))
            except (OSError, json.JSONDecodeError):
                pass
    return ids


def select_diverse_leak_free_kui_ids(
    max_books: int = 95,
    max_pages_total: int = 250,
    exclude_ids: set[int] | None = None,
    max_pages_per_kui: int = 2,
    max_kb: int = 1200,
    data_json_path: str | None = None,
) -> list[dict]:
    """
    Pick eligible leak-free kuis using round-robin passes across distinct collections so each book
    contributes fairly before a second kui is drawn from any book.
    """
    data_json = data_json_path or os.path.join(PIPE_DIR, "repo_cache", "data.json")
    if not os.path.isfile(data_json):
        raise SystemExit(f"Catalog cache not found: {data_json}")
    with open(data_json, "r", encoding="utf-8") as cf:
        catalog = json.load(cf)
    excluded = exclude_ids or set()

    by_collection: dict[str, list[dict]] = {}
    col_order: list[str] = []
    for it in catalog["items"]:
        if _is_excluded_title(it["t"]):
            continue
        if it["id"] in excluded:
            continue
        if not (1 <= it["p"] <= max_pages_per_kui and 25 <= it["kb"] <= max_kb):
            continue
        col = it["c"]
        if col not in by_collection:
            by_collection[col] = []
            col_order.append(col)
        by_collection[col].append(it)

    if max_books > 0:
        col_order = col_order[:max_books]

    picked: list[dict] = []
    total_pages = 0
    offsets = {c: 0 for c in col_order}

    while total_pages < max_pages_total:
        progressed = False
        for col in col_order:
            items_c = by_collection[col]
            idx = offsets[col]
            while idx < len(items_c):
                cand = items_c[idx]
                idx += 1
                if total_pages + cand["p"] <= max_pages_total or not picked:
                    offsets[col] = idx
                    picked.append(cand)
                    total_pages += cand["p"]
                    progressed = True
                    break
            else:
                offsets[col] = idx
            if total_pages >= max_pages_total:
                break
        if not progressed:
            break

    return picked


def _discover_locked_test_gold_xmls() -> list[str]:
    manifest = os.path.join(GOLD_DIR, "manifest.jsonl")
    if not os.path.isfile(manifest):
        return []
    test_ids = dataset_split.locked_test_piece_ids(SPLIT_CONFIG)
    paths: list[str] = []
    with open(manifest, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("pieceId") in test_ids or dataset_split.title_matches_test_piece(
                rec.get("title", ""), SPLIT_CONFIG
            ):
                xml_p = os.path.join(GOLD_DIR, rec["musicxmlRelPath"])
                if os.path.isfile(xml_p):
                    paths.append(xml_p)
    return paths


def _sum_source_stats(src_dirs: list[str]) -> dict:
    summed: dict[str, int] = {}
    keys = (
        "pagesTotal",
        "pagesTranscribed",
        "pagesAligned",
        "systemsExamined",
        "systemsAccepted",
        "rejectedMisalignedPage",
        "rejectedBeatMismatch",
        "rejectedTooShortOrArtifacts",
        "rejectedGutterOrAspect",
        "rejectedTokenRoundtrip",
        "rejectedTeacherDisagreement",
    )
    for d in src_dirs:
        sp = os.path.join(d, "mining_stats.json")
        if not os.path.isfile(sp):
            continue
        try:
            with open(sp, "r", encoding="utf-8") as sf:
                st = json.load(sf)
        except (OSError, json.JSONDecodeError):
            continue
        for k in keys:
            val = st.get(k)
            if isinstance(val, int):
                summed[k] = summed.get(k, 0) + val
    return summed


def merge_mined_datasets(
    src_dirs: list[str],
    out_dir: str,
    test_gold_xmls: list[str] | None = None,
) -> dict:
    """
    Merge one or more mined noisy-student directories into `out_dir` atomically:
      - Never mutates source directories (even if one equals `out_dir`).
      - Deduplicates samples by `sampleId` (later directory wins).
      - Rejects any sample whose MusicXML copies or shares two consecutive measures with a locked test staff.
      - Combines `attempted_kui_ids.json`, `active_learning_queue.json`, and `mining_stats.json`.
    """
    gold_xmls = _discover_locked_test_gold_xmls() if test_gold_xmls is None else list(test_gold_xmls)
    detector = dataset_split.LeakDetector(gold_xmls) if gold_xmls else None

    out_abs = os.path.abspath(out_dir)
    parent_dir = os.path.dirname(out_abs)
    os.makedirs(parent_dir, exist_ok=True)
    stage_dir = tempfile.mkdtemp(prefix=".merge_ns_", dir=parent_dir)
    img_out = os.path.join(stage_dir, "images")
    xml_out = os.path.join(stage_dir, "musicxml")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(xml_out, exist_ok=True)

    backup_dir: str | None = None
    try:
        # Later directories win on duplicate sampleId
        chosen: dict[str, tuple[dict, str, str]] = {}
        rejected_leak = 0
        attempted_ids: set[int] = set()
        al_by_key: dict[tuple[str, int], dict] = {}
        total_flagged = 0
        used_sources: list[str] = []

        for d in src_dirs:
            if not d or not os.path.isdir(d):
                continue
            used_sources.append(os.path.abspath(d))
            attempted_ids |= collect_mined_kui_ids([d])

            manifest = os.path.join(d, "manifest.jsonl")
            if os.path.isfile(manifest):
                with open(manifest, "r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        sid = rec.get("sampleId")
                        if not sid:
                            continue
                        src_img = os.path.join(d, rec["imageRelPath"])
                        src_xml = os.path.join(d, rec["musicxmlRelPath"])
                        if not (os.path.isfile(src_img) and os.path.isfile(src_xml)):
                            continue
                        if detector is not None and detector.check(src_xml) is not None:
                            rejected_leak += 1
                            continue
                        chosen[sid] = (rec, src_img, src_xml)

            al_p = os.path.join(d, "active_learning_queue.json")
            if os.path.isfile(al_p):
                try:
                    with open(al_p, "r", encoding="utf-8") as alf:
                        al_data = json.load(alf)
                    total_flagged += int(al_data.get("totalFlagged", 0))
                    for item in al_data.get("topUncertainSystems", []):
                        key = (str(item.get("page", "")), int(item.get("system", 0)))
                        al_by_key[key] = item
                except (OSError, json.JSONDecodeError, ValueError):
                    pass

        records: list[dict] = []
        for sid in sorted(chosen.keys()):
            rec, src_img, src_xml = chosen[sid]
            shutil.copy2(src_img, os.path.join(img_out, os.path.basename(rec["imageRelPath"])))
            shutil.copy2(src_xml, os.path.join(xml_out, os.path.basename(rec["musicxmlRelPath"])))
            records.append(rec)

        with open(os.path.join(stage_dir, "manifest.jsonl"), "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        with open(os.path.join(stage_dir, "attempted_kui_ids.json"), "w", encoding="utf-8") as f:
            json.dump(sorted(attempted_ids), f)

        al_items = sorted(
            al_by_key.values(),
            key=lambda x: (x.get("mismatchBars", 0), x.get("teacherDisagreement", 0.0), x.get("notes", 0)),
            reverse=True,
        )
        with open(os.path.join(stage_dir, "active_learning_queue.json"), "w", encoding="utf-8") as f:
            json.dump({"topUncertainSystems": al_items[:120], "totalFlagged": total_flagged}, f, ensure_ascii=False, indent=2)

        stats = _sum_source_stats(used_sources)
        stats.update({
            "mergedSources": [os.path.basename(s.rstrip("/")) for s in used_sources],
            "systemsMergedTotal": len(records),
            "rejectedLeakCheck": rejected_leak,
            "attemptedKuiIds": len(attempted_ids),
            "agreementGate": True,
        })
        with open(os.path.join(stage_dir, "mining_stats.json"), "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        # Preserve decoder_uncertainty.json from the last source if present
        for d in reversed(used_sources):
            unc_src = os.path.join(d, "decoder_uncertainty.json")
            if os.path.isfile(unc_src):
                shutil.copy2(unc_src, os.path.join(stage_dir, "decoder_uncertainty.json"))
                break

        # Atomic directory swap (safe even when out_abs is in src_dirs)
        if os.path.exists(out_abs):
            backup_dir = tempfile.mkdtemp(prefix=".old_ns_", dir=parent_dir)
            os.rmdir(backup_dir)
            os.replace(out_abs, backup_dir)
        os.replace(stage_dir, out_abs)
        if backup_dir and os.path.exists(backup_dir):
            shutil.rmtree(backup_dir, ignore_errors=True)
        return stats
    except Exception:
        if backup_dir and os.path.exists(backup_dir) and not os.path.exists(out_abs):
            os.replace(backup_dir, out_abs)
        if os.path.exists(stage_dir):
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine leak-free Noisy Student real Kazakh staves on Colab T4")
    parser.add_argument("--weights-dir", default=os.path.join(REPO_ROOT, "models", "homr_dombra_v7"))
    parser.add_argument("--max-books", type=int, default=95)
    parser.add_argument(
        "--second-weights-dir", default="stock",
        help="Second teacher for the agreement gate: a weights dir, or 'stock' for homr's own weights (most independent)",
    )
    parser.add_argument("--exclude-dir", action="append", default=[], help="Skip kui IDs already mined/attempted in this dir (repeatable)")
    parser.add_argument("--merge-with", action="append", default=[], help="Merge newly mined staves with this dir (repeatable)")
    parser.add_argument("--max-pages-per-kui", type=int, default=2)
    parser.add_argument("--max-kb", type=int, default=1200)
    parser.add_argument("--reuse-session", action="store_true", help="Use an existing Colab session (skip `colab new`)")
    parser.add_argument("--keep-colab", action="store_true", help="Do not stop the Colab session afterwards")
    parser.add_argument("--exec-timeout", type=int, default=7200, help="Seconds for the remote mining run")
    parser.add_argument("--max-disagreement", type=float, default=0.0)
    parser.add_argument("--max-pages", type=int, default=250)
    parser.add_argument("--session", default="homr-mine-r4")
    parser.add_argument("--out-dir", default=os.path.join(TRAIN_DIR, "noisy_student_real_r4"))
    args = parser.parse_args()

    exclude_ids = collect_mined_kui_ids(args.exclude_dir)
    # Always exclude held-out exam pages from check/ and check_v18/ to guarantee zero leakage
    try:
        from synthetic_v15 import exam_page_ids
        for pid in exam_page_ids():
            m_ex = re.search(r"(\d+)", str(pid))
            if m_ex:
                exclude_ids.add(int(m_ex.group(1)))
    except Exception:
        pass
    q18 = os.path.join(REPO_ROOT, "omr_review_app", "check_v18", "queue.json")
    if os.path.isfile(q18):
        try:
            with open(q18, encoding="utf-8") as qf:
                for qit in json.load(qf):
                    if qit.get("role") == "exam":
                        m_ex = re.search(r"k(\d+)", qit.get("id", ""))
                        if m_ex:
                            exclude_ids.add(int(m_ex.group(1)))
        except Exception:
            pass
    if exclude_ids:
        print(f"[mine] Excluding {len(exclude_ids)} already-mined/exam kui IDs from {args.exclude_dir}", flush=True)

    picks = select_diverse_leak_free_kui_ids(
        max_books=args.max_books,
        max_pages_total=args.max_pages,
        exclude_ids=exclude_ids,
        max_pages_per_kui=args.max_pages_per_kui,
        max_kb=args.max_kb,
    )
    if not picks:
        raise SystemExit("No eligible unmined kuis matched the filters.")
    cols = len({x["c"] for x in picks})
    print(f"[mine] Selected {len(picks)} leak-free kuis across {cols} distinct Kazakh books (~{sum(x['p'] for x in picks)} pages)", flush=True)

    # Download selected PDFs into repo_cache/pdfs via fetch_from_repo.py (parallel + fail-fast)
    fetch_py = os.path.join(PIPE_DIR, "fetch_from_repo.py")
    ids = [str(x["id"]) for x in picks]
    subprocess.run([sys.executable, fetch_py, "--workers", "4", "--skip-failed", "--ids", *ids], check=True)

    pdf_dir = os.path.join(PIPE_DIR, "repo_cache", "pdfs")
    weights_dir = os.path.abspath(args.weights_dir)
    onnx_files = sorted(glob.glob(os.path.join(weights_dir, "*.onnx")))
    if len(onnx_files) < 2:
        raise SystemExit(f"Expected ONNX weights in {weights_dir}")

    downloaded_picks: list[tuple[dict, str]] = []
    for it in picks:
        matches = sorted(glob.glob(os.path.join(pdf_dir, f"{it['id']:04d}_*.pdf")))
        if matches and os.path.getsize(matches[0]) > 1000:
            downloaded_picks.append((it, matches[0]))
    if len(downloaded_picks) < 20:
        raise SystemExit(f"Only {len(downloaded_picks)} PDFs available (need at least 20 for Round-4 mining).")
    print(
        f"[mine] Ready to upload {len(downloaded_picks)}/{len(picks)} real PDFs "
        f"(~{sum(it['p'] for it, _ in downloaded_picks)} pages; rendering on Colab)",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="ns_mine_") as tmp:
        pdfs_zip = os.path.join(tmp, "mine_pdfs.zip")
        with zipfile.ZipFile(pdfs_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for it, pdf_p in downloaded_picks:
                zf.write(pdf_p, f"k{it['id']:04d}.pdf")

        tools_zip = os.path.join(tmp, "mine_tools.zip")
        with zipfile.ZipFile(tools_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(os.path.join(PIPE_DIR, "dombra_postprocess.py"), "dombra_postprocess.py")
            zf.write(os.path.join(PIPE_DIR, "scan_restorer.py"), "scan_restorer.py")
            zf.write(os.path.join(TRAIN_DIR, "run_homr_custom.py"), "run_homr_custom.py")
            zf.write(os.path.join(TRAIN_DIR, "homr_fixes.py"), "homr_fixes.py")
            zf.write(os.path.join(TRAIN_DIR, "staff_finder.py"), "staff_finder.py")
            zf.write(os.path.join(TRAIN_DIR, "dataset_split.py"), "dataset_split.py")
            zf.write(os.path.join(TRAIN_DIR, "pseudo_label_agreement.py"), "pseudo_label_agreement.py")

        weights_zip = os.path.join(tmp, "weights_v3.zip")
        with zipfile.ZipFile(weights_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for fp in onnx_files:
                zf.write(fp, os.path.basename(fp))

        weights_b_zip = None
        use_stock_b = args.second_weights_dir == "stock"
        if args.second_weights_dir and not use_stock_b:
            onnx_b = sorted(glob.glob(os.path.join(os.path.abspath(args.second_weights_dir), "*.onnx")))
            if len(onnx_b) < 2:
                raise SystemExit(f"Expected ONNX weights in {args.second_weights_dir}")
            weights_b_zip = os.path.join(tmp, "weights_teacher_b.zip")
            with zipfile.ZipFile(weights_b_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                for fp in onnx_b:
                    zf.write(fp, os.path.basename(fp))

        print(
            f"[mine] Packing done: pdfs={os.path.getsize(pdfs_zip)/(1024*1024):.1f} MB, "
            f"weights={os.path.getsize(weights_zip)//(1024*1024)} MB",
            flush=True,
        )

        if not args.reuse_session:
            subprocess.run(["colab", "new", "-s", args.session, "--gpu", "T4"], check=True)
        try:
            colab_upload_robust(args.session, pdfs_zip, "/content/mine_pdfs.zip")
            colab_upload_robust(args.session, tools_zip, "/content/mine_tools.zip")
            colab_upload_robust(args.session, weights_zip, "/content/weights_v3.zip")
            if weights_b_zip:
                colab_upload_robust(args.session, weights_b_zip, "/content/weights_teacher_b.zip")
            colab_upload_robust(
                args.session,
                os.path.join(TRAIN_DIR, "colab_mine_worker.py"),
                "/content/colab_mine_worker.py",
            )

            launch_py = os.path.join(tmp, "mine_job.py")
            with open(launch_py, "w", encoding="utf-8") as f:
                f.write(
                    "import glob, os, shutil, subprocess, sys, zipfile\n"
                    "def run_stream(cmd):\n"
                    "    print('>>>', ' '.join(cmd), flush=True)\n"
                    "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
                    "    for line in p.stdout:\n"
                    "        print(line, end='', flush=True)\n"
                    "    rc = p.wait()\n"
                    "    if rc != 0:\n"
                    "        raise SystemExit(rc)\n"
                    "for stale in ('/content/noisy_student_mined.zip',):\n"
                    "    if os.path.exists(stale): os.remove(stale)\n"
                    "for old_d in ('/content/mine_pdfs', '/content/mine_pages', '/content/mine_work', '/content/mine_work_teacher_b', '/content/noisy_student_out'):\n"
                    "    shutil.rmtree(old_d, ignore_errors=True)\n"
                    "for z, d in [\n"
                    "    ('/content/mine_pdfs.zip', '/content/mine_pdfs'),\n"
                    "    ('/content/mine_tools.zip', '/content/mine_tools'),\n"
                    "    ('/content/weights_v3.zip', '/content/homr_dombra_v3'),\n"
                    + ("    ('/content/weights_teacher_b.zip', '/content/teacher_b'),\n" if weights_b_zip else "")
                    + "]:\n"
                    "    os.makedirs(d, exist_ok=True)\n"
                    "    with zipfile.ZipFile(z) as zf: zf.extractall(d)\n"
                    "if not shutil.which('pdftoppm'):\n"
                    "    run_stream(['apt-get', 'update', '-qq'])\n"
                    "    run_stream(['apt-get', 'install', '-y', '-qq', 'poppler-utils'])\n"
                    "os.makedirs('/content/mine_pages', exist_ok=True)\n"
                    "pdfs = sorted(glob.glob('/content/mine_pdfs/k*.pdf'))\n"
                    "print(f'[render] Rendering {len(pdfs)} PDFs at 300 DPI on Colab...', flush=True)\n"
                    "for pdf_p in pdfs:\n"
                    "    stem = os.path.splitext(os.path.basename(pdf_p))[0]\n"
                    "    subprocess.run(['pdftoppm', '-png', '-r', '300', pdf_p, f'/content/mine_pages/{stem}'], check=False)\n"
                    "pages = sorted(glob.glob('/content/mine_pages/*.png'))\n"
                    "print(f'[render] Rendered {len(pages)} PNG pages', flush=True)\n"
                    "if not os.path.isdir('/content/homr/.git'):\n"
                    f"    run_stream(['git', 'clone', '--depth', '1', '--branch', '{HOMR_GIT_TAG}', '{HOMR_GIT_URL}', '/content/homr'])\n"
                    "uv = shutil.which('uv') or '/usr/local/bin/uv'\n"
                    "venv_py = '/content/mine_venv/bin/python'\n"
                    "if not os.path.isfile(venv_py):\n"
                    "    run_stream([uv, 'venv', '--python', '3.12', '/content/mine_venv'])\n"
                    f"    run_stream([uv, 'pip', 'install', '--python', venv_py, '{HOMR_CUDA_SPEC}', 'editdistance'])\n"
                    "    run_stream([uv, 'pip', 'install', '--python', venv_py, '--index-url', 'https://download.pytorch.org/whl/cpu', 'torch'])\n"
                    "run_stream([venv_py, '-m', 'homr.main', '--init', '--no-title'])\n"
                    + (
                        "teacher_b = subprocess.check_output([venv_py, '-c', 'import homr.transformer.configs as c, os; "
                        "print(os.path.dirname(c.__file__))'], text=True).strip()\n"
                        if use_stock_b else "teacher_b = '/content/teacher_b'\n"
                    )
                    + "run_stream([venv_py, '-u', '/content/colab_mine_worker.py'"
                    + (
                        f", '--second-weights-dir', teacher_b, '--max-disagreement', '{args.max_disagreement}'"
                        if (weights_b_zip or use_stock_b) else ""
                    )
                    + "])\n"
                )

            colab_upload_robust(args.session, launch_py, "/content/mine_job.py")
            run_detached_and_monitor(
                session=args.session,
                remote_job_py="/content/mine_job.py",
                log_remote="/content/mine.log",
                rc_remote="/content/MINE_EXIT_CODE.txt",
                timeout_sec=args.exec_timeout,
                label="mine",
                scratch_dir=tmp,
            )

            dl_zip = os.path.join(tmp, "noisy_student_mined.zip")
            subprocess.run(["colab", "download", "-s", args.session, "/content/noisy_student_mined.zip", dl_zip], check=True)
            raw_out = os.path.join(tmp, "raw_mined")
            os.makedirs(raw_out, exist_ok=True)
            with zipfile.ZipFile(dl_zip) as zf:
                zf.extractall(raw_out)
            with open(os.path.join(raw_out, "attempted_kui_ids.json"), "w", encoding="utf-8") as af:
                json.dump(sorted(int(it["id"]) for it, _ in downloaded_picks), af)

            merged_stats = merge_mined_datasets([*args.merge_with, raw_out], args.out_dir)
            print(f"[done] Extracted & merged Noisy-Student real Kazakh dataset -> {args.out_dir}", flush=True)
            print(json.dumps(merged_stats, indent=2, ensure_ascii=False))
        finally:
            if not args.keep_colab:
                print(f"[colab] Stopping session '{args.session}' (Zero Idle Burn)...", flush=True)
                subprocess.run(["colab", "stop", "-s", args.session], check=False)
                subprocess.run(["colab", "sessions"], check=False)


if __name__ == "__main__":
    main()
