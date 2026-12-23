#!/usr/bin/env python3
import argparse
import json
import mimetypes
import os
import re
import shutil
import sys
import threading
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
CATALOG_PATH = os.path.join(DATA_DIR, "catalog.json")
REVIEWS_DIR = os.path.join(BASE_DIR, "reviews")
DATASET_DIR = os.path.join(REPO_ROOT, "dombra_dataset")
AUDIT_DIR = os.path.join(REPO_ROOT, "benchmarks", "gold_audit")
AUDIT_PATH = os.path.join(AUDIT_DIR, "audit.json")
AUDIT_VERDICTS = ("", "gold", "model", "both_wrong", "unsure")
AL_DIR = os.path.join(BASE_DIR, "active_learning")
AL_QUEUE_PATH = os.path.join(AL_DIR, "queue.json")
AL_VERDICTS = ("", "v7", "stock", "mixed", "both_wrong", "skip")
TRAIN_DIR = os.path.join(REPO_ROOT, "omr_training")
if TRAIN_DIR not in sys.path:
    sys.path.insert(0, TRAIN_DIR)
os.makedirs(REVIEWS_DIR, exist_ok=True)
os.makedirs(DATASET_DIR, exist_ok=True)


def safe_piece_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", raw or "")
    return cleaned or "qosalqa_homr"


def load_catalog() -> list[dict]:
    if os.path.isfile(CATALOG_PATH):
        with open(CATALOG_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("pieces", [])
    return [
        {
            "pieceId": "qosalqa_homr",
            "dataDir": "qosalqa",
            "title": "Қосалқа",
            "composer": "Дина Нұрпейісова",
            "dataPath": "/data/qosalqa/score_data.json",
        }
    ]


def resolve_piece_dir(piece_id: str) -> str:
    pid = safe_piece_id(piece_id)
    for p in load_catalog():
        if p.get("pieceId") == pid:
            d = p.get("dataDir") or pid
            return os.path.join(DATA_DIR, d)
    # Fallback: direct folder match or qosalqa
    cand = os.path.join(DATA_DIR, pid)
    if os.path.isdir(cand):
        return cand
    return os.path.join(DATA_DIR, "qosalqa")


def load_score_data(piece_id: str) -> dict:
    pdir = resolve_piece_dir(piece_id)
    score_path = os.path.join(pdir, "score_data.json")
    if os.path.isfile(score_path):
        with open(score_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def review_paths(piece_id: str) -> tuple[str, str]:
    pid = safe_piece_id(piece_id)
    return (
        os.path.join(REVIEWS_DIR, f"{pid}_review.json"),
        os.path.join(REVIEWS_DIR, f"{pid}_report.md"),
    )


def get_dataset_stats() -> dict:
    manifest_path = os.path.join(DATASET_DIR, "manifest.jsonl")
    if not os.path.isfile(manifest_path):
        return {"totalSamples": 0, "totalPieces": 0, "byPiece": {}, "datasetDir": DATASET_DIR}
    by_piece: dict[str, int] = {}
    total = 0
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                pid = rec.get("pieceId", "unknown")
                by_piece[pid] = by_piece.get(pid, 0) + 1
                total += 1
            except Exception:
                continue
    return {
        "totalSamples": total,
        "totalPieces": len(by_piece),
        "byPiece": by_piece,
        "datasetDir": DATASET_DIR,
    }


def export_verified_to_dataset(piece_id: str) -> dict:
    """Export all systems marked 'ok' (Дұрыс) for piece_id into dombra_dataset/."""
    pid = safe_piece_id(piece_id)
    pdir = resolve_piece_dir(pid)
    score = load_score_data(pid)
    json_path, _ = review_paths(pid)

    review = {"systems": {}, "measures": {}, "notes": {}}
    if os.path.isfile(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            review = json.load(f)

    img_out_dir = os.path.join(DATASET_DIR, "images")
    xml_out_dir = os.path.join(DATASET_DIR, "musicxml")
    os.makedirs(img_out_dir, exist_ok=True)
    os.makedirs(xml_out_dir, exist_ok=True)
    manifest_path = os.path.join(DATASET_DIR, "manifest.jsonl")

    # Load existing manifest keyed by sampleId so re-exports cleanly update/prune this piece
    existing: dict[str, dict] = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    sid = rec.get("sampleId")
                    if sid and rec.get("pieceId") != pid:
                        existing[sid] = rec
                except Exception:
                    continue

    sys_verdicts = review.get("systems", {})
    meas_verdicts = review.get("measures", {})
    exported_count = 0
    now_iso = datetime.now().isoformat(timespec="seconds")

    for s in score.get("systems", []):
        sid = s["id"]
        if sys_verdicts.get(str(sid)) != "ok":
            continue
        # Ensure no individual measure inside this system is marked 'error'
        if any(meas_verdicts.get(str(m)) == "error" for m in s.get("measures", [])):
            continue

        src_img = os.path.join(pdir, "orig", f"sys_{sid:02d}.png")
        src_xml = os.path.join(pdir, "mxml", f"sys_{sid:02d}.musicxml")
        if not (os.path.isfile(src_img) and os.path.isfile(src_xml)):
            continue

        sample_id = f"{pid}_sys_{sid:02d}"
        dst_img = os.path.join(img_out_dir, f"{sample_id}.png")
        dst_xml = os.path.join(xml_out_dir, f"{sample_id}.musicxml")
        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_xml, dst_xml)

        existing[sample_id] = {
            "sampleId": sample_id,
            "pieceId": pid,
            "title": score.get("title", pid),
            "composer": score.get("composer", ""),
            "systemId": sid,
            "page": s.get("page"),
            "row": s.get("row"),
            "startMeasure": s.get("startMeasure"),
            "endMeasure": s.get("endMeasure"),
            "imageRelPath": f"images/{sample_id}.png",
            "musicxmlRelPath": f"musicxml/{sample_id}.musicxml",
            "modelSource": score.get("model", ""),
            "exportedAt": now_iso,
        }
        exported_count += 1

    tmp_manifest = manifest_path + ".tmp"
    with open(tmp_manifest, "w", encoding="utf-8") as f:
        for sid in sorted(existing.keys()):
            f.write(json.dumps(existing[sid], ensure_ascii=False) + "\n")
    os.replace(tmp_manifest, manifest_path)

    stats = get_dataset_stats()
    return {
        "ok": True,
        "pieceId": pid,
        "exportedForPiece": exported_count,
        "totalSamples": stats["totalSamples"],
        "totalPieces": stats["totalPieces"],
        "datasetDir": DATASET_DIR,
        "manifestPath": manifest_path,
    }


# Keep in sync with ERROR_TYPES in index.html. "engraving" = music correct, only layout differs.
ERROR_TYPE_LABELS = {
    "pitch": "Нота биіктігі",
    "rhythm": "Ырғақ / ұзақтық",
    "missing": "Нота жетіспейді",
    "extra": "Артық нота",
    "accidental": "Альтерация белгісі",
    "tie_slur": "Лига / байланыс",
    "meter_barline": "Өлшем / такт сызығы",
    "engraving": "Тек безендіру",
}


def summarize_error_types(payload: dict, total_measures: int) -> dict:
    """
    Split flagged measures into recognition errors and engraving-only differences.
    Measures marked error/check without a type count as untyped recognition issues.
    """
    meas = payload.get("measures", {})
    types = payload.get("errorTypes", {})
    by_type: dict[str, int] = {}
    recognition = engraving = untyped = 0
    for m, verdict in meas.items():
        if verdict not in ("error", "check"):
            continue
        t = types.get(m, "")
        if t == "engraving":
            engraving += 1
        else:
            recognition += 1
            if not t:
                untyped += 1
        if t:
            by_type[t] = by_type.get(t, 0) + 1
    ok = sum(1 for v in meas.values() if v == "ok")
    unmarked = max(0, total_measures - len(meas))
    denom = max(1, total_measures)
    return {
        "byType": by_type,
        "recognitionIssues": recognition,
        "engravingOnly": engraving,
        "untypedIssues": untyped,
        "unmarked": unmarked,
        "confirmedCorrect": ok,
        "notConfirmedPct": round(100.0 * (total_measures - ok - engraving) / denom, 2),
    }


def build_markdown_report(piece_id: str, payload: dict) -> str:
    score = load_score_data(piece_id)
    sys_verdicts = payload.get("systems", {})
    meas_verdicts = payload.get("measures", {})
    notes = payload.get("notes", {})
    systems = score.get("systems", [])

    ok_sys = sum(1 for v in sys_verdicts.values() if v == "ok")
    err_sys = sum(1 for v in sys_verdicts.values() if v == "error")
    chk_sys = sum(1 for v in sys_verdicts.values() if v == "check")
    ok_m = sum(1 for v in meas_verdicts.values() if v == "ok")
    err_m = sum(1 for v in meas_verdicts.values() if v == "error")
    chk_m = sum(1 for v in meas_verdicts.values() if v == "check")

    lines = [
        f"# OMR Тексеру есебі — {score.get('title', piece_id)}",
        f"- Автор: {score.get('composer', '')}",
        f"- Модель: {score.get('model', '')}",
        f"- Жаңартылған уақыты: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Жолдар ({len(systems)}): Дұрыс={ok_sys}, Қате={err_sys}, Күмәнді={chk_sys}",
        f"- Тактілер ({score.get('totalMeasures', 0)}): Дұрыс={ok_m}, Қате={err_m}, Күмәнді={chk_m}",
    ]
    summary = summarize_error_types(payload, int(score.get("totalMeasures", 0) or 0))
    lines += [
        f"- Тану қатесі/күмәні бар тактілер: {summary['recognitionIssues']} "
        f"(түрі көрсетілмеген: {summary['untypedIssues']}); тек безендіру: {summary['engravingOnly']}; "
        f"белгіленбеген: {summary['unmarked']}",
        f"- Расталмаған тактілер (дұрыс та, тек безендіру де емес): {summary['notConfirmedPct']}%",
    ]
    if summary["byType"]:
        lines.append("- Қате түрлері: " + ", ".join(
            f"{ERROR_TYPE_LABELS.get(k, k)}={v}" for k, v in sorted(summary["byType"].items(), key=lambda kv: -kv[1])
        ))
    lines += [
        "",
        "## Қате немесе күмәнді жолдар мен тактілер",
    ]

    found_issues = False
    for s in systems:
        sid = str(s["id"])
        sv = sys_verdicts.get(sid, "")
        note = (notes.get(sid) or "").strip()
        bad_measures = []
        for m in s["measures"]:
            mv = meas_verdicts.get(str(m), "")
            if mv in ("error", "check"):
                label = "Қате" if mv == "error" else "Күмәнді"
                etype = payload.get("errorTypes", {}).get(str(m))
                if etype:
                    label += f", {ERROR_TYPE_LABELS.get(etype, etype)}"
                bad_measures.append(f"Т.{m} ({label})")
        if sv in ("error", "check") or bad_measures or note:
            found_issues = True
            status_lbl = {"ok": "Дұрыс", "error": "Қате", "check": "Күмәнді"}.get(sv, "Белгіленбеген")
            line = f"- **Жол {s['id']}** (Бет {s['page']}, жол {s['row']}, тактілер {s['startMeasure']}–{s['endMeasure']}) — мәртебе: {status_lbl}"
            if bad_measures:
                line += f" | тактілер: {', '.join(bad_measures)}"
            if note:
                line += f" | ескертпе: {note}"
            lines.append(line)

    if not found_issues:
        lines.append("- Қате немесе ескертпе белгіленбеген.")

    return "\n".join(lines) + "\n"


def audit_image_prefix(sample_id: str) -> str:
    return sample_id.replace("aman_bol_sheshem_aman_bol_kuy", "aman_bol").replace("qosalqa_homr", "qosalqa")


def load_audit() -> dict:
    with open(AUDIT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    for item in data.get("items", []):
        item["imgPrefix"] = audit_image_prefix(item["sampleId"])
    return data


def save_audit_verdicts(updates: list) -> dict:
    """Write only verdict/comment of each item (matched by sampleId and bar)."""
    with open(AUDIT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    index = {(it["sampleId"], it["bar"]): it for it in data.get("items", [])}
    changed = 0
    for upd in updates:
        item = index.get((upd.get("sampleId"), upd.get("bar")))
        verdict = upd.get("verdict", "")
        if item is None or verdict not in AUDIT_VERDICTS:
            continue
        item["verdict"] = verdict
        item["comment"] = str(upd.get("comment", ""))[:2000]
        changed += 1
    data["updatedAt"] = datetime.now().isoformat(timespec="seconds")
    tmp_path = AUDIT_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp_path, AUDIT_PATH)
    return {"ok": True, "changed": changed, "updatedAt": data["updatedAt"]}


def load_al_queue() -> dict:
    if not os.path.isfile(AL_QUEUE_PATH):
        return {"items": [], "categoryCounts": {}, "dataset": get_dataset_stats()}
    with open(AL_QUEUE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["dataset"] = get_dataset_stats()
    return data


def save_al_verdicts(updates: list) -> dict:
    """Persist Active Learning verdicts, per-bar teacher choices, and comments atomically."""
    if not os.path.isfile(AL_QUEUE_PATH):
        return {"ok": False, "error": "Active Learning queue not found"}
    with open(AL_QUEUE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    index = {it.get("sampleId"): it for it in data.get("items", [])}
    changed = 0
    for upd in updates:
        item = index.get(upd.get("sampleId"))
        verdict = upd.get("verdict", "")
        if item is None or verdict not in AL_VERDICTS:
            continue
        item["verdict"] = verdict
        item["comment"] = str(upd.get("comment", ""))[:2000]
        raw_bars = upd.get("barChoices")
        if isinstance(raw_bars, dict):
            clean_bars = {
                str(k): str(v)
                for k, v in raw_bars.items()
                if str(k).isdigit() and v in ("v7", "stock")
            }
            item["barChoices"] = clean_bars
        changed += 1
    data["updatedAt"] = datetime.now().isoformat(timespec="seconds")
    tmp_path = AL_QUEUE_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp_path, AL_QUEUE_PATH)
    return {"ok": True, "changed": changed, "updatedAt": data["updatedAt"]}


CHECK_DIR = os.path.join(BASE_DIR, "check")
CHECK_V18_DIR = os.path.join(BASE_DIR, "check_v18")
CHECK_LOCK = threading.Lock()  # quick clicks arrive in parallel threads and must not overwrite each other
CHECK_REASONS = ("pitch", "length", "missing", "extra", "grace", "sign")


def _check_dir(check_set: str | None = None) -> str:
    return CHECK_V18_DIR if check_set == "v18" else CHECK_DIR


def load_check(check_set: str | None = None) -> dict:
    """Staves of the bar-by-bar check page together with the saved marks."""
    cdir = _check_dir(check_set)
    out: dict = {"items": [], "marks": {}}
    for key, name in (("items", "queue.json"), ("marks", "marks.json")):
        p = os.path.join(cdir, name)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                out[key] = json.load(f)
    return out


def save_check(payload: dict, check_set: str | None = None) -> dict:
    """Save the marks of one staff: which bars are wrong, which other reading is right, and why."""
    with CHECK_LOCK:
        return _save_check(payload, check_set=check_set)


def _save_check(payload: dict, check_set: str | None = None) -> dict:
    cdir = _check_dir(check_set)
    data = load_check(check_set)
    item = next((it for it in data["items"] if it["id"] == payload.get("id")), None)
    if item is None:
        return {"ok": False, "error": "unknown staff"}
    wrong = {}
    for k, v in (payload.get("wrong") or {}).items():
        if not str(k).isdigit() or int(k) >= len(item["bars"]) or not isinstance(v, dict):
            continue
        alt = v.get("alt")
        n_alts = len(item["bars"][int(k)]["alts"])
        wrong[str(int(k))] = {
            "alt": alt if isinstance(alt, int) and not isinstance(alt, bool) and -1 <= alt < n_alts else None,
            "why": [w for w in v.get("why") or [] if w in CHECK_REASONS],
        }
    data["marks"][item["id"]] = {
        "wrong": wrong,
        "done": bool(payload.get("done")),
        "skipped": bool(payload.get("skipped")),
        "updatedAt": datetime.now().isoformat(timespec="seconds"),
    }
    path = os.path.join(cdir, "marks.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data["marks"], f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)
    return {"ok": True, "done": sum(m["done"] for m in data["marks"].values())}


def export_al_to_dataset() -> dict:
    import active_learning as al

    return al.export_al_verdicts_to_dataset(AL_DIR, DATASET_DIR)


class ReviewHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, status: int, data: dict):
        body = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: str, content_type: str | None = None):
        if not os.path.isfile(path):
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        with open(path, "rb") as f:
            data = f.read()
        ctype = content_type or mimetypes.guess_type(path)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "image/svg+xml", "application/json"):
            ctype = f"{ctype}; charset=utf-8"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            self._send_file(os.path.join(BASE_DIR, "index.html"), "text/html")
            return

        if path in ("/audit", "/audit.html"):
            self._send_file(os.path.join(BASE_DIR, "audit.html"), "text/html")
            return

        if path in ("/active-learning", "/active-learning.html"):
            self._send_file(os.path.join(BASE_DIR, "active_learning.html"), "text/html")
            return

        if path in ("/check", "/check.html"):
            self._send_file(os.path.join(BASE_DIR, "check.html"), "text/html")
            return

        if path == "/api/check":
            self._send_json(HTTPStatus.OK, load_check(qs.get("set", [None])[0]))
            return

        if path.startswith("/check-img/"):
            self._send_file(os.path.join(CHECK_DIR, "img", os.path.basename(path)))
            return

        if path.startswith("/check-v18-img/"):
            self._send_file(os.path.join(CHECK_V18_DIR, "img", os.path.basename(path)))
            return

        if path == "/api/active-learning":
            self._send_json(HTTPStatus.OK, load_al_queue())
            return

        if path.startswith("/al-img/"):
            name = os.path.basename(path[len("/al-img/"):])
            self._send_file(os.path.join(AL_DIR, "img", name))
            return

        if path == "/api/audit":
            self._send_json(HTTPStatus.OK, load_audit())
            return

        if path.startswith("/audit-img/"):
            name = os.path.basename(path[len("/audit-img/"):])
            self._send_file(os.path.join(AUDIT_DIR, "img", name))
            return

        if path == "/api/pieces":
            self._send_json(HTTPStatus.OK, {
                "pieces": load_catalog(),
                "dataset": get_dataset_stats(),
            })
            return

        if path == "/api/review":
            pid = safe_piece_id(qs.get("piece", ["qosalqa_homr"])[0])
            json_path, _ = review_paths(pid)
            if os.path.isfile(json_path):
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = {"pieceId": pid, "systems": {}, "measures": {}, "notes": {}, "updatedAt": None}
            self._send_json(HTTPStatus.OK, data)
            return

        if path == "/api/report":
            pid = safe_piece_id(qs.get("piece", ["qosalqa_homr"])[0])
            json_path, _ = review_paths(pid)
            payload = {"pieceId": pid, "systems": {}, "measures": {}, "notes": {}}
            if os.path.isfile(json_path):
                with open(json_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            md = build_markdown_report(pid, payload)
            body = md.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/markdown; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path.startswith("/data/"):
            rel = path[len("/data/"):]
            full = os.path.abspath(os.path.join(DATA_DIR, rel))
            if not full.startswith(os.path.abspath(DATA_DIR) + os.sep):
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
            self._send_file(full)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)

        if path == "/api/review":
            pid = safe_piece_id(qs.get("piece", ["qosalqa_homr"])[0])
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
                return
            payload["pieceId"] = pid
            payload["updatedAt"] = datetime.now().isoformat(timespec="seconds")

            json_path, md_path = review_paths(pid)
            tmp_path = json_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, json_path)

            md = build_markdown_report(pid, payload)
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(md)

            self._send_json(HTTPStatus.OK, {
                "ok": True,
                "savedJson": json_path,
                "savedReport": md_path,
                "updatedAt": payload["updatedAt"],
            })
            return

        if path == "/api/check":
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                assert isinstance(payload, dict)
            except Exception as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
                return
            res = save_check(payload, check_set=qs.get("set", [None])[0])
            self._send_json(HTTPStatus.OK if res["ok"] else HTTPStatus.BAD_REQUEST, res)
            return

        if path == "/api/audit":
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                updates = payload["items"]
                assert isinstance(updates, list)
            except Exception as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
                return
            self._send_json(HTTPStatus.OK, save_audit_verdicts(updates))
            return

        if path == "/api/active-learning":
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                updates = payload["items"]
                assert isinstance(updates, list)
            except Exception as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
                return
            self._send_json(HTTPStatus.OK, save_al_verdicts(updates))
            return

        if path == "/api/active-learning/export":
            res = export_al_to_dataset()
            status = HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST
            self._send_json(status, res)
            return

        if path == "/api/export-dataset":
            pid = safe_piece_id(qs.get("piece", ["qosalqa_homr"])[0])
            res = export_verified_to_dataset(pid)
            self._send_json(HTTPStatus.OK, res)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")


def main():
    parser = argparse.ArgumentParser(description="OMR Sheet Music Review Workbench")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), ReviewHandler)
    print(f"OMR Review Workbench listening on http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
