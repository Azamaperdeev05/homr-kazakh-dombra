#!/usr/bin/env python3
"""
Shared Google Colab CLI helpers (stdlib only) for reliable long-running GPU jobs:
  - `colab_upload_robust`: chunked uploads with retries and remote reassembly (avoids HTTP 408 timeouts).
  - `run_detached_and_monitor`: launches a remote Python job detached via `nohup` and polls via a
    keepalive kernel cell + file-API status/log downloads so Free Colab WebSocket drops never kill
    a running job.
"""

from __future__ import annotations

import os
import subprocess
import time


def colab_upload_robust(
    session: str,
    local: str,
    remote: str,
    chunk_mb: int = 20,
    retries: int = 4,
) -> None:
    """
    Upload a file to a Colab VM in chunks with retries, then join it there.
    Always cleans up local temporary chunk and join scripts.
    """
    size = os.path.getsize(local)
    chunk = chunk_mb * 1024 * 1024
    parts: list[tuple[str, str]] = []
    temp_locals: list[str] = []
    join_py: str | None = None

    try:
        if size <= chunk:
            parts = [(local, remote)]
        else:
            with open(local, "rb") as src:
                idx = 0
                while True:
                    data = src.read(chunk)
                    if not data:
                        break
                    part_local = f"{local}.part{idx:03d}"
                    with open(part_local, "wb") as dst:
                        dst.write(data)
                    temp_locals.append(part_local)
                    parts.append((part_local, f"{remote}.part{idx:03d}"))
                    idx += 1

        for part_local, part_remote in parts:
            for attempt in range(1, retries + 1):
                res = subprocess.run(
                    ["colab", "upload", "-s", session, part_local, part_remote],
                    check=False,
                )
                if res.returncode == 0:
                    break
                print(
                    f"[upload] {os.path.basename(part_local)} failed (attempt {attempt}/{retries}), retrying...",
                    flush=True,
                )
                time.sleep(10 * attempt)
            else:
                raise RuntimeError(f"Upload of {part_local} failed after {retries} attempts")

        if len(parts) > 1:
            join_py = f"{local}.join.py"
            with open(join_py, "w", encoding="utf-8") as f:
                f.write(
                    "import glob, os\n"
                    f"parts = sorted(glob.glob({remote!r} + '.part*'))\n"
                    f"with open({remote!r}, 'wb') as out:\n"
                    "    for p in parts:\n"
                    "        with open(p, 'rb') as inp:\n"
                    "            out.write(inp.read())\n"
                    "        os.remove(p)\n"
                    f"print('JOINED', len(parts), os.path.getsize({remote!r}), flush=True)\n"
                )
            subprocess.run(["colab", "exec", "-s", session, "--timeout", "300", "-f", join_py], check=True)
    finally:
        for p in temp_locals:
            if os.path.exists(p):
                os.remove(p)
        if join_py and os.path.exists(join_py):
            os.remove(join_py)


def run_detached_and_monitor(
    session: str,
    remote_job_py: str,
    log_remote: str,
    rc_remote: str,
    timeout_sec: int,
    label: str,
    scratch_dir: str,
    extra_log_remotes: tuple[str, ...] = (),
    poll_sec: int = 60,
    max_consec_failures: int = 6,
) -> None:
    """
    Launch `remote_job_py` detached on a Colab VM via nohup and monitor until `rc_remote` exists.
    Sends a lightweight keepalive cell every poll interval so Free Colab does not reclaim the runtime.
    """
    os.makedirs(scratch_dir, exist_ok=True)
    detach_local = os.path.join(scratch_dir, f"_colab_detach_{label}.py")
    keepalive_local = os.path.join(scratch_dir, f"_colab_keepalive_{label}.py")
    log_local = os.path.join(scratch_dir, f"_colab_{label}.log")
    rc_local = os.path.join(scratch_dir, f"_colab_rc_{label}.txt")
    rc_basename = os.path.basename(rc_remote)
    runner_remote = f"/content/run_detached_{label}.sh"
    stale_files = (rc_remote, log_remote, *extra_log_remotes)

    try:
        with open(detach_local, "w", encoding="utf-8") as df:
            df.write(
                "import os, subprocess\n"
                f"for stale in {stale_files!r}:\n"
                "    if os.path.exists(stale): os.remove(stale)\n"
                f"runner = {runner_remote!r}\n"
                "with open(runner, 'w', encoding='utf-8') as rf:\n"
                "    rf.write('#!/usr/bin/env bash\\n')\n"
                "    rf.write('set -o pipefail\\n')\n"
                f"    rf.write('python3 -u {remote_job_py} > {log_remote} 2>&1\\n')\n"
                f"    rf.write('echo $? > {rc_remote}\\n')\n"
                "os.chmod(runner, 0o755)\n"
                "subprocess.Popen(['nohup', runner], stdin=subprocess.DEVNULL, "
                "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
                f"print('DETACHED_{label.upper()}_LAUNCHED', flush=True)\n"
            )
        subprocess.run(["colab", "exec", "-s", session, "--timeout", "120", "-f", detach_local], check=True)

        with open(keepalive_local, "w", encoding="utf-8") as kf:
            kf.write("print('keepalive', flush=True)\n")

        print(
            f"[monitor:{label}] Detached job running on '{session}' — polling every {poll_sec}s "
            f"(keepalive + file-API status, timeout={timeout_sec}s)...",
            flush=True,
        )
        t_start = time.time()
        consec_failures = 0
        log_candidates = (log_remote, *extra_log_remotes)

        while True:
            time.sleep(poll_sec)
            elapsed = int(time.time() - t_start)
            if elapsed > timeout_sec:
                raise TimeoutError(f"Detached job '{label}' exceeded timeout of {timeout_sec}s")

            try:
                subprocess.run(
                    ["colab", "exec", "-s", session, "--timeout", "30", "-f", keepalive_local],
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
            except subprocess.TimeoutExpired:
                pass

            try:
                ls = subprocess.run(
                    ["colab", "ls", "-s", session, "/content"],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
            except subprocess.TimeoutExpired:
                ls = None

            if ls is None or ls.returncode != 0:
                consec_failures += 1
                print(
                    f"[{elapsed//60:02d}m{elapsed%60:02d}s] [{label}] heartbeat warning "
                    f"({consec_failures}/{max_consec_failures})",
                    flush=True,
                )
                if consec_failures >= max_consec_failures:
                    raise RuntimeError(
                        f"Colab session '{session}' lost after {max_consec_failures} consecutive heartbeat failures."
                    )
                continue

            consec_failures = 0
            done = rc_basename in ls.stdout
            last = ""
            for remote_log in log_candidates:
                try:
                    dl = subprocess.run(
                        ["colab", "download", "-s", session, remote_log, log_local],
                        capture_output=True,
                        text=True,
                        timeout=180,
                    )
                except subprocess.TimeoutExpired:
                    continue
                if dl.returncode == 0 and os.path.isfile(log_local):
                    text = open(log_local, "r", encoding="utf-8", errors="replace").read().replace("\r", "\n")
                    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                    prefix = f"[{os.path.basename(remote_log)}] " if remote_log != log_remote else ""
                    last = prefix + (lines[-1][:150] if lines else "")
                    break

            rc_str = ""
            if done:
                try:
                    dl_rc = subprocess.run(
                        ["colab", "download", "-s", session, rc_remote, rc_local],
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    if dl_rc.returncode == 0 and os.path.isfile(rc_local):
                        rc_str = open(rc_local, "r", encoding="utf-8").read().strip()
                except subprocess.TimeoutExpired:
                    rc_str = ""

            print(
                f"[{elapsed//60:02d}m{elapsed%60:02d}s] [{label}] HB_STATUS "
                f"done={int(done and rc_str != '')} rc={rc_str} | {last}",
                flush=True,
            )
            if done and rc_str != "":
                if os.path.isfile(log_local):
                    tail = (
                        open(log_local, "r", encoding="utf-8", errors="replace")
                        .read()
                        .replace("\r", "\n")
                        .splitlines()[-40:]
                    )
                    print(f"\n=== COLAB {label.upper()} LOG TAIL ===\n" + "\n".join(tail), flush=True)
                if int(rc_str or "1") != 0:
                    raise RuntimeError(f"Detached job '{label}' exited with code {rc_str}")
                break
    finally:
        for tmp_p in (detach_local, keepalive_local, log_local, rc_local):
            if os.path.exists(tmp_p):
                os.remove(tmp_p)
