#!/usr/bin/env bash
set -euo pipefail

PORT="${1:-8780}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SERVER="$SCRIPT_DIR/omr_review_app/server.py"

if lsof -iTCP:"$PORT" -sTCP:LISTEN -t >/dev/null 2>&1; then
  echo "OMR Review Workbench already running on http://127.0.0.1:$PORT/"
  if command -v open >/dev/null 2>&1; then open "http://127.0.0.1:$PORT/"; fi
  exit 0
fi

echo "Starting OMR Review Workbench on http://127.0.0.1:$PORT/ ..."
if command -v open >/dev/null 2>&1; then (sleep 1 && open "http://127.0.0.1:$PORT/") & fi
exec python3 "$SERVER" --port "$PORT"
