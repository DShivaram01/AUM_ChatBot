#!/usr/bin/env bash
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export AUM_API_URL="${AUM_API_URL:-http://127.0.0.1:${AUM_API_PORT:-8000}}"
LOG="$ROOT/logs/api_server.log"

notify() { command -v notify-send >/dev/null && notify-send "AUM Chatbot" "$1"; return 0; }
fail() {
  notify "$1"
  command -v zenity >/dev/null && zenity --error --title="AUM Chatbot" --text="$1" 2>/dev/null
  echo "$1" >&2
  exit 1
}
healthy() { curl -s --max-time 2 "$AUM_API_URL/api/health" | grep -q '"status":"ok"'; }

if ! healthy; then
  mkdir -p "$ROOT/logs"
  notify "Starting the chatbot server. The first start can take a minute."
  nohup bash "$ROOT/scripts/run_api.sh" >"$LOG" 2>&1 &
  server_pid=$!
  for _ in $(seq 1 300); do
    healthy && break
    kill -0 "$server_pid" 2>/dev/null || fail "The chatbot server stopped while starting. Details: $LOG"
    sleep 1
  done
  healthy || fail "The chatbot server did not become ready within 5 minutes. Details: $LOG"
fi

exec bash "$ROOT/scripts/run_desktop_dev.sh"
