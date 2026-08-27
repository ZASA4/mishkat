#!/usr/bin/env bash
# Run the API and the web dev server together, and shut both down cleanly on Ctrl-C.
#
# The trap matters: without it, killing the foreground process leaves uvicorn holding
# port 8000, and the next `make dev` fails with an address-in-use error that looks like
# a bug in the app.
set -euo pipefail

cd "$(dirname "$0")/.."

API_HOST="${MISHKAT_API_HOST:-127.0.0.1}"
API_PORT="${MISHKAT_API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-5173}"
export NPM_CONFIG_CACHE="${NPM_CONFIG_CACHE:-$PWD/.npm-cache}"

if [[ ! -x .venv/bin/uvicorn ]]; then
  echo "✗ .venv is missing or incomplete. Run: make setup" >&2
  exit 1
fi

pids=()
cleanup() {
  trap - INT TERM EXIT
  for pid in "${pids[@]:-}"; do
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  echo
  echo "stopped"
}
trap cleanup INT TERM EXIT

echo "→ API   http://${API_HOST}:${API_PORT}   (docs at /docs)"
.venv/bin/uvicorn mishkat.api.app:app --host "$API_HOST" --port "$API_PORT" --reload &
pids+=("$!")

if [[ -f web/package.json ]]; then
  if [[ ! -d web/node_modules ]]; then
    echo "→ installing web dependencies (first run)"
    (cd web && npm install --no-fund --no-audit)
  fi
  echo "→ web   http://localhost:${WEB_PORT}"
  (cd web && npm run dev -- --port "$WEB_PORT") &
  pids+=("$!")
else
  echo "· web/ is not set up yet — running the API only"
fi

wait
