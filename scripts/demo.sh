#!/usr/bin/env bash
# One command from a clean checkout to a working demo:
#   sample corpus -> hybrid index -> API + web -> browser.
#
# Every step is skipped if its output already exists, so re-running is fast and safe.
set -euo pipefail

cd "$(dirname "$0")/.."

API_HOST="${MISHKAT_API_HOST:-127.0.0.1}"
API_PORT="${MISHKAT_API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-5173}"
export NPM_CONFIG_CACHE="${NPM_CONFIG_CACHE:-$PWD/.npm-cache}"

step() { printf '\n\033[1;36m▸ %s\033[0m\n' "$1"; }
warn() { printf '\033[1;33m· %s\033[0m\n' "$1"; }
fail() { printf '\033[1;31m✗ %s\033[0m\n' "$1" >&2; exit 1; }

[[ -x .venv/bin/python ]] || fail ".venv is missing. Run: make setup"

step "Checking the LLM provider"
provider="${MISHKAT_LLM_PROVIDER:-ollama}"
if [[ "$provider" == "ollama" ]]; then
  ollama_url="${MISHKAT_OLLAMA_BASE_URL:-http://localhost:11434}"
  ollama_model="${MISHKAT_OLLAMA_MODEL:-qwen2.5:7b-instruct-q4_K_M}"
  if ! curl -fsS -m 5 "${ollama_url}/api/tags" >/dev/null 2>&1; then
    fail "Ollama is not reachable at ${ollama_url}. Start it with: ollama serve"
  fi
  if ! curl -fsS -m 5 "${ollama_url}/api/tags" | grep -q "$ollama_model"; then
    warn "${ollama_model} is not pulled yet — fetching it (~4.7 GB, one time)"
    ollama pull "$ollama_model"
  fi
  echo "  ✓ Ollama at ${ollama_url}, model ${ollama_model}"
else
  echo "  ✓ provider ${provider}"
fi

step "Sample corpus"
if compgen -G "sample_docs/*.md" >/dev/null; then
  echo "  ✓ sample_docs/ already populated ($(ls sample_docs | wc -l | tr -d ' ') files)"
else
  .venv/bin/python scripts/make_sample_docs.py
fi

step "Hybrid index"
if [[ -f data/index/manifest.json ]]; then
  echo "  ✓ index already built — delete data/index to force a rebuild"
else
  warn "first build downloads BGE-M3 (~2.2 GB) and transcribes the sample lectures"
  .venv/bin/python -m mishkat.cli index build --corpus sample_docs
fi
.venv/bin/python -m mishkat.cli index stats

step "Starting the app"
if [[ -f web/package.json ]]; then
  url="http://localhost:${WEB_PORT}"
else
  warn "web/ is not set up yet — opening the API docs instead"
  url="http://${API_HOST}:${API_PORT}/docs"
fi

( sleep 4; command -v open >/dev/null && open "$url" 2>/dev/null || true ) &
echo "  → ${url}"
exec bash scripts/dev.sh
