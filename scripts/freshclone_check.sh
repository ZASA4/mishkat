#!/usr/bin/env bash
# Fresh-clone simulation: clone this repo into a temp directory and follow the README
# quickstart verbatim, to catch the things that only break for someone who is not you —
# a file that was never committed, a path that only works in the original checkout, a
# step that silently depends on state in ~/.
#
# Models are shared from the original checkout via MISHKAT_MODELS_DIR so the check takes
# minutes rather than re-downloading 4.7 GB; everything else starts empty.
set -euo pipefail

origin="$(cd "$(dirname "$0")/.." && pwd)"
target="${1:-$(mktemp -d "${TMPDIR:-/tmp}/mishkat-freshclone.XXXXXX")}"

step() { printf '\n\033[1;36m▸ %s\033[0m\n' "$1"; }
pass() { printf '\033[1;32m  ✓ %s\033[0m\n' "$1"; }
fail() { printf '\033[1;31m  ✗ %s\033[0m\n' "$1" >&2; exit 1; }

step "Cloning $origin → $target"
rm -rf "$target"
git clone --quiet "$origin" "$target"
cd "$target"
pass "cloned at $(git rev-parse --short HEAD)"

step "Checking that committed files are sufficient"
for required in \
  README.md Makefile pyproject.toml uv.lock \
  sample_docs evals/datasets/course-qa-v1.json \
  src/mishkat/cli.py src/mishkat_eval/cli.py
do
  [[ -e "$required" ]] || fail "$required is missing from the clone — it was never committed"
done
pass "every file the quickstart needs is in the repository"

step "Checking that nothing ignored leaked into git"
for forbidden in .venv .models data/index .env; do
  [[ -e "$forbidden" ]] && fail "$forbidden was committed — check .gitignore"
done
pass "no models, indexes, virtualenv or secrets in the clone"

export MISHKAT_MODELS_DIR="$origin/.models"
export NPM_CONFIG_CACHE="$target/.npm-cache"

step "make setup"
make setup >/dev/null || fail "make setup failed"
pass "environment installed"

step "make lint && make typecheck"
make lint >/dev/null || fail "make lint failed on a fresh clone"
make typecheck >/dev/null || fail "make typecheck failed on a fresh clone"
pass "lint and typecheck clean"

step "make test"
make test >/dev/null || fail "make test failed on a fresh clone"
pass "test suite passes"

step "make index"
make index >/dev/null || fail "make index failed"
chunks=$(.venv/bin/python -c "
import sys; sys.path.insert(0,'src')
from mishkat.index.builder import load_manifest
m = load_manifest(); print(m.chunk_count if m else 0)")
[[ "$chunks" -gt 0 ]] || fail "the index built but contains no chunks"
pass "index built with $chunks chunks"

step "Answering a question end to end"
answer=$(.venv/bin/python -m mishkat.cli ask \
  "Why divide by the square root of d_k in scaled dot-product attention?" \
  --no-stream 2>/dev/null | tr -d '\033' | sed 's/\[[0-9;]*m//g')
echo "$answer" | head -20
echo "$answer" | grep -q "\[1\]" || fail "the answer carried no citation marker"
pass "grounded answer with a citation"

step "Result"
pass "fresh clone works end to end"
echo "  clone left at: $target"
echo "  remove it with: rm -rf $target"
