# Mishkat — one Makefile to rule the whole product.
SHELL := /bin/bash
.DEFAULT_GOAL := help

VENV        := .venv
PY          := $(VENV)/bin/python
UV          := uv
API_HOST    ?= 127.0.0.1
API_PORT    ?= 8000
WEB_PORT    ?= 5173
export NPM_CONFIG_CACHE := $(CURDIR)/.npm-cache

.PHONY: help setup setup-py setup-web fmt lint lint-py lint-web typecheck typecheck-py \
        typecheck-web test test-py test-web test-e2e cov sample-docs index reindex \
        retrieve ask api web dev demo eval eval-smoke eval-ablation screenshots \
        docker-up docker-down clean clean-index freshclone

## ----------------------------------------------------------------------------
## Setup
## ----------------------------------------------------------------------------
setup: setup-py setup-web ## Install everything (Python + web + git hooks)
	@$(VENV)/bin/pre-commit install >/dev/null 2>&1 || true
	@echo "✅ setup complete"

setup-py: ## Install the Python environment (uv, all extras)
	@mkdir -p .npm-cache data .models
	$(UV) sync --all-extras

setup-web: ## Install frontend dependencies
	@mkdir -p .npm-cache
	@if [ -f web/package.json ]; then cd web && npm install --no-fund --no-audit; \
	else echo "· web/ not present yet — skipping"; fi

## ----------------------------------------------------------------------------
## Quality gates
## ----------------------------------------------------------------------------
fmt: ## Auto-format Python + web
	$(VENV)/bin/ruff format src tests scripts
	$(VENV)/bin/ruff check --fix src tests scripts
	@cd web && npm run format --silent || true

lint: lint-py lint-web ## Lint everything

lint-py:
	$(VENV)/bin/ruff check src tests scripts
	$(VENV)/bin/ruff format --check src tests scripts
	$(PY) scripts/check_no_stubs.py
	$(PY) scripts/check_benchmarks.py

lint-web:
	@if [ -d web/node_modules ]; then cd web && npm run lint --silent; \
	else echo "· web deps not installed — run 'make setup-web' (skipping lint-web)"; fi

typecheck: typecheck-py typecheck-web ## Type-check everything

typecheck-py:
	$(VENV)/bin/mypy

typecheck-web:
	@if [ -d web/node_modules ]; then cd web && npm run typecheck --silent; \
	else echo "· web deps not installed — run 'make setup-web' (skipping typecheck-web)"; fi

test: test-py ## Run the Python test suite with the coverage gate

test-py:
	$(VENV)/bin/pytest --cov --cov-report=term-missing --cov-fail-under=80

test-web: ## Run frontend unit tests (vitest)
	@cd web && npm run test --silent

test-e2e: ## Run the Playwright smoke test of the chat flow
	@cd web && npm run test:e2e --silent

cov: ## Coverage report as HTML
	$(VENV)/bin/pytest --cov --cov-report=html
	@echo "open htmlcov/index.html"

## ----------------------------------------------------------------------------
## Pipeline
## ----------------------------------------------------------------------------
sample-docs: ## Generate the synthetic bilingual sample corpus
	$(PY) scripts/make_sample_docs.py

# Point at your own material with: make index CORPUS=~/my-course
CORPUS ?= sample_docs

index: ## Build the hybrid index (override with CORPUS=path/to/your/material)
	$(PY) -m mishkat.cli index build --corpus "$(CORPUS)"

reindex: clean-index index ## Rebuild the index from scratch

retrieve: ## Probe retrieval with the built-in AR/EN query set
	$(PY) -m mishkat.cli retrieve probe

ask: ## Ask one question from the CLI:  make ask Q="ما هو الانتباه الذاتي؟"
	$(PY) -m mishkat.cli ask "$(Q)"

## ----------------------------------------------------------------------------
## Running
## ----------------------------------------------------------------------------
api: ## Run the FastAPI backend
	$(VENV)/bin/uvicorn mishkat.api.app:app --host $(API_HOST) --port $(API_PORT)

web: ## Run the Vite dev server
	@cd web && npm run dev

dev: ## Run backend + frontend together
	@bash scripts/dev.sh

demo: ## One command: seed corpus, build index, launch app, open the browser
	@bash scripts/demo.sh

## ----------------------------------------------------------------------------
## Evaluation
## ----------------------------------------------------------------------------
eval: ## Full eval -> evals/results/latest.json, diffed against baseline.json
	$(PY) -m mishkat_eval.cli run --output evals/results/latest.json \
		--baseline evals/results/baseline.json --answer-sample 40

eval-smoke: ## Fast, model-free eval subset used by CI (fails on >3% nDCG@10 drop)
	$(PY) -m mishkat_eval.cli run --smoke --output evals/results/smoke.json \
		--baseline evals/results/smoke-baseline.json --fail-under-ndcg-drop 0.03

eval-ablation: ## dense vs bm25 vs hybrid vs hybrid+reranker -> docs/benchmarks/
	$(PY) -m mishkat_eval.cli ablation --output docs/benchmarks

dataset: ## Regenerate + self-verify the golden dataset from the corpus
	$(PY) -m mishkat_eval.cli build-dataset --corpus "$(CORPUS)"

screenshots: ## Capture UI screenshots into docs/screenshots/
	@cd web && npm run screenshots --silent

## ----------------------------------------------------------------------------
## Docker
## ----------------------------------------------------------------------------
docker-up: ## Start app + ollama with docker compose
	docker compose up --build -d
	@echo "app: http://localhost:8000   ollama: http://localhost:11434"

docker-down:
	docker compose down

## ----------------------------------------------------------------------------
## Housekeeping
## ----------------------------------------------------------------------------
clean-index: ## Delete the built index only
	rm -rf data/index

clean: ## Delete every generated artifact (keeps models cache)
	rm -rf data/index data/uploads .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
	rm -rf web/dist web/coverage web/test-results web/playwright-report

freshclone: ## Simulate a fresh clone into /tmp and run the quickstart
	@bash scripts/freshclone_check.sh

help: ## Show this help
	@awk 'BEGIN{FS=":.*?## "} /^[a-zA-Z_-]+:.*?## /{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
