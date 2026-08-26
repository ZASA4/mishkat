# CLAUDE.md — Mishkat project conventions

> Read this first in any new session. It is the contract for how this repo is built.

## What this is

**Mishkat (مشكاة)** is a local-first, privacy-preserving, bilingual (Arabic + English)
study copilot. It ingests course material, indexes it, answers questions with exact
citations, and turns understanding into flashcards, quizzes and an FSRS study plan.

**It runs 100% offline.** No paid API keys exist on the target machine. Ollama is the
default and always-working LLM provider. Any feature that cannot work offline is not
shipped — it is documented in README "Limitations" instead of being faked.

## Repository map

```
src/mishkat/
  config.py            pydantic-settings Settings, env prefix MISHKAT_
  observability.py     structlog setup; trace ids; per-stage timings
  schemas.py           Pydantic v2 domain models (Document, Chunk, Citation, ...)
  arabic.py            Arabic normalization + RTL-safe helpers (pure, no deps)
  tokenization.py      token estimation shared by chunker and budgeter
  ingest/              one parser per format, all returning ParsedDocument
    base.py  pdf.py  pptx.py  docx.py  text.py  audio.py  ocr.py  registry.py
  chunking.py          layout/heading-aware chunking with provenance
  index/
    embeddings.py      bge-m3 (MPS) + e5-small fallback + deterministic test embedder
    vectorstore.py     LanceDB embedded store
    lexical.py         bm25s with an Arabic-aware analyzer
    builder.py         end-to-end index build orchestration
  retrieval/
    rrf.py             Reciprocal Rank Fusion
    hybrid.py          dense + lexical -> RRF -> (optional) rerank
    rerank.py          bge-reranker-v2-m3 with graceful bypass
  llm/                 LLMProvider ABC + ollama / openai_compat / anthropic + factory
  generation/
    prompts.py  answer.py  citations.py
  study/
    flashcards.py  anki.py  quiz.py  fsrs.py  mindmap.py
  api/                 FastAPI app, routers, SSE streaming
  cli.py               `mishkat` Typer CLI
src/mishkat_eval/      the evaluation harness (`mishkat-eval`)
web/                   React 18 + TS + Vite + Tailwind + shadcn/ui frontend
evals/                 golden datasets (committed) + results
docs/                  ARCHITECTURE.md, adr/, benchmarks/, screenshots/
```

## Commands (always via the Makefile)

| Command | What it does |
|---|---|
| `make setup` | uv sync (all extras) + web deps + pre-commit install |
| `make lint` | ruff check + ruff format --check + eslint |
| `make typecheck` | mypy strict on `src/` + `tsc --noEmit` |
| `make test` | pytest with coverage gate (80% on core modules) |
| `make index` | build the LanceDB + BM25 index from `sample_docs/` |
| `make eval` | full eval -> `evals/results/latest.json`, diff vs baseline |
| `make eval-ablation` | 4-way ablation -> `docs/benchmarks/` table + chart |
| `make dev` | run API (`:8000`) and web (`:5173`) together |
| `make demo` | seed sample docs, build index, start everything, open browser |

## Invariants — do not break these

1. **Provenance is never lost.** Every `Chunk` carries `source_path`, `locator`
   (page / slide / `t=mm:ss`), and character offsets into the parsed page text.
   A `Citation` must always resolve back to a real, highlightable span.
2. **Never invent an answer.** If retrieved context does not support an answer the
   model must refuse, in the language of the question. Refusal is a first-class,
   evaluated behaviour (`refusal accuracy` in the eval harness).
3. **Arabic is a first-class citizen, not a translation.** All text entering the index
   passes `arabic.normalize_for_index`. Display text is *never* normalized — we keep
   the original for rendering so diacritics and hamza survive on screen.
4. **Offline by default.** Model loads must have a documented fallback path and must
   never hard-fail the process. Network access is optional at every layer.
5. **No secrets in git.** `.env` is ignored; only `.env.example` is committed.
6. **No stubs.** No `TODO`, `FIXME`, bare `pass` bodies, mocked business logic, or
   commented-out code in `main`. If it is listed as a feature, it runs.
7. **No bare excepts.** Catch specific exceptions, log with structlog, re-raise or
   return an explicit typed error. Ruff rules `BLE`/`TRY` enforce this.
8. **Determinism in tests.** Tests never download models. `MISHKAT_EMBEDDING_MODEL=hash-test`
   selects a deterministic hashing embedder so CI on ubuntu-latest is fast and green.

## Style

- Python 3.12, fully type-annotated, `mypy --strict` clean on `src/`.
- ruff (line length 100) + ruff-format. `make fmt` fixes.
- Pydantic v2 models for every boundary (API, config, eval records).
- structlog everywhere; `bind_trace(...)` at the request boundary. No `print` in `src/`.
- Frontend: functional components, TanStack Query for server state, no class components.
  Tailwind utility classes; shadcn/ui primitives live in `web/src/components/ui`.
- Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `perf:`, `refactor:`).

## Working protocol

- Work in the phases listed in `PLAN.md`. After **every** phase: run the verification
  gate, commit, then rewrite `STATE.md` so a zero-history session can resume instantly.
- Every autonomous judgement call goes in `DECISIONS.md` (append-only) with the
  rejected alternatives and the reason.
- Prove, don't claim: run the code and paste real output into the phase summary.

## Resource guardrails

- Peak RAM budget: **12 GB**. Embedding batch size and reranker batch size are the two
  knobs (`MISHKAT_EMBEDDING_BATCH_SIZE`, `MISHKAT_RERANK_BATCH_SIZE`).
- Never download a model larger than ~5 GB. Models cache under `./.models` (gitignored).
- If a download fails twice, switch to the documented fallback and record it.
