# PLAN.md — Mishkat build plan

Phases are executed in order. Each phase ends with its **verification gate** actually
executed (not asserted), a Conventional Commit, and a rewritten `STATE.md`.

---

## P0 — Scaffold
- [x] Repo layout, `.gitignore` (models/data/indexes/.DS_Store)
- [x] `uv` project, Python 3.12, pinned deps + `uv.lock`
- [x] `CLAUDE.md`, `PLAN.md`, `STATE.md`, `DECISIONS.md`
- [x] `Makefile`, `.pre-commit-config.yaml`, `.env.example`, `LICENSE`
- [x] GitHub Actions CI skeleton (lint → typecheck → test → build → eval-smoke)
- [x] Config (`pydantic-settings`) + structlog logging with trace ids
- **GATE:** `make setup && make lint && make test` pass. ✅

## P1 — Ingestion, Arabic normalization, chunking with provenance
- [x] `arabic.py`: alef/hamza/taa-marbuta/tatweel folding, diacritic stripping,
      Arabic-Indic digit folding, RTL-safe display helpers
- [x] Parsers: PDF (text + OCR fallback), PPTX, DOCX, MD/TXT, audio (faster-whisper)
- [x] Precise provenance: page / slide / `t=mm:ss`, char offsets, bbox for PDF
- [x] Heading-aware chunker, ~600–900 tokens, 15% overlap
- [x] Synthetic bilingual sample corpus generator (`scripts/make_sample_docs.py`)
- **GATE:** CLI ingests `sample_docs/`; unit tests prove page/slide/timestamp accuracy
  on fixtures; Arabic round-trips with no mojibake. ✅

## P2 — Indexing and hybrid retrieval
- [x] bge-m3 embeddings on MPS + e5-small fallback + deterministic test embedder
- [x] LanceDB embedded vector store, persisted at `data/index`
- [x] bm25s lexical index with an Arabic-aware analyzer
- [x] Reciprocal Rank Fusion
- **GATE:** `make index` builds; retrieval CLI returns sane top-5 for 5 AR + 5 EN
  probe queries; per-stage timings printed. ✅

## P3 — Reranking, grounded generation, citations, streaming API
- [x] bge-reranker-v2-m3, batched, `--no-rerank` graceful bypass
- [x] `LLMProvider` ABC + Ollama (default) / OpenAI-compatible / Anthropic
- [x] Grounded prompt with inline `[n]` citation markers, bilingual
- [x] Citation mapping back to exact spans; explicit refusal path
- [x] FastAPI + SSE streaming, `/health`, `/api/debug/trace/{id}`
- **GATE:** `curl` a streaming answer with resolving citations; an unanswerable
  question triggers refusal. ✅

## P4 — Evaluation harness
- [x] Golden dataset ≥60 QA pairs (half AR / half EN) + 10 unanswerables,
      auto-generated from the corpus then self-verified for entailment
- [x] Retrieval metrics: Recall@{1,3,5,10}, MRR, nDCG@10, per-language breakdown
- [x] Answer metrics: groundedness, citation precision, refusal accuracy
- [x] Systems metrics: p50/p95 per stage, peak RSS, index build time, tokens/sec
- [x] Ablation: dense-only / BM25-only / hybrid / hybrid+reranker → md table + chart
- [x] `make eval` → `evals/results/latest.json`, diffed against `baseline.json`
- **GATE:** `make eval` and `make eval-ablation` produce the committed table + chart. ✅

## P5 — Study tools
- [x] Flashcard generation + Anki `.apkg` export (genanki)
- [x] Quiz generation (MCQ + short answer) + auto-grading with feedback
- [x] FSRS scheduler (FSRS-4.5 weights) unit-tested against known vectors
- [x] Mermaid mind map generation
- **GATE:** generated `.apkg` opens validly (zip + SQLite schema asserted);
  FSRS matches reference vectors. ✅

## P6 — Frontend
- [x] React 18 + TS + Vite + Tailwind + shadcn/ui + TanStack Query
- [x] Chat with SSE streaming and citation chips
- [x] Source viewer (react-pdf) with passage highlight
- [x] Library, Flashcards, Quiz, Metrics pages
- [x] Full RTL, AR/EN toggle, dark/light, keyboard shortcuts
- **GATE:** Playwright e2e passes; screenshots in `docs/screenshots/`. ✅

## P7 — Hardening, docs, portfolio artifacts
- [x] README.md + README.ar.md, ARCHITECTURE.md, ADRs, DECISIONS.md
- [x] CONTRIBUTING, CODE_OF_CONDUCT, issue/PR templates, CHANGELOG
- [x] docker-compose (app + ollama), Dockerfile
- [x] Security hygiene: size limits, path-traversal protection, no secrets
- [x] `scripts/record_demo.md`
- **GATE:** fresh-clone simulation into `/tmp` following README verbatim; hostile
  self-review written and every finding fixed. ✅

## P8 — Release
- [x] CHANGELOG finalized, `LINKEDIN.md` with real numbers, tag `v1.0.0`
- **GATE:** final report printed with real benchmark numbers. ✅
