# PLAN.md — Mishkat build plan

Phases run in order. Each ends with its **verification gate** actually executed (not
asserted), a Conventional Commit, and a rewritten `STATE.md`.

**Current position: all phases complete, v1.0.0 tagged.** Every gate below was executed,
not asserted, and its real output is recorded in the phase's commit message.

---

## P0 — Scaffold ✅ (`3567cdd`)
- [x] Repo layout, `.gitignore` (models/data/indexes/.DS_Store)
- [x] `uv` project, Python 3.12, pinned deps + `uv.lock`
- [x] `CLAUDE.md`, `PLAN.md`, `STATE.md`, `DECISIONS.md`
- [x] `Makefile`, `.pre-commit-config.yaml`, `.env.example`, `LICENSE`
- [x] GitHub Actions CI (lint → typecheck → test → build → eval-smoke)
- [x] Config (`pydantic-settings`) + structlog with trace ids and stage timings
- **GATE:** ✅ `make setup && make lint && make test` — 34 tests, 94.95% coverage

## P1 — Ingestion, Arabic normalization, chunking with provenance ✅ (`7c3e517`)
- [x] `arabic.py`: alef/hamza/taa-marbuta/tatweel folding, diacritics, Arabic-Indic
      digits, RTL display helpers, **`repair_pdf_extraction()`** for visual-order PDFs
- [x] Parsers: PDF (text + per-page OCR fallback + bboxes), PPTX, DOCX, MD/TXT, audio
- [x] Precise provenance: page / slide / `t=mm:ss`, char offsets, bbox
- [x] Heading-aware chunker, ~750 tokens, 15% overlap, never spanning a unit
- [x] 15-lecture bilingual corpus generator → 17 files, committed
- **GATE:** ✅ 172 tests, 92.68% coverage; `ingest run sample_docs` → 17 docs, 71 chunks
  (36 en / 35 ar), all four locator kinds, zero mojibake

## P2 — Indexing and hybrid retrieval ✅ (`2558e40`)
- [x] BGE-M3 on MPS + e5-small fallback + deterministic `hash-test` embedder
- [x] LanceDB embedded store, chunk stored as a JSON payload
- [x] bm25s with the bilingual Arabic-aware analyzer
- [x] Reciprocal Rank Fusion (k=60)
- **GATE:** ✅ index builds in 52 s (71 chunks). Probe over 5 AR + 5 EN:
  dense 7/10 @47 ms · bm25 10/10 @11 ms · hybrid 9/10 @47 ms · hybrid+rerank 10/10
  @1043 ms (warm p50). 279 tests, 90.02% coverage

## P3 — Reranking, grounded generation, citations, streaming API ✅ (`1934835`)
- [x] bge-reranker-v2-m3, fp16 on Metal, `NullReranker` bypass
- [x] `LLMProvider` + Ollama (default) / OpenAI-compatible / Anthropic / echo-test
- [x] Bilingual prompts written *in* the answer language, with a citation exemplar
- [x] Citation mapping to exact spans; `attribute_uncited` recovery; refusal path
- [x] FastAPI + SSE, `/health`, `/api/debug/trace/{id}`, guarded `/api/source`
- **GATE:** ✅ curl'd a streaming answer citing chars 114–408; refusal on an
  unanswerable question; trace lookup; 403/415/413 on traversal/extension/size probes.
  397 tests, 89.97% coverage

## P4 — Evaluation harness ✅ (`9468b98`)
- [x] `mishkat_eval` package: dataset, generation + mechanical verification, retrieval
      metrics, answer metrics, systems metrics, runner, ablation, report, CLI
- [x] Golden dataset generated and committed: **103 questions — 93 answerable
      (40 ar / 63 en) + 10 unanswerable**, mean gold ambiguity 1.054, 63% verification
      pass rate, rejects committed alongside
- [x] Language balance fixed by **adding** Arabic questions, not dropping English:
      93 answerable at 62% en → **119 answerable, 61 ar / 58 en (48.7% en)**
- [x] `make eval` → `evals/results/{latest,baseline}.json`
- [x] `make eval-ablation` → `docs/benchmarks/{ablation.md,ablation.png,ablation.json}`
- [x] `evals/results/smoke-baseline.json` for the CI gate (nDCG@10 0.8921, 1.9 s)
- [x] `scripts/check_benchmarks.py` — README numbers machine-checked against the JSON
- **GATE:** ✅ Hybrid+rerank Recall@1 **0.992**, nDCG@10 **0.996**, +14.3 pts over
  dense-only. Answers: groundedness 0.828, citation precision 0.688, refusal 10/10 with
  zero false refusals. CI gate proven to pass unchanged code and exit 1 on a 9.1% drop.

## P5 — Study tools ✅ (`363629b`)
- [x] Flashcards with source attribution + rejection of unsupported cards
- [x] Anki `.apkg` export with stable ids and RTL templates; `validate_package()`
- [x] Quizzes (MCQ + short answer) with distractor validation
- [x] Deterministic grader whose feedback names the missing keywords
- [x] FSRS-4.5 verified against reference behaviour (`R(t=S)=0.9`, w0..w3, spacing
      effect, mean reversion, lapse bound, learning steps)
- [x] Mermaid mind maps with escaping for the characters that break the syntax
- [x] `/api/study/*` routes and `mishkat study *` CLI commands
- [x] All three generators run against real Ollama (qwen2.5:7b-instruct-q4_K_M)
- **GATE:** ✅ 3 source-attributed flashcards → `.apkg` validated by opening its SQLite
  collection (3 notes, 3 cards, 52 KiB); quiz with same-passage distractors; Arabic mind
  map with 5 branches and 6 citations. Found and fixed a Rich markup leak in the process.

## P6 — Frontend ✅ (`ba62b02`)
- [x] React 18 + TS + Vite + Tailwind + TanStack Query
- [x] Chat with SSE streaming and citation chips
- [x] Source viewer (react-pdf, lazily loaded) with the quoted span
- [x] Library, Flashcards, Quiz, and a Metrics page importing the committed eval JSON
- [x] Full RTL, AR/EN toggle, dark/light, keyboard shortcuts
- [x] `scripts/dev.sh`, `scripts/demo.sh`, `scripts/freshclone_check.sh`
- **GATE:** ✅ 28 vitest + **14 Playwright tests pass**; 5 screenshots in
  `docs/screenshots/`. Initial bundle 633 kB → 257 kB by code-splitting the viewer.

## P7 — Hardening, docs, portfolio artifacts ✅ (`82f6f6a`, `dd369ad`)
- [x] `docs/adr/0001`–`0005` (LanceDB, RRF, BGE-M3, FSRS, provider abstraction)
- [x] `DECISIONS.md` — 36 logged decisions (D-001 … D-036)
- [x] `README.md` with real benchmarks, `README.ar.md`, `docs/ARCHITECTURE.md`
- [x] `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`
- [x] `docker-compose.yml` + `Dockerfile` (compose validates; image unbuilt, README says so)
- [x] `scripts/record_demo.md`, `scripts/freshclone_check.sh`
- **GATE:** ✅ fresh clone into `/tmp` ran the README verbatim end to end — setup, lint,
  typecheck, test, index (71 chunks), and a grounded cited answer. Hostile review in
  `docs/SELF-REVIEW.md` found **3 real defects** (stale-index 500, a README-promised flag
  that did not exist, a test that downloaded a model); all three fixed with regression
  tests.

## P8 — Release ✅ (`661324a`)
- [x] `CHANGELOG.md` (Keep a Changelog) with the measured results table
- [x] `LINKEDIN.md` — three drafts, every one of ten figures verified programmatically
      against the committed JSON
- [x] Tagged `v1.0.0`
- **GATE:** ✅ final report printed with real benchmark numbers.
