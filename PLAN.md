# PLAN.md — Mishkat build plan

Phases run in order. Each ends with its **verification gate** actually executed (not
asserted), a Conventional Commit, and a rewritten `STATE.md`.

**Current position:** P0–P3 complete. P4 and P5 are code-complete and tested but their
live gates have not been run. Work stopped here on user request — see `STATE.md` for
the exact resume command.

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

## P4 — Evaluation harness 🟡 code complete, gate NOT run
- [x] `mishkat_eval` package: dataset, generation + mechanical verification, retrieval
      metrics, answer metrics, systems metrics, runner, ablation, report, CLI
- [x] Golden dataset generated and committed: **103 questions — 93 answerable
      (40 ar / 63 en) + 10 unanswerable**, mean gold ambiguity 1.054, 63% verification
      pass rate, rejects committed alongside
- [ ] **Fix the one failing integrity check** — English is 62% of answerable questions
      against a 60% threshold. Preferred fix: a supplementary Arabic-only generation
      pass (`--only-language ar --append`). See `STATE.md`.
- [ ] **Run `make eval`** → `evals/results/latest.json`, then promote to `baseline.json`
- [ ] **Run `make eval-ablation`** → `docs/benchmarks/{ablation.md,ablation.png,ablation.json}`
- [ ] Generate `evals/results/smoke-baseline.json` with the `hash-test` embedder so the
      CI regression gate has something to compare against
- **GATE (not yet met):** `make eval` and `make eval-ablation` produce the committed
  table and chart, and CI fails on a >3% nDCG@10 drop

## P5 — Study tools 🟡 code complete + unit-tested, live gate NOT run
- [x] Flashcards with source attribution + rejection of unsupported cards
- [x] Anki `.apkg` export with stable ids and RTL templates; `validate_package()`
- [x] Quizzes (MCQ + short answer) with distractor validation
- [x] Deterministic grader whose feedback names the missing keywords
- [x] FSRS-4.5 verified against reference behaviour (`R(t=S)=0.9`, w0..w3, spacing
      effect, mean reversion, lapse bound, learning steps)
- [x] Mermaid mind maps with escaping for the characters that break the syntax
- [x] `/api/study/*` routes and `mishkat study *` CLI commands
- [ ] **Run each generator against the real Ollama model** and paste the output —
      including an exported `.apkg` validated by `validate_package`
- **GATE (partially met):** `.apkg` validity and FSRS vectors are proven by tests;
  the live end-to-end run against qwen2.5 has not been done

## P6 — Frontend ⬜ not started
- [ ] React 18 + TS + Vite + Tailwind + shadcn/ui + TanStack Query (`web/` is empty)
- [ ] Chat with SSE streaming and citation chips
- [ ] Source viewer (react-pdf) with passage highlight
- [ ] Library, Flashcards, Quiz, Metrics pages
- [ ] Full RTL, AR/EN toggle, dark/light, keyboard shortcuts
- [ ] `scripts/dev.sh` and `scripts/demo.sh` (referenced by the Makefile, absent)
- **GATE:** Playwright e2e passes; screenshots in `docs/screenshots/`

## P7 — Hardening, docs, portfolio artifacts 🟡 ADRs only
- [x] `docs/adr/0001`–`0005` (LanceDB, RRF, BGE-M3, FSRS, provider abstraction)
- [x] `DECISIONS.md` — 20 logged decisions (D-001 … D-020)
- [ ] `README.md` (still a placeholder), `README.ar.md`, `docs/ARCHITECTURE.md`
- [ ] `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`
- [ ] `docker-compose.yml` + `Dockerfile`
- [ ] `scripts/record_demo.md`, `scripts/freshclone_check.sh`
- **GATE:** fresh-clone simulation into `/tmp` following the README verbatim; hostile
  self-review written and every finding fixed

## P8 — Release ⬜ not started
- [ ] CHANGELOG finalized, `LINKEDIN.md` with **real** numbers, tag `v1.0.0`
- **GATE:** final report printed with real benchmark numbers
