# STATE.md — resume point

> Rewritten at the end of every phase. If you are a new session with zero history,
> read `CLAUDE.md`, then this file, then run the "next command".

**Last updated:** end of P0
**Branch:** `main` · **Working tree:** clean after the P0 commit

---

## Where the build is

| Phase | Status |
|---|---|
| P0 Scaffold | ✅ done |
| P1 Ingestion + Arabic + chunking | ⏭ next |
| P2 Indexing + hybrid retrieval | ⬜ |
| P3 Rerank + generation + streaming API | ⬜ |
| P4 Eval harness + ablation | ⬜ |
| P5 Study tools | ⬜ |
| P6 Frontend | ⬜ |
| P7 Hardening + docs | ⬜ |
| P8 Release | ⬜ |

## What exists and is verified

- `uv` project on CPython 3.12.14; `uv sync --all-extras` installs torch 2.13
  (**MPS available: true**), sentence-transformers 5.7, lancedb 0.25.3, bm25s,
  PyMuPDF, python-pptx, python-docx, faster-whisper, genanki, FastAPI 0.115.
- `src/mishkat/config.py` — `Settings` (pydantic-settings, `MISHKAT_` prefix), derived
  paths, `hash-test` embedder sentinel. Every default works offline.
- `src/mishkat/observability.py` — structlog, `bind_trace()`, `stage()` timing, bounded
  `TraceRegistry` (LRU 256) that `/api/debug/trace/{id}` will read from.
- `src/mishkat/schemas.py` — the provenance contract: `Locator`, `ParsedDocument`,
  `Chunk`, `Citation`, `Answer`, plus study models and FSRS `Rating`/`ScheduledCard`.
- `scripts/check_no_stubs.py` — AST enforcement of the no-stub rule.
- `Makefile`, `.pre-commit-config.yaml`, `.env.example`, CI workflow, issue/PR templates.

### P0 gate output (real)

```
$ make lint       → All checks passed! · 17 files already formatted
$ make typecheck  → Success: no issues found in 12 source files
$ make test       → 34 passed in 0.16s · Total coverage: 94.95% (gate 80%)
```

## Known issues / open threads

- `web/` is empty until P6; `make lint`/`make typecheck` print a skip line for it.
- `scripts/dev.sh`, `scripts/demo.sh`, `scripts/freshclone_check.sh` are referenced by
  the Makefile but are written in P6/P7.
- `README.md` is a placeholder until P7.
- `evals/results/baseline.json` does not exist yet; it is created in P4.

## Exact next command

```bash
cd /Users/nourhant/Dev/mishkat
# P1: Arabic normalization, parsers, chunking, synthetic corpus
make sample-docs && .venv/bin/python -m mishkat.cli ingest sample_docs
```
