# STATE.md — resume point

> Rewritten at the end of every phase. If you are a new session with zero history,
> read `CLAUDE.md`, then this file, then run the "next command".

**Last updated:** end of P1
**Branch:** `main` · **Working tree:** clean after the P1 commit

---

## Where the build is

| Phase | Status |
|---|---|
| P0 Scaffold | ✅ done |
| P1 Ingestion + Arabic + chunking | ✅ done |
| P2 Indexing + hybrid retrieval | ⏭ next |
| P3 Rerank + generation + streaming API | ⬜ |
| P4 Eval harness + ablation | ⬜ |
| P5 Study tools | ⬜ |
| P6 Frontend | ⬜ |
| P7 Hardening + docs | ⬜ |
| P8 Release | ⬜ |

## What exists and is verified

**P0** — uv project on CPython 3.12.14 (torch 2.13, **MPS available**), `Settings`,
structlog + `bind_trace`/`stage`/`TraceRegistry`, Pydantic v2 domain models,
`scripts/check_no_stubs.py`, Makefile, pre-commit, CI, templates, MIT licence.

**P1** —
- `arabic.py` — normalization (alef/hamza/taa-marbuta/alef-maqsura/tatweel/diacritics/
  Arabic-Indic digits), bilingual BM25 analyzer with AR+EN stopwords, RTL display
  helpers, **and `repair_pdf_extraction()`** which recovers logical Arabic from PDFs
  storing shaped glyphs in visual order (join-form order detection + Unicode
  decomposition table of 731 presentation forms).
- `tokenization.py` — script-calibrated token estimation (Arabic 2.6 chars/token vs
  Latin 4.1), sentence splitting with offsets.
- `ingest/` — PDF (text layer + per-page OCR fallback + bounding boxes), PPTX (reading
  order, tables, speaker notes), DOCX (heading-delimited sections), MD/TXT (ATX +
  Setext headings, code fences, front matter), audio (faster-whisper `small` int8,
  per-segment timestamps), plus `ParserRegistry` that collects failures without
  aborting a directory.
- `chunking.py` — sentence-aligned packing to `chunk_target_tokens` with 15% tail
  overlap; **chunks never span a unit** (see DECISIONS D-008).
- `scripts/corpus_content.py` + `scripts/make_sample_docs.py` — a 15-lecture bilingual
  ML course (8 EN / 7 AR) rendered to 17 files, committed to the repo.
- `cli.py` — `mishkat ingest run <path>`.

### P1 gate output (real)

```
$ make lint         → All checks passed! (src, tests, scripts)
$ make typecheck    → Success: no issues found in 24 source files
$ python scripts/check_no_stubs.py → ✓ no stubs, TODOs, or commented-out code
$ make test         → 172 passed · Total coverage: 92.68% (gate 80%)

$ python -m mishkat.cli ingest run sample_docs
  Ingested 17 document(s) · total chunks: 71
  09_muaalajat_allugha_alarabiya.pdf   pdf +ocr   ar   2 units   OCR'd
  10/11 audio                          audio      en/ar          timestamp locators
  chunk languages: 36 en / 35 ar
  locator kinds:   40 section, 17 slide, 10 page, 4 timestamp
```

## Known issues / open threads

- `web/` is empty until P6; `make lint`/`make typecheck` print a skip line for it.
- `scripts/dev.sh`, `scripts/demo.sh`, `scripts/freshclone_check.sh` are referenced by
  the Makefile but are written in P6/P7.
- `README.md` is a placeholder until P7.
- `evals/results/baseline.json` does not exist yet; it is created in P4.
- `repair_pdf_extraction` cannot place a neutral punctuation mark that sits between an
  Arabic run and a Latin run (bidi is not injective). Documented in the docstring and
  destined for README "Limitations".

## Exact next command

```bash
cd /Users/nourhant/Dev/mishkat
# P2: embeddings (bge-m3 on MPS) + LanceDB + bm25s + RRF
make index && make retrieve
```
