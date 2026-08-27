# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Nothing yet. See the [roadmap](README.md#roadmap) for what is planned.

## [1.0.0] — 2026-08-27

First release. A local-first, bilingual (Arabic + English) study copilot that answers
from your own course material with citations that resolve to an exact page, slide or
timestamp.

### Added

**Ingestion**
- PDF parsing with per-page OCR fallback, so a mixed document gets the right treatment
  page by page. OCR goes through Tesseract's TSV output, keeping word bounding boxes and
  confidences, which is what lets a scanned Arabic page be cited as precisely as a
  born-digital one.
- PPTX (geometric reading order, tables, speaker notes), DOCX (heading-delimited
  sections), Markdown/text (ATX + Setext, fenced code skipped, YAML front matter), and
  audio transcription via faster-whisper with per-segment timestamps.
- `repair_pdf_extraction()`: recovers logical Arabic from PDFs that store shaped glyphs
  in visual order, detecting the storage order from the glyphs' own join forms and
  de-shaping through a 731-entry Unicode decomposition table.
- Arabic normalisation for matching only — alef/hamza/taa-marbuta/alef-maqsura folding,
  diacritics, tatweel, Arabic-Indic digits — with display text left untouched.
- Chunking that never spans a page, slide or section, so every citation stays
  highlightable.

**Retrieval**
- BGE-M3 embeddings on Metal, with a documented fallback chain to multilingual-e5-small
  and finally to a deterministic hashing embedder.
- Embedded LanceDB vector store; chunks stored as a JSON payload of the whole domain
  model so storage cannot drift from it.
- BM25 over a bilingual, Arabic-aware analyzer.
- Reciprocal Rank Fusion (k=60) and a fp16 cross-encoder reranker with a graceful bypass.
- All four configurations reachable through one code path via `RetrievalMode`.

**Generation**
- `LLMProvider` abstraction with Ollama (default), OpenAI-compatible, Anthropic and a
  deterministic offline provider used by CI.
- Prompts written *in* the answer's language, each with a citation-format exemplar and an
  explicit writing-system constraint.
- Citations resolved to exact character spans, renumbered contiguously, with recovery by
  span matching when the model omits markers.
- Explicit refusal when the retrieved context cannot support an answer.
- FastAPI with SSE streaming, `/health`, and `/api/debug/trace/{id}` for per-stage timings.

**Study tools**
- Flashcards with source attribution, rejected if unsupported by their passage.
- Anki `.apkg` export with content-derived stable ids, so re-exporting updates rather
  than duplicates, and real RTL card templates.
- Quizzes (MCQ + short answer) with distractor validation, and a deterministic grader
  whose feedback names the missing keywords.
- FSRS-4.5 scheduler implemented in-repo and tested against published reference
  behaviour.
- Mermaid mind maps with escaping for the characters that silently break the syntax.

**Evaluation**
- `mishkat-eval`: a golden dataset of 129 questions (119 answerable, 61 ar / 58 en, plus
  10 unanswerable), each mechanically verified for entailment — no LLM judge anywhere.
- Retrieval metrics (Recall@k, MRR, nDCG@10, per language), answer metrics
  (groundedness, citation precision and recall, refusal accuracy), and systems metrics
  (per-stage latency, peak memory including accelerator allocation, throughput).
- A four-way ablation published as a table and a chart in `docs/benchmarks/`.
- `scripts/check_benchmarks.py`, which fails the build if the README's numbers disagree
  with the committed results.

**Frontend**
- React 18 + TypeScript + Vite + Tailwind. Chat with SSE streaming and citation chips
  that open the source at the exact location; library; flashcard review; quiz; and a
  Metrics page that imports the committed evaluation JSON directly.
- Full RTL with an AR/EN toggle, dark mode, and keyboard shortcuts.

### Measured

On an Apple M3 Pro with 18 GB of unified memory, over 119 verified questions:

| Configuration | Recall@1 | nDCG@10 | p50 latency |
|---|---:|---:|---:|
| Dense only (BGE-M3) | 0.849 | 0.933 | 31 ms |
| BM25 only | 0.908 | 0.959 | 15 ms |
| Hybrid (RRF) | 0.941 | 0.974 | 41 ms |
| **Hybrid + reranker** | **0.992** | **0.996** | 965 ms |

Answer quality: groundedness 0.828, citation precision 0.688, citation recall 0.850,
refusal accuracy 1.000 (10/10) with zero false refusals. Peak memory 4,984 MB.
Generation 4.3 tok/s.

### Known limitations

Citation precision of 0.688 means roughly one citation in three points at a neighbouring
passage. The question set is easier than real student questions. The Docker image has
never been built. See [Limitations](README.md#limitations) and
[`docs/SELF-REVIEW.md`](docs/SELF-REVIEW.md) for the full list.

[Unreleased]: https://github.com/ZASA4/mishkat/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/ZASA4/mishkat/releases/tag/v1.0.0
