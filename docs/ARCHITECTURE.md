# Architecture

Mishkat turns a folder of course material into an answer you can check. This document
follows a single question through the system and explains why each stage is built the
way it is. Decisions that needed weighing have their own ADR in [`adr/`](adr/); the
running log of smaller judgement calls is in [`../DECISIONS.md`](../DECISIONS.md).

---

## The shape of the whole thing

```mermaid
flowchart TB
    subgraph ingest["① Ingest — runs once per file"]
        F[["PDF · PPTX · DOCX<br/>MD · TXT · audio"]]
        P["Parsers<br/><small>one per format</small>"]
        O["OCR fallback<br/><small>per page, with word boxes</small>"]
        R["Arabic repair<br/><small>visual-order PDFs</small>"]
        C["Chunker<br/><small>never spans a unit</small>"]
        F --> P --> C
        P -. "page has &lt; 64 chars" .-> O --> C
        P -. "shaped glyphs" .-> R --> C
    end

    subgraph index["② Index — runs on `make index`"]
        E["BGE-M3<br/><small>1024-d, on Metal</small>"]
        L[("LanceDB<br/><small>vectors + JSON payload</small>")]
        B[("BM25<br/><small>Arabic-aware analyzer</small>")]
        C --> E --> L
        C --> B
    end

    subgraph query["③ Query — runs per question"]
        Q(["Question<br/>ar or en"])
        D["Dense search"]
        X["Lexical search"]
        RRF["Reciprocal Rank Fusion<br/><small>k = 60</small>"]
        RR["Cross-encoder rerank<br/><small>fp16, bypassable</small>"]
        Q --> D & X
        L --> D --> RRF
        B --> X --> RRF
        RRF --> RR
    end

    subgraph answer["④ Answer"]
        PR["Prompt<br/><small>written in the answer's language</small>"]
        LLM["LLMProvider<br/><small>Ollama by default</small>"]
        CIT["Citation resolution<br/><small>marker → exact span</small>"]
        REF{"Supported by<br/>the context?"}
        A(["Grounded answer<br/>+ citations"])
        N(["Explicit refusal"])
        RR --> PR --> LLM --> CIT --> REF
        REF -- yes --> A
        REF -- no --> N
    end

    subgraph study["⑤ Study tools"]
        FC["Flashcards → .apkg"]
        QZ["Quiz + grading"]
        MM["Mermaid mind map"]
        FS["FSRS scheduler"]
        RR --> FC & QZ & MM
        FC --> FS
    end

    subgraph eval["⑥ Evaluation — mishkat-eval"]
        GD[["Golden dataset<br/><small>mechanically verified</small>"]]
        MET["Retrieval · answer · systems<br/>metrics + 4-way ablation"]
        GD --> MET
        RR -.-> MET
        CIT -.-> MET
    end

    style ingest fill:#f6f9fc,stroke:#c7d5e0
    style index fill:#f4f9f6,stroke:#bcd9c8
    style query fill:#fdf7f0,stroke:#e4cfb4
    style answer fill:#f8f5fd,stroke:#d4c8e8
    style study fill:#fdf5f7,stroke:#e8c8d4
    style eval fill:#f5f8fa,stroke:#c2d3dd
```

---

## ① Ingestion — where provenance is created

Everything downstream depends on one thing being true here: **a chunk always knows
exactly where it came from.** Not "which file" — which page, which slide, which second
of audio, and which character range of that unit's text.

Each parser returns a `ParsedDocument` of `ParsedUnit`s, where a unit is the smallest
addressable location in that format:

| format | unit | locator | how it is obtained |
|---|---|---|---|
| PDF (born-digital) | page | `p. 4` + bounding box | PyMuPDF text blocks |
| PDF (scanned) | page | `p. 4` + bounding box | Tesseract TSV, word boxes rescaled from 200 dpi to points |
| PPTX | slide | `slide 3` | python-pptx, shapes sorted top-to-bottom |
| DOCX | section | heading text | real heading styles |
| MD / TXT | section | heading text | ATX + Setext headings, code fences skipped |
| audio | transcript window | `04:07` | faster-whisper segments grouped to ~60 s |

Three details in this stage are load-bearing.

**OCR decides per page, not per file.** A page yielding fewer than
`ocr_min_chars_per_page` characters is rasterised and OCR'd; its neighbours are not. A
mixed PDF — born-digital report, photocopied appendix — gets the right treatment on both.
OCR goes through Tesseract's TSV output rather than `image_to_string`, so every word
keeps its box and its confidence. That is what lets a citation into a *scanned Arabic
page* still open the PDF with the passage outlined (ADR-adjacent: `DECISIONS.md` D-009).

**Arabic PDFs are repaired on the way in.** Many Arabic PDFs store shaped presentation
forms in visual order; extracted naively they are mojibake. `arabic.repair_pdf_extraction`
detects the storage order from the glyphs' own join forms — a word written logically opens
with an `<initial>` form and closes with a `<final>` one — reverses the run when it is
visual, and maps 731 presentation forms back to base letters using Unicode's own
decomposition data. Text with no presentation forms is returned untouched, so it is safe
to run on every page.

**Chunks never span a unit** (D-008). A chunk that straddled pages 4 and 5 could not be
cited precisely, highlighted, or scored. The retrieval cost of hard boundaries is paid
back by prefixing the document title and heading trail to the embedded text, so a
60-token slide still has context to match against.

### The two Arabic normalisation forms

This is the single most common way an Arabic pipeline goes wrong, so it is worth being
explicit. Every chunk carries **two** strings:

- `text` — the display form. Original characters, diacritics intact. This is what the UI
  renders and what a citation quotes.
- `normalized_text` — alef/hamza/taa-marbuta/alef-maqsura folded, tatweel and diacritics
  stripped, Arabic-Indic digits folded to ASCII. This is what BM25 indexes.

Normalise for *matching*, never for *display*. Folding what the user reads destroys the
diacritics that disambiguate the word.

---

## ② Indexing

`make index` runs ingest → chunk → embed → persist and writes a **manifest** recording
the embedding model, its dimension, and the chunking parameters. `index_is_stale()`
refuses to query an index built by a different model. This is a correctness guard, not a
convenience: querying a 1024-dimensional BGE-M3 index with 384-dimensional vectors is not
an error any library catches — it returns confident nonsense.

- **Vectors** live in embedded LanceDB (ADR 0001). Each row is the vector plus the whole
  `Chunk` serialised as JSON, so storage cannot drift from the domain model.
- **Lexical** is bm25s (Lucene k1=1.5, b=0.75) over `arabic.analyze` — the same
  normalisation and the same bilingual stopword list the query goes through. Indexing raw
  Arabic would make `الطَّالِب` and `الطالب` different terms.

---

## ③ Retrieval

Dense and lexical retrieval fail in **complementary** ways, and both failures matter for
student questions (ADR 0002):

- Dense handles paraphrase and cross-language matching, and fails on the rare tokens
  students ask about most concretely — `beta-2 = 0.999`, `nDCG@10`, a lecturer's surname.
- BM25 is exact on those and useless when question and passage share no vocabulary,
  which in a bilingual corpus is most of the time.

They are fused by **rank**, not score. A BM25 score is unbounded and corpus-dependent; a
cosine similarity is bounded and model-dependent; any normalisation between them encodes
an assumption the next corpus invalidates. RRF discards magnitude and keeps position:

```
score(d) = Σ over retrievers of  1 / (60 + rank(d))
```

A cross-encoder then reranks the top candidates. It is far more accurate than a
bi-encoder because query and passage attend to each other, and far too expensive to
pre-compute — hence the standard two-stage shape. It runs fp16 on Metal and degrades to
`NullReranker` if it cannot load, so a failed model load makes the product *worse* rather
than *broken*.

All four configurations — dense, BM25, hybrid, hybrid+rerank — are the **same code path**
with a different `RetrievalMode` (D-013). That is what makes the ablation in
[`benchmarks/`](benchmarks/) a measurement of the method rather than of four
implementations.

---

## ④ Generation

The prompt is written **in the language of the answer**, not in English with a
"reply in the user's language" instruction. That is not stylistic: with a single English
system prompt, qwen2.5:7b-q4 answered an Arabic question in Chinese, and separately
produced fluent Arabic with no citation markers at all (D-016). Two full prompts, each
ending with a worked citation example, fixed both.

Citations resolve to **spans, not chunks**. The sentence carrying each `[n]` marker is
scored against the cited passage and the best contiguous run of sentences wins, so a
citation chip opens the source at the right lines. Markers are parsed in every shape a
small model emits — `[1]`, `[1][3]`, `[1، 3]`, Arabic-Indic digits — out-of-range markers
are dropped rather than guessed at, and survivors are renumbered `1..n`.

Two safety behaviours are first-class rather than incidental:

- **Refusal.** If retrieval returns nothing above the floor, the engine refuses without
  calling the model at all. If the model itself refuses, that is detected by comparing
  against the exact refusal sentence the prompt supplied — in normalised space, so a
  stray diacritic cannot turn a refusal into an apparent answer.
- **Attribution recovery.** When the model returns prose with no markers, each sentence
  is matched against the supplied passages and given a marker where the overlap clears a
  threshold, flagged `derived=True` (D-017). Refusing there would throw away a correct
  answer *and* corrupt the refusal-accuracy metric in the flattering direction.

---

## ⑤ Study tools

Flashcards, quizzes and mind maps all follow the same shape: retrieve passages, ask the
model for structured JSON, then **validate against the source** before showing anything.
A card whose back is not supported by its passage is dropped; an MCQ with duplicated
options or an "all of the above" escape hatch is rejected.

Grading is deliberately lexical (D-025). A model-assigned grade changes between runs and
cannot be explained back to the student; content-word coverage is cruder, instant,
reproducible, and produces feedback of the form *"close — you missed: stability,
retrievability"*.

Scheduling is FSRS-4.5, implemented in-repo (ADR 0004) so it can be tested against the
published reference behaviour rather than trusted.

---

## ⑥ Evaluation

The harness is the reason to believe any of the above. Its design constraint is that
**no LLM judges anything** (D-021). The only model available offline is the same 7B that
produced the answers, and a system grading its own output is not evidence.

- The golden dataset is generated by the model, then each question is accepted or
  rejected by deterministic checks: every content word of the answer must appear in the
  cited span, the question must not lift a six-word phrase from it, and the cited chunk
  must be the corpus-wide best match. Rejections are committed alongside, so the
  generator's own pass rate is auditable.
- Retrieval metrics: Recall@{1,3,5,10}, MRR, nDCG@10, broken down per language.
- Answer metrics: groundedness, citation precision (is the cited span the one the claim
  actually came from?), citation recall, refusal accuracy, false-refusal rate.
- Systems metrics: per-stage p50/p95, peak RSS, index build time, tokens/sec — always
  reported with the machine they were measured on, because a latency number without
  hardware attached means nothing.

Results and the four-way ablation live in [`benchmarks/`](benchmarks/).

---

## Cross-cutting

**Configuration** is one `pydantic-settings` object with the `MISHKAT_` prefix. Every
value has a working offline default; the product runs with no `.env` at all.

**Observability.** Every request gets a trace id, minted in middleware so the response
header and the trace registry always agree (D-019). Each pipeline stage records its
duration into that trace, and `/api/debug/trace/{id}` turns "that felt slow" into a
stage breakdown.

**Offline by default.** Every model load has a documented fallback chain and none of them
can take the process down: BGE-M3 → multilingual-e5-small → deterministic hashing
embedder; cross-encoder → bypass; Ollama → an explicit, actionable error.

**Testing.** `MISHKAT_EMBEDDING_MODEL=hash-test` and `MISHKAT_LLM_PROVIDER=echo-test`
select deterministic, download-free implementations of the embedder and the LLM. They are
not mocks of Mishkat's logic — they are real, if crude, implementations of the external
services, which is what lets CI exercise ingestion, fusion, ranking, citation mapping,
refusal, SSE framing and the study generators end to end on a runner with no models and
no network.
