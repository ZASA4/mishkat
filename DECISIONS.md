# DECISIONS.md

An append-only log of every judgement call made autonomously while building Mishkat,
with the alternatives that were rejected and why. Formal, long-lived architectural
decisions also get a numbered ADR in [`docs/adr/`](docs/adr/); this file is the
running narrative, including the small calls that never warrant an ADR.

Format: `### D-NNN — <decision>` · **Phase** · **Chose** / **Rejected** / **Why**.

---

### D-001 — Build on `main` in the user's checkout rather than an isolated worktree
**Phase:** P0
**Chose:** Commit directly to `main` in `/Users/nourhant/Dev/mishkat`.
**Rejected:** A `.claude/worktrees/` branch.
**Why:** The repository was empty (no commits) and created specifically for this build,
so there was nothing to protect from clobbering, and a worktree would have left the
deliverable outside the directory the user will actually open. The task also asks for a
`v1.0.0` tag and push commands, both of which target `main`.

### D-002 — Python 3.12, not 3.13/3.14
**Phase:** P0
**Chose:** Pin `requires-python = ">=3.12,<3.13"`; `uv` installs CPython 3.12.14.
**Rejected:** The system's Python 3.14.
**Why:** The ML stack (`torch`, `sentence-transformers`, `faster-whisper`, `lancedb`)
has the widest, best-tested wheel coverage on 3.12 for `arm64` macOS. Newer runtimes
would have meant source builds and a fragile setup, which contradicts the "≤ 3 commands
to quickstart" goal.

### D-003 — Heavy ML dependencies live in an optional `ml` extra
**Phase:** P0
**Chose:** `torch`, `sentence-transformers`, `transformers` and `faster-whisper` are in
`[project.optional-dependencies].ml`; the base install is light.
**Rejected:** One flat dependency list.
**Why:** GitHub Actions on `ubuntu-latest` must stay fast and must never download a
2 GB checkpoint. Splitting the extras lets CI run the *entire* ingestion → chunking →
BM25 → RRF → citation pipeline with a deterministic embedder, while the developer
machine gets the real models via `uv sync --all-extras`.

### D-004 — A deterministic `hash-test` embedder instead of mocking retrieval in tests
**Phase:** P0
**Chose:** `MISHKAT_EMBEDDING_MODEL=hash-test` selects a real, deterministic hashing
embedder (character n-gram → fixed-dimension vector) implementing the same interface.
**Rejected:** `unittest.mock` on the retriever; skipping retrieval tests in CI.
**Why:** Mocking the retriever would mean CI never executes the code that actually
breaks — fusion, ranking, citation mapping. A degenerate-but-real embedder keeps every
line of the pipeline under test and keeps the eval harness runnable on a machine with
no models, which is what makes the CI nDCG regression gate possible at all.

### D-005 — `structlog` with a bounded in-memory trace registry
**Phase:** P0
**Chose:** An LRU of the last 256 traces in-process, exposed at `/api/debug/trace/{id}`.
**Rejected:** OpenTelemetry + a collector; writing traces to disk.
**Why:** The product is explicitly local-first and single-user. OTel would add a daemon
and a network dependency to a tool whose selling point is that it needs neither. A
bounded ring buffer gives the same debugging payoff — per-stage timings for the request
you just made — at zero operational cost, and the memory ceiling is fixed.

### D-006 — Mechanical enforcement of the "no stubs" rule
**Phase:** P0
**Chose:** `scripts/check_no_stubs.py` — an AST pass that rejects `TODO`/`FIXME` markers,
placeholder function bodies, and commented-out code — wired into pre-commit and CI.
**Rejected:** Trusting review; a `grep` for "TODO".
**Why:** "Every feature listed is a feature that runs" is only a real guarantee if a
machine checks it. `grep` cannot tell a stub body from a real one; the AST pass can, and
it correctly exempts `@abstractmethod` and `Protocol` members, which legitimately have
empty bodies.

### D-007 — Arabic in the sample corpus lives in formats that round-trip losslessly; Arabic PDFs are covered via a *scanned* PDF + an extraction-repair pass
**Phase:** P1
**Chose:** Generate Arabic sample material as PPTX / DOCX / Markdown / audio (all of which
store logical Unicode), plus one deliberately **scanned** (image-only) Arabic PDF that
exercises the OCR path and yields correct logical text *with word bounding boxes*.
Separately, implement `arabic.repair_pdf_extraction()` in the PDF parser to handle the
real-world case of Arabic PDFs whose text layer is presentation forms in visual order.
**Rejected:** (a) Generating Arabic PDFs with PyMuPDF `insert_htmlbox`; (b) generating
them with headless Chrome `--print-to-pdf`.
**Why:** Both rejected options were measured, not assumed. `insert_htmlbox` produced
Arabic presentation forms with broken ligature mappings
(`الانتباه` → `ﺍƾ\x06ﻧﺘﺒﺎﻩ`). Chrome produced logical text but destroyed the lam-alef
ligature (`الانتباه` → `االنتباه`, and with some fonts `النتباه` — a *lost* character)
and moved sentence-final punctuation to the start of the line. Both corruptions are
lossy, so a golden dataset built on them would have had unrecoverable ground truth and
every Arabic eval number would have been measuring a font bug rather than the retriever.
Using a scanned PDF instead is both honest and strictly harder: Tesseract with `ara`
returns correct logical Unicode plus word boxes, so Arabic citations still open a PDF
page with the passage highlighted. The repair pass ships anyway, with unit tests over
synthetic presentation-form input, because users *will* feed Mishkat such PDFs.

### D-008 — A chunk never spans two units
**Phase:** P1
**Chose:** Chunk boundaries are hard at page, slide, section and transcript-window
edges. A chunk's `[char_start, char_end)` always indexes into exactly one unit's text.
**Rejected:** Sliding a fixed token window across the whole document, which is what most
RAG tutorials do.
**Why:** A chunk that straddles pages 4 and 5 cannot be cited precisely, cannot be
highlighted in the viewer, and cannot be scored by the eval harness — the ground-truth
span would have to name two locations. Sliding windows retrieve marginally better on
long prose and are strictly worse for everything Mishkat is actually for. The retrieval
cost of hard boundaries is paid back two ways: the document title and heading trail are
prepended to the embedded text (`chunking.embedding_text`), so a 60-token slide still
has context to match against, and neighbouring chunks are pulled in at answer time.

### D-009 — Word-level OCR boxes rather than page-level text
**Phase:** P1
**Chose:** OCR goes through Tesseract's TSV output, keeping every word's confidence and
bounding box, then groups words into lines using Tesseract's own block/paragraph/line
numbering.
**Rejected:** `pytesseract.image_to_string`, which is one line of code.
**Why:** Citation highlighting is a headline feature, and it must work for Arabic. A
scanned Arabic page is exactly the case where a naive pipeline can only say "somewhere
on page 3". Keeping the boxes means an OCR'd Arabic citation opens the page with the
passage outlined, identically to a born-digital PDF. The confidence values also give a
principled noise filter (words below 35 are dropped) instead of a regex guess.

### D-010 — The sample corpus is a real 15-lecture course, not three toy files
**Phase:** P1
**Chose:** 15 lectures (8 English, 7 Arabic) written as genuine machine-learning
material with checkable facts, rendered into 17 files across every supported format,
producing 71 chunks split 36/35 between the languages.
**Rejected:** A handful of short synthetic documents.
**Why:** The evaluation is the centrepiece of this project, and an eval over 10 chunks
is not an evaluation — Recall@10 would be 100% by construction and the ablation would
show nothing. 71 chunks makes retrieval genuinely contested, the near-perfect language
balance means the per-language breakdown compares like with like, and writing the
Arabic lectures as original Arabic (rather than translations of the English ones) stops
a cross-lingual model from scoring well by matching an English twin.
