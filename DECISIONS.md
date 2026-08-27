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

### D-011 — Chunks are stored in LanceDB as a JSON payload, not exploded into columns
**Phase:** P2
**Chose:** The LanceDB table has five columns — `chunk_id`, `doc_id`, `language`,
`payload` (the full `Chunk` as JSON) and `vector`. Everything else lives in the payload.
**Rejected:** One column per field, the usual relational shape.
**Why:** `Locator` is a discriminated union over four coordinate families and
`heading_path` is a list; flattening them into columns means the storage schema and the
domain model can drift apart silently, and a drifted schema loses provenance — the one
thing this codebase promises never to lose. Round-tripping the whole model guarantees
that what comes out equals what went in (asserted in `test_index.py`). The three columns
that *do* exist are exactly the ones the product filters on, so nothing needed for a
query is buried inside JSON.

### D-012 — RRF over score normalisation
**Phase:** P2
**Chose:** Reciprocal Rank Fusion with k=60.
**Rejected:** Min-max or z-score normalising BM25 and cosine scores into a weighted sum.
**Why:** A BM25 score is unbounded and corpus-dependent; a cosine similarity is bounded
and model-dependent. Any normalisation between them encodes an assumption about their
distributions that is invalidated by the next corpus, and the weight then has to be
re-tuned per deployment — for a tool people run on their own private notes, that is a
tuning burden that will simply never be paid. RRF uses only ranks, so it has nothing to
calibrate, and its 1/(k+rank) shape means a document must rank well under *more than
one* retriever to win. See `docs/adr/0003`.

### D-013 — `RetrievalMode` is a runtime parameter, not four pipelines
**Phase:** P2
**Chose:** One `HybridRetriever.search()` that takes `mode=dense|bm25|hybrid|hybrid+rerank`.
**Rejected:** Separate retriever classes per ablation arm.
**Why:** The ablation study is the project's headline result, and an ablation that
compares four separate implementations measures the implementations. Sharing one code
path means the only difference between the arms is the thing being ablated. It also
means the ablation exercises the production code, so a regression in `hybrid+rerank`
cannot hide behind a benchmark-only variant.

### D-014 — fp16 cross-encoder on Metal, fp32 on CPU
**Phase:** P2
**Chose:** Load the reranker with `torch_dtype=float16` on MPS/CUDA; full precision on CPU.
**Rejected:** fp32 everywhere; fp16 everywhere.
**Why:** Measured on this M3 Pro over 24 query-passage pairs at 512 tokens: fp16 1.23 s
vs fp32 1.52 s, with scores identical to three decimal places. Reranking is by far the
most expensive stage (p50 1043 ms of a ~1090 ms request), so ~25% off it is the single
largest latency win available. fp16 is *not* requested on CPU, where PyTorch has no
half-precision kernels and it is slower rather than faster.

### D-015 — Lazily resolving `sys.stderr` in the log factory
**Phase:** P2
**Chose:** A `_LateBoundStderr` proxy that looks up `sys.stderr` at write time.
**Rejected:** `PrintLoggerFactory(file=sys.stderr)`, which is what the structlog docs show.
**Why:** Found by a failing test, not by inspection. Binding the stream once means any
later replacement of `sys.stderr` — pytest capture, a redirected CLI, a rotating
supervisor — leaves structlog writing to a closed file and raising
`ValueError: I/O operation on closed file` from inside a log call, i.e. logging takes
down the thing it was supposed to be observing. The proxy costs one attribute lookup per
line. A regression test replaces and closes stderr mid-test.

### D-016 — Prompt the model *in* the answer's language, with a worked example
**Phase:** P3
**Chose:** Two complete system prompts, one English and one Arabic, each stating the
required output language explicitly and each ending with a two-line format exemplar
showing citation markers in place.
**Rejected:** One English system prompt with "answer in the user's language".
**Why:** Measured, not guessed. With a single English system prompt, qwen2.5:7b-q4
answered an Arabic question *in Chinese*, and separately produced fluent Arabic with no
citation markers at all — which the pipeline then had to treat as ungrounded. Writing
the prompt in Arabic fixed the language drift; adding the exemplar fixed the missing
markers (`derived: 0` across every subsequent Arabic test question). Two prompts is
more text to maintain and it is the only thing that worked at this model size.

### D-017 — Recover missing citations by span matching rather than refusing
**Phase:** P3
**Chose:** When the model returns prose with no markers, `attribute_uncited()` matches
each answer sentence against the supplied passages and adds a marker where the overlap
clears 0.40, flagging those citations `derived=True`.
**Rejected:** Treating an uncited answer as ungrounded and refusing.
**Why:** Refusing costs twice — a correct answer is thrown away *and* the refusal-
accuracy metric is corrupted by a false refusal, which is the direction that makes the
system look more honest than it is. Attribution is verification, not invention: a marker
is only added when the passage genuinely contains the sentence's content words. The
`derived` flag exists so the evaluation can report model-written and recovered citations
separately rather than quietly pooling them.

### D-018 — A single deterministic retry on script contamination, never a loop
**Phase:** P3
**Chose:** If more than 1% of an answer's characters come from CJK, Cyrillic, Hangul or
Devanagari, retry once with a corrective instruction and keep whichever attempt is
cleaner.
**Rejected:** Retrying until clean; ignoring it; post-processing the characters out.
**Why:** A quantised 7B model occasionally emits a run of another script mid-sentence —
usually a correct translation of what it meant to say, which makes the failure invisible
to any check based on length or citations. Stripping the characters would leave a
mutilated sentence. A retry loop turns a cosmetic defect into an unbounded latency bug,
and a corrective instruction that fails once will fail five times. One retry, then take
the better of the two.

### D-019 — The trace id is minted in middleware, not in the handler
**Phase:** P3
**Chose:** `TraceHeaderMiddleware` allocates the id and puts it on `request.state`;
handlers pass it into `bind_trace`.
**Rejected:** Reading `current_trace_id()` in the middleware after the handler returns.
**Why:** Found by curl, not by reading. A handler-scoped `bind_trace` has already exited
by the time the middleware sees the response, so the context variable is empty and
`X-Trace-Id` silently goes missing — which defeats the whole point of handing users an
id they can look up. Minting it at the edge guarantees the header and
`/api/debug/trace/{id}` always agree.

### D-020 — Serving source files: containment check plus an extension allow-list
**Phase:** P3
**Chose:** `resolve()` the client-supplied path (collapsing `..` and following symlinks)
and require the result to sit inside `corpus_dir` or `upload_dir`; then require the
extension to be on an allow-list of exactly the formats Mishkat ingests.
**Rejected:** Rejecting paths containing `..`; a deny-list of dangerous extensions.
**Why:** String-level `..` filtering is defeated by encoding and by symlinks, and a
symlink planted inside the corpus is the realistic attack here, not a hand-typed
`../../etc/passwd`. Resolving first and checking containment afterwards handles both,
and is tested against both. The allow-list is the second, independent layer: the
endpoint exists to show a citation's source, so nothing else has any business leaving
the machine. Verified: `../../../etc/passwd`, `/etc/passwd`, `~/.ssh/id_rsa` and a
symlink escape all return 403; `pyproject.toml` returns 403; a `.env` inside the corpus
returns 415.

### D-021 — The eval harness verifies entailment mechanically, never with an LLM judge
**Phase:** P4
**Chose:** Generate candidate questions with the local model, then accept or reject each
one with deterministic checks: every content word of the proposed answer must appear in
the cited span, the question must not lift a six-word phrase from it, and the cited chunk
must be the best match for the answer across the whole corpus.
**Rejected:** An LLM-as-judge entailment check, which is what most RAG eval harnesses do.
**Why:** The only model available offline is the same 7B that generated the questions, and
a system grading its own output is not evidence. Mechanical checks are weaker in principle
and far stronger in practice here: they are reproducible, they cost nothing, and anyone
can re-derive a verdict by re-running a pure function. It is also what lets the dataset be
called *golden* rather than *generated*. Measured pass rate: 63% — 55 of 148 candidates
rejected, with the reason recorded for each in `course-qa-v1.rejected.json`.

### D-022 — A chunk that yields no candidates records a rejection
**Phase:** P4
**Chose:** `_generate_for_chunk` returns `(candidates, failure_reason)`, and the builder
writes a rejection record when a chunk produces nothing.
**Rejected:** Returning an empty list, which is the obvious signature.
**Why:** Found the hard way. The first dataset build came out 14 Arabic / 55 English, and
the cause was invisible: roughly sixteen Arabic chunks returned JSON the parser could not
read, and an empty list leaves no trace anywhere. The skew was the *only* symptom of a
parsing bug. Recording the failure turned a silent data-quality problem into a line in
the rejects file. The fix that followed — an Arabic worked example in the prompt, one
retry, and a tolerant shared parser — moved the split to 40 / 63.

### D-023 — One tolerant JSON parser in `mishkat/jsonparse.py`, not four
**Phase:** P4/P5
**Chose:** A shared `parse_json_objects()` that strips markdown fences, scans for a
*balanced* bracket run, and attempts exactly two repairs (trailing commas, single-quoted
keys).
**Rejected:** A greedy `\[.*\]` regex per call site.
**Why:** Four call sites ask a small model for JSON — flashcards, quizzes, mind maps, the
eval dataset — and each would otherwise reimplement the tolerance with a different set of
bugs. The greedy regex specifically fails on a real observed output: `[{...}] Let me know
[if] you need more` swallows the trailing prose. The repairs are deliberately bounded at
two: silently "fixing" arbitrary malformed output is how you end up with quietly wrong
data. It also removed a layering violation — `mishkat.study` was importing private helpers
from `mishkat_eval`.

### D-024 — The deterministic test provider emits real structured JSON
**Phase:** P5
**Chose:** Extend `EchoProvider` to recognise the flashcard, quiz and mind-map prompt
schemas and return genuine extractive JSON built from the passages it was given.
**Rejected:** Leaving it answer-only and testing the study generators with bespoke fakes.
**Why:** Without it, three whole features — generation, validation, rendering — would be
exercised only against a fake written for the test, so CI would never run the code that
actually ships. With it, the full generate → validate → render path runs on
`ubuntu-latest` with no model and no network, which is the same reason the hashing
embedder exists (D-004). It stays a stand-in for an *external service*, not a mock of
Mishkat's own logic.

### D-025 — Grading is lexical and explainable, not model-scored
**Phase:** P5
**Chose:** Short answers are scored by content-word coverage of the reference answer, and
the feedback names the missing words.
**Rejected:** Asking the LLM to grade the student's answer.
**Why:** A model-assigned grade changes between runs and cannot be explained back to the
person being graded, which is the one thing a study tool must be able to do. Coverage is
cruder, instant, reproducible, and produces feedback of the form "close — you missed:
stability, retrievability", which is actionable. The same reasoning as D-021, applied to
the user-facing side.

### D-026 — Fix the dataset's language skew by generating more Arabic, not by dropping English or moving the threshold
**Phase:** P4
**Chose:** A supplementary generation pass (`build-dataset --only-language ar --append`)
that visits the Arabic chunks carrying the fewest questions first, skips anything already
in the file, and merges the survivors. Result: 93 → 119 answerable, and 62% English →
48.7% English (61 ar / 58 en).
**Rejected:** (a) dropping ~8 English records at random to reach parity; (b) widening
`max_language_skew` from 0.60 to 0.65.
**Why:** Both rejected options make the *check* pass without making the *dataset* better.
Dropping English questions throws away verified ground truth that cost an LLM pass to
produce and shrinks the English sample right when the English numbers are the weaker
ones. Widening the threshold is worse still: it edits the standard to fit the result,
which is the precise failure mode this project's evaluation layer exists to avoid. Adding
data was slower — a 29-chunk pass at roughly a minute per chunk — and it is the only one
of the three that leaves the dataset stronger than it found it.

### D-027 — Report accelerator memory alongside RSS, because RSS alone is wrong on Apple Silicon
**Phase:** P4
**Chose:** `SystemsReport` records process RSS, the Metal/CUDA driver allocation, their
sum, and system-wide usage.
**Rejected:** Reporting `psutil` RSS as "peak memory", which is what the first
implementation did.
**Why:** The first full evaluation run reported **188 MB peak RSS** for a process holding
BGE-M3 and a 568M-parameter cross-encoder. That is not a small number, it is a wrong one:
on Apple Silicon the weights live in unified memory managed by the Metal driver and never
enter the process's resident set. The corrected measurement is 4,984 MB (601 MB RSS +
4,384 MB Metal), which is both true and the only version that lets the 12 GB guardrail
mean anything. A resource number nobody can act on is worse than no number.

### D-028 — A machine-checked guard against README/benchmark drift
**Phase:** P4
**Chose:** `scripts/check_benchmarks.py` re-derives every figure in the README's
`BENCHMARK:*` blocks from `docs/benchmarks/ablation.json` and
`evals/results/baseline.json`, and fails if any disagrees. Wired into `make lint`,
pre-commit and CI.
**Rejected:** Trusting that whoever re-runs the eval remembers to update the README.
**Why:** The headline claim of this project is that its numbers are real and
reproducible. A README table that silently drifts from the data it claims to report
would falsify exactly that claim, and it is the kind of drift nobody notices because
nobody re-reads a table they wrote. Verified in both directions: perturbing groundedness
from 0.828 to 0.928 makes the check exit 1 with the specific mismatch named.

### D-029 — Progress logging with a projected finish, not just a spinner
**Phase:** P4
**Chose:** Both evaluation phases log position, percent, seconds-per-item and an ETA
every ten items.
**Rejected:** Leaving the phases silent, which is what they were.
**Why:** The first `make eval` ran for 22 minutes with no output, and there was no way to
tell a slow run from a hung one — I spent that time diagnosing a hang that was not
happening. A long-running local job that cannot be watched will eventually be killed by
someone who assumes it is stuck. The log now reads
`done=20 of=50 percent=40% per_item_s=15.16 eta_s=455`, which answers the only question
anyone actually has.

### D-030 — The Metrics page imports the committed evaluation JSON directly
**Phase:** P6
**Chose:** `web/src/lib/eval-data.ts` imports `evals/results/baseline.json` and
`docs/benchmarks/ablation.json` through Vite aliases that reach outside `web/`.
**Rejected:** Copying the numbers into the frontend, or serving them from a new API
endpoint.
**Why:** The page's claim is "these are the committed evaluation results". A copy can
drift and would need its own guard; an API endpoint would make the page unable to render
without a running backend, which is wrong for a page whose whole content is static
committed data. Importing the file makes drift impossible by construction — the same
guarantee `check_benchmarks.py` gives the README, obtained here for free.

### D-031 — The e2e suite drives a mocked API, not the real backend
**Phase:** P6
**Chose:** Playwright intercepts `/api/*` and replays a fixed SSE stream.
**Rejected:** Running the real FastAPI server and Ollama in the e2e suite.
**Why:** The real backend needs a 4.7 GB model and ~10 s per answer, which would make
the suite too slow for every commit and — worse — non-deterministic, failing whenever the
model phrased something differently. What these tests own is the *frontend*: SSE frame
parsing across chunk boundaries, citation chips, the source panel, the RTL flip, theme
persistence. A scripted stream exercises all of that deterministically. The real endpoint
has its own coverage in the 579-test Python suite.

### D-032 — The PDF viewer is loaded lazily
**Phase:** P6
**Chose:** `React.lazy` around `SourceViewer`, which pulls in react-pdf and its worker.
**Rejected:** A static import, which is simpler.
**Why:** react-pdf and its worker are the single largest thing in the bundle; a static
import put the initial chunk at 633 kB and triggered Vite's size warning. The viewer is
never on the critical path to a first answer — it opens only when a citation is clicked —
so deferring it takes the initial bundle to 257 kB (80.8 kB gzipped) at the cost of one
`Suspense` boundary.

### D-033 — Three real toolchain traps, recorded so they are not re-debugged
**Phase:** P6
**Chose:** Fixes, each with an explanatory comment at the site.
**Why:** Each cost real time and none produced an error message that named its cause.
- `vitest.config.ts` must not import `@vitejs/plugin-react`: vitest ships a nested copy
  of vite, so the two `Plugin` types are structurally identical and nominally different,
  and `tsc -b` fails with a twenty-line mismatch. The plugin is unnecessary — esbuild
  transforms JSX from `"jsx": "react-jsx"`.
- Playwright's `webServer` does not inherit the shell's `NPM_CONFIG_CACHE`, which this
  machine requires; the resulting failure is the useless `webServer was not able to
  start. Exit code: 2`.
- `vite preview` binds `localhost`, which resolves to `::1` first, while Playwright polls
  `127.0.0.1` — a 180-second timeout with a server visibly running in the log. Fixed with
  `--host 127.0.0.1`.

### D-034 — The API checks index staleness, not just index existence
**Phase:** P7
**Chose:** `AppState.index_status()` calls `index_is_stale()` and every route that needs
the index returns 503 with both model names and `make reindex`.
**Rejected:** Leaving the check in the CLI only, which is where it was.
**Why:** Found by calling `/api/study/*` over HTTP for the first time. An index built by
a different embedding model reached LanceDB and died on
`RuntimeError: lance error: Invalid user input` — a 500 with a traceback and no hint at
the fix. That is the worst possible bug for this codebase in particular: the entire claim
is that a model/dimension mismatch is caught rather than answered with confident nonsense,
and the API was the one surface where it was not. The check already existed; it was simply
in the wrong layer.

### D-035 — `CORPUS` is a real Makefile variable
**Phase:** P7
**Chose:** `CORPUS ?= sample_docs`, used by `make index` and `make dataset`.
**Rejected:** Editing the README to remove the promise.
**Why:** The README documented `make index CORPUS=~/my-course` while the Makefile
hardcoded `--corpus sample_docs`, so the command silently indexed the sample corpus —
wrong output, no error, which is the worst failure shape available. Between deleting a
good promise and making it true, making it true costs one line.

### D-036 — Every figure in LINKEDIN.md is checked against the committed results
**Phase:** P8
**Chose:** Wrote the drafts, then verified all ten quoted numbers programmatically
against `evals/results/baseline.json` and `docs/benchmarks/ablation.json`.
**Rejected:** Writing the numbers from memory of the eval output.
**Why:** The brief said never to use placeholder numbers, and the failure mode is not
inventing a number — it is quoting a real one from an earlier run after the data has
moved. The drafts also lead with the weakest metric (citation precision 0.688) rather
than omitting it, for the same reason the README does: a portfolio post that only lists
strengths is advertising, and any reader who opens the repo finds the number anyway.

### D-037 — CI installs Tesseract rather than skipping the OCR path
**Phase:** post-release
**Chose:** `apt-get install tesseract-ocr tesseract-ocr-ara tesseract-ocr-eng` in both
the `python` and `eval-smoke` jobs, plus a `skipif` so the corpus-integration module
degrades cleanly for a contributor who has not installed it.
**Rejected:** Skipping the OCR-dependent tests in CI, which is the one-line fix.
**Why:** The first CI run failed because the sample corpus deliberately contains a
scanned, text-layer-free Arabic PDF, and `ubuntu-latest` has no Tesseract — so every test
in `test_corpus_integration.py` errored on `EmptyDocumentError`. Skipping them would have
made CI green while leaving OCR of Arabic — a headline capability — verified on exactly
one laptop. That is the shape of unverified claim this project exists to avoid. The
install costs a few seconds per run. The `skipif` is for humans, not CI: `CONTRIBUTING.md`
promises `make test` works, and it now does either way (587 passed with Tesseract,
576 passed + 11 skipped without).

### D-038 — A capability probe must never raise
**Phase:** post-release
**Chose:** `tesseract_available()` catches `subprocess.SubprocessError` alongside
`TesseractNotFoundError` and `OSError`.
**Rejected:** Leaving the narrower except, since `ubuntu-latest` has no Tesseract at all
and would not have hit this path.
**Why:** Found by simulating a *broken* Tesseract rather than an absent one — a binary on
PATH that exits non-zero, which is what a partial install or a missing shared library
looks like. `pytesseract` raises `CalledProcessError`, which is a `SubprocessError` and
not an `OSError`, so it escaped the handler and crashed the parse. A function whose entire
job is answering "is this dependency usable?" defeats itself by raising, and it broke the
invariant that a missing optional dependency degrades the product rather than stopping it.

### D-039 — Correcting a published number, and not force-updating a published tag
**Phase:** post-release
**Chose:** Corrected the test count from 591 to the measured 587 in every mutable
document; left the two commit messages and the `v1.0.0` tag annotation alone.
**Rejected:** Re-pointing the tag so every artefact agrees.
**Why:** The 591 was inferred (579 at the end of P6, plus twelve tests I assumed the new
API cases would produce) rather than read off a run. No tests were lost — the suite has
always had 587. The error is trivial in size and exactly the wrong kind for this project,
so it is recorded in `docs/SELF-REVIEW.md` as a finding rather than quietly patched.
The tag is left as-is because re-pointing a published ref rewrites something others may
already have fetched, and that is the repository owner's call, not a decision to take
unilaterally while tidying.

### D-040 — The evaluator scores only questions whose gold chunk is in the index
**Phase:** post-release
**Chose:** `Evaluator.applicable()` splits the answerable questions by whether their gold
chunk is present, scores only those, and records the excluded count in the results file
and in the printed summary. The baseline diff warns loudly when the two runs skipped
different numbers.
**Rejected:** Regenerating the smoke baseline until the numbers happened to line up.
**Why:** The second CI failure was the `eval-smoke` gate, and the cause was that CI
installs no ML extras, so it cannot transcribe the two audio lectures: its index has 67
chunks where a full local build has 71. Ten of the 119 questions have gold chunks that
simply do not exist there. Scoring them measures the *corpus* rather than the ranking,
and comparing a 71-chunk score against a 67-chunk one and calling the difference a
regression is a false alarm dressed as a metric.

Filtering is the correct behaviour in general, not a CI workaround — any deployment whose
index lags the dataset hits the same thing. The count is surfaced rather than swallowed
because a silently shrinking benchmark is how a score improves without the system doing
so; the diff refuses to present deltas as like-for-like when the question sets differ.

Measured after the fix: 109 of 119 questions scored, nDCG@10 0.8891, gate +0.0%.
The three questions whose gold chunks come from the scanned PDF are left in — Linux and
macOS Tesseract may produce slightly different text and shift those ordinals, but the
worst case is a 0.36% swing against a 3% tolerance, so an exclusion flag would be
machinery bought for nothing.
