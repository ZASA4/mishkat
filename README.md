<div align="center">

# Mishkat · مشكاة

**Ask your own course material. Get answers you can check.**

A local-first, bilingual (Arabic + English) study copilot. Everything — parsing, OCR,
transcription, embeddings, reranking, generation — runs on your machine. No API key, no
account, no upload.

[Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [How it works](#how-it-works) ·
[Limitations](#limitations) · [العربية](README.ar.md)

</div>

---

![Mishkat answering a question with a citation open](docs/screenshots/01-chat-citation.png)

> **Demo recording.** `scripts/record_demo.md` is a 45-second click-by-click script,
> including what to say. Record it once and drop the GIF above this line.

## The problem

A student's material is a folder of mismatched files: English slides, Arabic lecture
notes, a scanned handout, a recording of the tutorial they missed. Search across it is
`Cmd-F`, one file at a time. Ask a chatbot instead and you get a fluent paragraph with no
way to tell whether it came from your lecture or from the model's imagination.

Mishkat answers the question **and shows you the sentence it came from** — the page, the
slide, the second of audio — so checking takes one click instead of an afternoon.

And it treats Arabic as a first-class language rather than a translation target: correct
normalisation, correct RTL, a scanned Arabic PDF that becomes searchable *and*
citable, and answers written in the language you asked in.

## Quickstart

Three commands. You need [uv](https://docs.astral.sh/uv/) and
[Ollama](https://ollama.com), and about 5 GB of disk for models.

```bash
make setup                                   # Python 3.12 env + web deps + git hooks
ollama pull qwen2.5:7b-instruct-q4_K_M       # the default local model
make demo                                    # sample corpus → index → app → browser
```

`make demo` is idempotent: it seeds a 15-lecture bilingual sample course, builds the
hybrid index, starts the API and the web app, and opens your browser. Point it at your
own folder with `make index CORPUS=~/my-course` when you are ready.

Ask something in either language. Every claim in the answer carries a citation chip;
clicking it opens the source at the exact page, slide or timestamp with the passage
highlighted.

## Benchmarks

Everything below was measured on the machine named in the table by running
`make eval` and `make eval-ablation` in this repository. Nothing here is estimated, and
the commands that produced it are the commands you can run.

### Retrieval ablation

Four configurations, the same 119 questions, the same corpus, **the same code path** —
only the ablated component changes.

<!-- BENCHMARK:ABLATION:START -->
| Configuration | Recall@1 | Recall@3 | Recall@5 | nDCG@10 | MRR | nDCG@10 (ar) | nDCG@10 (en) | p50 latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense only (BGE-M3) | 0.849 | 0.958 | 0.992 | 0.933 | 0.911 | 0.922 | 0.946 | 31 ms | 44 ms |
| BM25 only | 0.908 | 0.983 | 0.992 | 0.959 | 0.947 | 0.937 | 0.981 | 15 ms | 17 ms |
| Hybrid (RRF) | 0.941 | 0.992 | 1.000 | 0.974 | 0.966 | 0.968 | 0.981 | 41 ms | 54 ms |
| **Hybrid + reranker** | 0.992 | 1.000 | 1.000 | **0.996** | 0.994 | 1.000 | 0.991 | 965 ms | 1066 ms |
<!-- BENCHMARK:ABLATION:END -->

![Retrieval ablation](docs/benchmarks/ablation.png)

**Hybrid retrieval plus a cross-encoder recovers 14.3 points of Recall@1 over dense
retrieval alone** (0.849 → 0.992), and it costs 965 ms instead of 31 ms. Whether that
trade is worth it depends on the query: it is invisible next to a 10-second generation
step, and it would be intolerable in an autocomplete.

Two results worth reading carefully rather than skimming:

- **BM25 beats dense retrieval here** (0.908 vs 0.849 Recall@1). That is partly real —
  students ask about `beta-2 = 0.999` and named methods, which is BM25's home ground —
  and partly an artefact of how the questions were made. See
  [honest caveats](#honest-caveats-about-these-numbers).
- **Arabic scores at or above English on every arm.** That is the point of the project,
  and it is not free: it comes from normalising Arabic before both indexing and
  querying, from a multilingual embedding space, and from an OCR path that produces
  logical-order Unicode instead of mojibake.

### Answer quality

Measured over a 40-question stratified sample plus all 10 unanswerable questions,
with `hybrid+rerank` retrieval and `qwen2.5:7b-instruct-q4_K_M`.

<!-- BENCHMARK:ANSWERS:START -->
| Metric | Score | What it means |
|---|---:|---|
| Groundedness | **0.828** | Share of the answer's content words present in the retrieved context |
| Citation precision | **0.688** | Share of citations whose span actually supports the claim attached to it |
| Citation recall | **0.850** | Share of answers that cited the dataset's gold chunk |
| Refusal accuracy | **1.000** | 10 of 10 unanswerable questions correctly declined |
| False refusals | **0** (0.0%) | Answerable questions wrongly declined |
| Derived citations | **0.0%** | Markers recovered by span matching because the model omitted them |
<!-- BENCHMARK:ANSWERS:END -->

**Citation precision of 0.688 is the weakest number in this repository, and it is the
one that matters most.** It means roughly one citation in three points at a plausible
neighbouring passage rather than the one the claim came from. The answer is usually
still correct; the pointer is not. That is a 7B-model limitation, it is measured rather
than hidden, and improving it is the first item on the roadmap.

Refusal accuracy of 1.000 with zero false refusals is the number that makes the rest
usable: the system declines when the corpus cannot answer, and it does not decline when
it can.

### Systems

<!-- BENCHMARK:SYSTEMS:START -->
| | |
|---|---|
| Machine | Apple M3 Pro · 18 GB unified memory · Metal (MPS) |
| Peak memory | **4,984 MB** (601 MB process RSS + 4,384 MB Metal) |
| Index build | 52.3 s for 71 chunks from 17 documents |
| Retrieval p50 / p95 | 1,024 ms / 15,639 ms end-to-end · reranking 975 ms / 1,653 ms |
| Dense search p50 | 43 ms |
| BM25 search p50 | 0.8 ms |
| Generation | 4.3 tok/s · 10.5 s p50 per answer |
| Full eval wall clock | 808.7 s for 119 retrieval + 50 answer evaluations |
<!-- BENCHMARK:SYSTEMS:END -->

Peak memory is process RSS **plus** the Metal driver's allocation. On Apple Silicon,
model weights live in unified memory and never appear in process RSS — an earlier run of
this same harness reported "188 MB peak" while holding two transformer models, which is
not a small number but a wrong one. The 4,984 MB figure is the honest one, and it sits
inside the project's 12 GB budget.

Generation dominates end-to-end latency: 10.5 s of a ~11.5 s answer is the 7B model
producing tokens at 4.3 tok/s. Retrieval, including the cross-encoder, is under a second.

### Honest caveats about these numbers

A benchmark you cannot argue with is a benchmark that is hiding something.

1. **The question set is easier than real questions.** Questions were generated from the
   corpus and then verified by requiring the gold chunk to be the corpus-wide best
   lexical match for the answer. That verification is what makes the ground truth
   trustworthy, and it also tilts the set toward questions BM25 can find. Real student
   questions are vaguer, and every number here would be lower on them.
2. **71 chunks is a small corpus.** Retrieval over a semester of material would be
   harder. Recall@5 reaching 1.000 says as much about the corpus size as about the
   retriever.
3. **The answer metrics are lexical, not semantic.** Groundedness and citation precision
   are content-word overlap, not entailment judged by a model. That is deliberate — the
   only model available offline is the same 7B that wrote the answers, and a system
   grading its own output is not evidence — but it means a correct paraphrase can score
   below a clumsy quotation.
4. **One machine, one run.** No error bars. Latency in particular varied by roughly 10×
   between a quiet machine and one under memory pressure.

Reproduce all of it:

```bash
make eval            # → evals/results/latest.json, diffed against the committed baseline
make eval-ablation   # → docs/benchmarks/{ablation.md,ablation.png,ablation.json}
```

## How it works

```mermaid
flowchart LR
    A[["PDF · PPTX · DOCX<br/>MD · audio"]] --> B["Parse<br/><small>+ OCR fallback<br/>+ Arabic repair</small>"]
    B --> C["Chunk<br/><small>never spans a page</small>"]
    C --> D[("LanceDB<br/>BGE-M3")]
    C --> E[("BM25<br/>Arabic analyzer")]
    Q(["Question<br/>ar / en"]) --> D & E
    D --> F["RRF<br/><small>k=60</small>"]
    E --> F
    F --> G["Cross-encoder<br/>rerank"]
    G --> H["Grounded answer<br/><small>+ exact-span citations</small>"]
    G --> I["Flashcards · Quiz<br/>Mind map · FSRS"]
    H -.-> J{{"Refuse if the<br/>context cannot<br/>support it"}}

    style D fill:#e8f4ef,stroke:#1f7a6c
    style E fill:#e8f4ef,stroke:#1f7a6c
    style H fill:#eef4fb,stroke:#2c5f8a
    style J fill:#fdf0ee,stroke:#c0533f
```

Full detail in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); the reasoning behind each
non-obvious choice is in [`docs/adr/`](docs/adr/), and every autonomous judgement call
made while building it is logged in [`DECISIONS.md`](DECISIONS.md).
[`docs/SELF-REVIEW.md`](docs/SELF-REVIEW.md) is a hostile read of the finished repository —
six defects found and fixed, eight weaknesses accepted and stated.

### What it ingests

| Format | Cited as | Notes |
|---|---|---|
| PDF, born-digital | `p. 12` + highlight box | PyMuPDF text blocks |
| PDF, scanned | `p. 12` + highlight box | Tesseract with word boxes; Arabic and English |
| PPTX | `slide 7` | Reading order, tables, speaker notes |
| DOCX | section heading | A `.docx` has no pages; inventing one would be a lie |
| Markdown / text | section heading | ATX + Setext, code fences skipped |
| Audio (mp3/m4a/wav) | `04:07` | faster-whisper, per-segment timestamps |

### The interface

<table>
<tr>
<td width="50%"><img src="docs/screenshots/02-chat-arabic-rtl.png" alt="The same interface in Arabic, laid out right to left"></td>
<td width="50%"><img src="docs/screenshots/03-library.png" alt="The library, showing which documents were OCR'd"></td>
</tr>
<tr>
<td colspan="2"><img src="docs/screenshots/04-metrics.png" alt="The metrics page, rendering the committed evaluation results"></td>
</tr>
</table>

Chat with streaming answers and citation chips that open the source at the exact page,
slide or timestamp; a library view showing what is indexed and which files were OCR'd; a
flashcard reviewer with FSRS grading; a quiz view with per-question feedback; and a
Metrics page that **imports the committed evaluation JSON directly**, so it cannot drift
from the numbers in this README. Full RTL with an AR/EN toggle, dark mode, and keyboard
shortcuts (`c` `l` `f` `q` `m` to navigate, `⌘K` to focus, `⌘↵` to send, `d` theme,
`a` language).

### Study tools

Flashcards (exported as a real Anki `.apkg` with stable ids, so re-exporting updates
rather than duplicates), quizzes with MCQ and short answer, deterministic grading whose
feedback names the words you missed, Mermaid mind maps, and an FSRS-4.5 scheduler
implemented in-repo and tested against the published reference behaviour.

## Design tradeoffs

| Decision | Why | What it costs | ADR |
|---|---|---|---|
| RRF over score normalisation | Nothing to calibrate; correct on any corpus | Discards how confident a retriever was | [0002](docs/adr/0002-hybrid-retrieval-with-reciprocal-rank-fusion.md) |
| BGE-M3 for embeddings | One vector space for both languages; no instruction prefix to forget | 2.2 GB, ~2.5 GB resident | [0003](docs/adr/0003-bge-m3-for-arabic-english-retrieval.md) |
| Embedded LanceDB | Zero setup; filters push down; no server | Younger API than the alternatives | [0001](docs/adr/0001-lancedb-as-the-vector-store.md) |
| A chunk never spans a page | Every citation stays highlightable | Slightly worse retrieval on long prose | [D-008](DECISIONS.md) |
| FSRS implemented in-repo | Testable against reference vectors | ~120 lines to maintain | [0004](docs/adr/0004-fsrs-for-spaced-repetition.md) |
| No LLM judge in the eval | A model grading itself is not evidence | Lexical metrics miss paraphrase | [D-021](DECISIONS.md) |
| Provider abstraction | CI runs the real pipeline; bigger models drop in | Four streaming formats to maintain | [0005](docs/adr/0005-an-llm-provider-abstraction.md) |

## Limitations

Stated plainly, because a portfolio project that only lists strengths is advertising.

- **Citation precision is 0.688.** One citation in three points at a neighbouring
  passage. Measured, reported, and top of the roadmap.
- **Generation is slow.** 4.3 tok/s on an M3 Pro means ~10 s per answer. That is the
  cost of a 7B model running locally; a bigger machine or an OpenAI-compatible endpoint
  fixes it without a code change.
- **Arabic PDF repair cannot place every punctuation mark.** The Unicode bidi algorithm
  is not injective, so a full stop sitting between an Arabic run and a Latin word may
  land on the wrong side. Letters and word order are always recovered.
- **Prompts are tuned for a 7B model.** The citation exemplar and the explicit
  writing-system constraint exist because qwen2.5:7b needed them. A frontier model would
  do slightly better without them.
- **FSRS uses the published default weights**, not weights fitted to you. Real FSRS
  deployments re-optimise after a few hundred reviews; Mishkat does not yet.
- **No authentication.** It binds to `127.0.0.1` and is a single-user local tool. See
  [`SECURITY.md`](SECURITY.md).
- **The Docker image is unverified.** The `Dockerfile` and `docker-compose.yml` are
  written and the compose file validates, but no Docker daemon was available on the
  build machine, so the image has never been built. Treat it as untested.

## Roadmap

1. **Raise citation precision.** Constrain generation to quote before it cites, and
   verify each marker against its span before the answer is shown rather than after.
2. **Incremental indexing.** Re-index only what changed instead of the whole corpus.
3. **Per-user FSRS weights** after enough review history exists to fit them.
4. **Harder eval questions** — adversarial and multi-hop, to stop Recall@5 saturating.
5. **Table and figure extraction** from PDFs, currently flattened to text.

## Project layout

```
src/mishkat/        the product      — ingest, index, retrieval, generation, study, API
src/mishkat_eval/   the harness      — dataset, metrics, ablation, reporting
evals/datasets/     129 verified questions + every rejected candidate and why
docs/benchmarks/    the table, the chart and the raw JSON behind them
docs/adr/           why each non-obvious decision was made
web/                React 18 + TypeScript + Vite + Tailwind frontend
```

## Development

```bash
make lint typecheck test    # ruff · mypy --strict · pytest with an 80% coverage gate
make dev                    # API on :8000, web on :5173
make freshclone             # clone into /tmp and follow this README verbatim
```

CI runs lint → typecheck → test → build → e2e → an eval smoke subset that **fails the
build if nDCG@10 drops more than 3%** against the committed baseline. It runs on
`ubuntu-latest` with no models: a deterministic hashing embedder and a deterministic
extractive LLM stand-in exercise the real pipeline end to end. Measured locally, that
subset builds the index in 33.9 s and evaluates 119 questions in 1.9 s.

## Licence

MIT — see [`LICENSE`](LICENSE).
