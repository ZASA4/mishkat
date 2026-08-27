# Contributing to Mishkat

Thanks for wanting to help. This document is short because most of the rules are
enforced by machines — read [`CLAUDE.md`](CLAUDE.md) for the full conventions and let
`pre-commit` catch the rest.

## Setup

```bash
git clone <your fork>
cd mishkat
make setup          # uv sync --all-extras + web deps + git hooks
make index          # builds the sample index (~1 min after models are cached)
make test
```

The first `make index` downloads BGE-M3 (~2.2 GB) into `./.models`. Nothing is
downloaded during `make test` — the suite runs on a deterministic embedder and a
deterministic LLM stand-in.

## Before you open a pull request

```bash
make fmt            # ruff format + ruff --fix + prettier
make lint typecheck test
```

If you touched ingestion, chunking, retrieval or the prompts, also run:

```bash
make eval           # writes evals/results/latest.json and diffs against baseline.json
```

and put the nDCG@10 delta in the PR description. A drop greater than 3% fails CI, and a
drop smaller than that still needs a sentence explaining it.

## The four rules that are not negotiable

1. **Provenance is never lost.** Every chunk keeps its file, its locator (page / slide /
   timestamp) and its character offsets. Every citation must resolve to a real,
   highlightable span. If a change makes a citation less precise, it is not an
   optimisation.
2. **Never invent an answer.** When the retrieved context does not support an answer, the
   system refuses — in the language of the question. Refusal accuracy is a measured
   metric, not a nice-to-have.
3. **Arabic is a first-class citizen.** Normalise for matching, never for display. If you
   add a code path that touches text, ask what it does to `الطَّالِبُ` and add a test with
   real Arabic in it. Latin-only tests do not count as coverage here.
4. **No stubs.** No `TODO`, no `FIXME`, no placeholder function bodies, no commented-out
   code. `scripts/check_no_stubs.py` runs in pre-commit and in CI and it parses the AST,
   so a stub cannot hide behind a docstring. If a feature is listed, it runs.

## Testing expectations

- Core modules (ingest, chunk, retrieve, rerank, Arabic, citations, FSRS) must stay above
  80% coverage; the gate is in `make test`.
- Tests must not download models or need a network. Use the `hash-test` embedder and the
  `echo-test` provider — both are real implementations, not mocks, so they exercise the
  code that actually ships.
- Prefer a test that asserts a *property* you can reason about (`R(t=S) == 0.9`,
  "a lapse never increases stability") over one that pins a number you got by running the
  code once.

## Adding a document format

1. Write a parser in `src/mishkat/ingest/` returning `ParsedDocument` with correct
   `Locator`s and exact `char_start`/`char_end` offsets.
2. Register it in `ingest/registry.py`.
3. Add a fixture *generated at test time* rather than a committed binary — a checked-in
   PDF tells you nothing about which page a sentence is on, whereas a generated one lets
   the test assert "this sentence is on page 2" and mean it.
4. Assert offset exactness: `unit.text[block.char_start:block.char_end] == block.text`.

## Adding a retriever

`HybridRetriever` fuses named ranked lists, so a new retriever is one more entry in the
`ranked` dict and one more `RetrievalMode`. Add it to `ABLATION_MODES` so the benchmark
covers it, and re-run `make eval-ablation`.

## Commits

Conventional Commits: `feat:`, `fix:`, `docs:`, `test:`, `chore:`, `perf:`, `refactor:`.
Explain *why* in the body, not what — the diff already says what.

## Reporting a bug

Mishkat runs entirely on your machine, so machine details matter more than usual. The
issue template asks for them. If it was an API call, include the trace id from the
`X-Trace-Id` response header and the output of `/api/debug/trace/{id}` — that gives a
per-stage breakdown and usually identifies the problem immediately.

## Security

Do not open a public issue for a security problem. See [`SECURITY.md`](SECURITY.md).
