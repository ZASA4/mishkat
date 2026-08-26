# STATE.md — resume point

> Rewritten at the end of every phase. If you are a new session with zero history,
> read `CLAUDE.md`, then this file, then run the "exact next command" at the bottom.

**Last updated:** mid-P4 / mid-P5, stopped on user request
**Branch:** `main` · **Working tree:** clean after this commit
**Verified at commit time:** ruff clean · mypy strict clean (66 files) · no stubs ·
**573 tests pass · 85.85% coverage**

---

## Where the build is

| Phase | Status |
|---|---|
| P0 Scaffold | ✅ done, committed `3567cdd` |
| P1 Ingestion + Arabic + chunking | ✅ done, committed `7c3e517` |
| P2 Indexing + hybrid retrieval | ✅ done, committed `2558e40` |
| P3 Rerank + generation + citations + streaming API | ✅ done, committed `1934835` |
| P4 Eval harness | 🟡 **code complete, dataset built, NOT YET RUN** |
| P5 Study tools | 🟡 **code complete + tested, no live demo run yet** |
| P6 Frontend | ⬜ not started — `web/` is empty |
| P7 Hardening + docs | 🟡 5 ADRs written; README/ARCHITECTURE/etc. not started |
| P8 Release | ⬜ not started |

---

## P4 — what exists, what is left

### Done and tested
- `src/mishkat_eval/dataset.py` — `GoldenRecord` / `GoldenDataset`, `check_integrity()`
  enforcing the README's claims (≥60 answerable, ≥10 unanswerable, ≤60% one language,
  ≥8 documents, ≤25% of questions answerable by >2 chunks).
- `src/mishkat_eval/generate.py` — LLM generation + **mechanical** verification
  (entailment by keyword coverage, no lifted 6-word phrase, gold chunk is the unique
  best match). Rejections are persisted so the pass rate is auditable.
- `src/mishkat_eval/retrieval_metrics.py` — Recall@{1,3,5,10}, MRR, nDCG@10,
  per-language breakdown, latency percentiles.
- `src/mishkat_eval/answer_metrics.py` — groundedness, citation precision/recall,
  refusal accuracy, false-refusal rate, derived-citation share. **No LLM judge** by
  design (see the module docstring).
- `src/mishkat_eval/systems.py` — machine profile, peak RSS, per-stage latency.
- `src/mishkat_eval/runner.py` — `Evaluator`, `EvalResults`, baseline diffing.
- `src/mishkat_eval/ablation.py` — the four-arm study through one code path.
- `src/mishkat_eval/report.py` — markdown table, benchmark document, matplotlib chart
  (Okabe-Ito palette), summary and diff renderers.
- `src/mishkat_eval/cli.py` — `build-dataset`, `check-dataset`, `run`, `ablation`,
  `baseline`.
- Tests: `tests/test_eval_metrics.py`, `test_eval_dataset.py`, `test_eval_runner.py`.

### The golden dataset — BUILT, committed, one integrity failure left
`evals/datasets/course-qa-v1.json` (+ `.rejected.json`):

```
total 103 · answerable 93 · unanswerable 10 · ar 40 · en 63
kinds: factual 62, conceptual 21, numeric 10
mean gold ambiguity 1.054   (1.0 = the answer lives in exactly one chunk)
55 candidates rejected → 63% verification pass rate
```

**`mishkat-eval check-dataset` currently FAILS on one check:**
`en is 62% of the answerable questions; the set claims to be roughly balanced`
(the threshold in `check_integrity` is 60%).

Root cause and history, so this is not re-diagnosed from scratch:
- The first build produced 14 ar / 55 en. Cause: ~16 Arabic chunks returned JSON the
  parser could not read, and **produced no rejection record**, so the loss was silent.
- Fixed three ways: an Arabic worked example in `GENERATOR_PROMPT_AR`, one retry with a
  "JSON only" instruction, a rejection recorded for a chunk that yields nothing, and a
  tolerant shared parser at `src/mishkat/jsonparse.py` (balanced-bracket scan, fence
  stripping, trailing-comma and single-quote repair).
- That moved it to 40 ar / 63 en. Still 2 points over the threshold.

**Cheapest fix (pick one):**
1. Run one supplementary Arabic-only pass and merge — needs a small
   `--only-language ar --append` option on `build-dataset`; or
2. drop ~8 English records at random (seeded) to reach parity; or
3. widen `max_language_skew` to 0.65 in `check_integrity` **and say so in the README**
   — acceptable only if stated honestly, since the README claims "roughly half".

Option 1 is the right one: it adds data rather than removing or excusing it.

### Not yet run (this is the remaining P4 work)
- `make eval` — never executed. `evals/results/` is empty; there is no
  `baseline.json` and no `smoke-baseline.json`.
- `make eval-ablation` — never executed. `docs/benchmarks/` does not exist yet.
- CI's `eval-smoke` job references `evals/results/smoke-baseline.json`, which must be
  generated with `MISHKAT_EMBEDDING_MODEL=hash-test` (CI never downloads models, so its
  numbers differ from the real ones and need their own baseline).

**Every benchmark number in README/LINKEDIN is therefore still unknown. Do not write a
number anywhere until `make eval` and `make eval-ablation` have actually produced it.**

---

## P5 — what exists, what is left

### Done and tested (`tests/test_fsrs.py`, `tests/test_study.py`)
- `study/fsrs.py` — FSRS-4.5, 17 published weights, verified: `R(t=S) == 0.9` exactly,
  initial stability = w0..w3, spacing effect (lower R → more growth), mean-reverting
  difficulty, lapse never raises stability, learning steps (1 min / 10 min) honoured.
- `study/flashcards.py` — generation + rejection of any card not supported by its
  source (≥0.55 content-word overlap); stable orthography-insensitive `card_id`.
- `study/anki.py` — `.apkg` export with **content-derived stable ids** (so re-export
  updates rather than duplicating) and real RTL templates; `validate_package()` opens
  the SQLite collection and counts notes.
- `study/quiz.py` — MCQ + short answer, validation that rejects duplicated options,
  out-of-range answers and "all of the above"; **deterministic lexical grader** whose
  feedback names the missing keywords.
- `study/mindmap.py` — Mermaid output with escaping for the characters that silently
  break `mindmap` blocks (parens, braces, quotes, newlines).
- `api/routes/study.py` — `/api/study/{flashcards,flashcards/export,quiz,quiz/grade,
  mindmap,review,schedule}`.
- CLI: `mishkat study {flashcards,quiz,mindmap,schedule}`.
- `llm/echo.py` was extended to emit **real extractive JSON** for the flashcard, quiz
  and mind-map schemas, so CI exercises those generators end to end with no model.

### Verified by hand
```
$ python -m mishkat.cli study schedule --grades 3,3,3,1,3,4
  1 GOOD  review      S= 3.71  D=5.16  4 d
  2 GOOD  review      S=14.88  D=5.12  15 d
  3 GOOD  review      S=49.97  D=5.09  50 d
  4 AGAIN relearning  S= 5.48  D=6.79  <1 d
  5 GOOD  review      S= 5.49  D=6.70  5 d
  6 EASY  review      S=40.08  D=5.75  40 d
```

### Left for P5
- Run `mishkat study flashcards "..." --export /tmp/deck.apkg` against the **real**
  Ollama model and paste the output into the phase summary (the gate says a generated
  `.apkg` must open validly — `validate_package` proves it, but it has only been run on
  synthetic cards).
- Same for `study quiz` and `study mindmap` with the real model.

---

## Known issues / open threads

1. **Dataset language balance** — see the P4 section above. The one failing check.
2. **`web/` is empty.** `make lint` and `make typecheck` print a skip line for it.
   `scripts/dev.sh`, `scripts/demo.sh`, `scripts/freshclone_check.sh` are referenced by
   the Makefile and **do not exist yet** — `make demo` will fail until P6/P7.
3. **`README.md` is a placeholder.** `README.ar.md`, `docs/ARCHITECTURE.md`,
   `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, `LINKEDIN.md`,
   `scripts/record_demo.md`, `Dockerfile`, `docker-compose.yml` are not written.
4. **Generation is the slow stage on this hardware.** qwen2.5:7b-q4 runs 4–8 tok/s for
   answers (long prompts) and ~25 tok/s for short generation prompts. Reranking adds
   ~1 s. Under memory pressure it drops to ~3 tok/s — the dataset build slowed roughly
   10× when Ollama, faster-whisper and the embedder were all resident.
5. **Citation precision is the weak spot to watch.** The model sometimes answers
   correctly while citing a plausible neighbouring passage. `make eval` measures
   exactly this; expect it to be the least flattering number.
6. **`repair_pdf_extraction` limit** — a neutral punctuation mark between an Arabic run
   and a Latin run can land on the wrong side (bidi is not injective). Documented in
   the docstring; belongs in README "Limitations".
7. **`.models/` holds ~4.7 GB** (bge-m3, bge-reranker-v2-m3, faster-whisper-small).
   Gitignored. First run of anything model-backed re-downloads if deleted.

---

## Exact next command

```bash
cd /Users/nourhant/Dev/mishkat

# 1. Confirm the environment is still good (Ollama must be up).
curl -s http://localhost:11434/api/tags | head -c 120

# 2. Finish P4. The index already exists at data/index (71 chunks, BGE-M3).
#    If it does not: make index
.venv/bin/python -m mishkat_eval.cli check-dataset      # will fail on language balance
# fix the balance first (see the P4 section), then:
make eval                                               # writes evals/results/latest.json
.venv/bin/python -m mishkat_eval.cli baseline           # promote it to baseline.json
make eval-ablation                                      # writes docs/benchmarks/

# 3. Generate the CI smoke baseline (hash-test embedder, no downloads):
MISHKAT_EMBEDDING_MODEL=hash-test MISHKAT_LLM_PROVIDER=echo-test \
  .venv/bin/python -m mishkat.cli index build --corpus sample_docs
MISHKAT_EMBEDDING_MODEL=hash-test MISHKAT_LLM_PROVIDER=echo-test \
  .venv/bin/python -m mishkat_eval.cli run --smoke \
  --output evals/results/smoke-baseline.json
# then rebuild the real index: make index

# 4. Then P5's live gate, P6 (frontend), P7 (docs), P8 (release).
```

**Do not write any benchmark number into README.md, docs/ or LINKEDIN.md until the
commands above have actually printed it.** That rule is the whole point of the project.
