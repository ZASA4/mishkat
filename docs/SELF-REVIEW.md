# Hostile self-review

Written as required by the P7 gate: read the whole repository as a sceptical senior
reviewer whose job is to find reasons *not* to merge it, list every weakness, and fix
what can be fixed. Findings are ordered by how badly they would have embarrassed the
project, and each one records what was actually done about it.

Nothing in this file is hypothetical. Every finding was reproduced before it was fixed,
and every fix was verified afterwards.

---

## Fixed during the review

### 1 · A stale index crashed instead of explaining itself — **fixed**

**Found by:** exercising `/api/study/*` over HTTP for the first time, which nothing had
done before. The unit tests call the generators directly.

**The defect.** `AppState.index_status()` checked only that a manifest *existed*. If the
index had been built by a different embedding model, every request reached LanceDB and
died on `RuntimeError: lance error: Invalid user input` — a 500 with a traceback and no
hint that the fix is a rebuild. `index_is_stale()` already existed and was wired into the
CLI only.

This is the worst kind of bug in this codebase specifically: the project's whole claim is
that a model/dimension mismatch is caught rather than answered with confident nonsense,
and the API was the one surface where it was not.

**Fix.** `index_status()` now runs the same staleness check, so `/health`, `/api/ask`,
`/api/search` and all five study endpoints return `503` naming both models and telling
the user to run `make reindex`. Regression test:
`test_a_mismatched_embedder_gives_an_actionable_503_not_a_lance_crash`.

### 2 · The README promised a flag that did not exist — **fixed**

**Found by:** grepping the README's own commands against the Makefile.

`make index CORPUS=~/my-course` was documented in the quickstart. The Makefile hardcoded
`--corpus sample_docs`, so that command silently indexed the sample corpus instead of the
user's material — the failure mode being *wrong output, no error*.

**Fix.** `CORPUS ?= sample_docs` in the Makefile, applied to `index` and `dataset`.
Verified: `make index CORPUS=/tmp/mycourse` indexed 1 document, 5 chunks.

### 3 · A test downloaded a model — **fixed**

**Found by:** watching the output of the regression test written for finding 1.

The first version of that test named a nonexistent model to force a mismatch, which sent
`build_embedder` down its documented fallback chain and pulled
`intfloat/multilingual-e5-small` off the Hub. `CLAUDE.md` invariant 8 says tests never
download models, and CI on `ubuntu-latest` would have paid for it on every run.

**Fix.** The test now rewrites the manifest's `embedding_model` field instead, which
exercises the same code path with no network.

### 4 · I published a test count I had inferred rather than read — **fixed**

**Found by:** reconciling a figure after the release, when the suite reported 587 and
several documents said 591.

No tests were lost. The suite has always had 587. I had read "579 passed" at the end of
P6, added twelve new API tests in P7, and written **591** into `PLAN.md`, `STATE.md`,
`CHANGELOG.md`, two commit messages and the `v1.0.0` tag annotation — without running the
suite and reading the number. Eight of the twelve were parametrised into fewer cases than
I assumed.

The size of the error is trivial. The kind of error is not: this project's entire claim
is that its numbers are measured rather than asserted, and I asserted one. It is the same
mistake as a drifting README benchmark table, which is why
`scripts/check_benchmarks.py` exists — that guard covers the *evaluation* figures and
never covered the test count.

**Fix.** Corrected to 587 (and coverage to the measured 86.34%) in every mutable
document. The two commit messages and the tag annotation still say 591; commit messages
are immutable history and the tag is left for the repository owner to decide on, since
re-pointing a published tag rewrites something others may already have fetched.

### 5 · Peak memory was reported as 188 MB — **fixed in P4**

For a process holding BGE-M3 and a 568M cross-encoder. Not a small number: a wrong one.
On Apple Silicon the weights live in unified memory and never enter process RSS. Now
reported as process + accelerator (4,984 MB), which is what makes the 12 GB guardrail
checkable. See D-027.

### 6 · The evaluation ran silently for 22 minutes — **fixed in P4**

Indistinguishable from a hang, and I spent that time diagnosing one that was not
happening. Both phases now log position, rate and ETA every ten items. See D-029.

### 7 · CLI markup leaked into study output — **fixed in P5**

`markup=False` disables Rich markup for the *whole* string, so styled labels printed
literally as `[cyan]Q[/cyan] What does …`. Found by running the study commands against
the real model for the first time; the deterministic test provider had never exposed it.
Fixed by escaping the untrusted content and leaving markup on, which is also the safer
direction.

---

## Accepted weaknesses, stated rather than fixed

These are real. Each is in the README's Limitations section, not buried here.

### A · The question set is easier than real questions

Questions are generated from the corpus and verified by requiring the gold chunk to be
the corpus-wide best *lexical* match for the answer. That verification is what makes the
ground truth trustworthy — and it tilts the set toward questions BM25 can find, which is
visible in the results: BM25 alone beats dense retrieval (0.908 vs 0.849 Recall@1), which
is not what one would predict for a bilingual corpus.

Every number in the benchmark would be lower on real student questions. Fixing this
properly means writing an adversarial question set by hand, which is on the roadmap and
was not done here.

### B · 71 chunks is a small corpus

Recall@5 reaching 1.000 says as much about corpus size as about retrieval quality. A
semester of material would be harder.

### C · Citation precision is 0.688

One citation in three points at a plausible neighbouring passage. The answer is usually
right; the pointer is not. This is a 7B-model limitation and it is the single most
important number in the repository — it is quoted in the README, on the Metrics page, and
in the commit that produced it.

### D · The answer metrics are lexical

Groundedness and citation precision are content-word overlap, not entailment. Deliberate
(D-021): the only offline model available is the same 7B that wrote the answers. It means
a correct paraphrase can score below a clumsy quotation.

### E · One machine, one run, no error bars

Latency in particular varied ~10× between a quiet machine and one under memory pressure.

### F · The Docker image has never been built

`Dockerfile` and `docker-compose.yml` are written and the compose file validates, but no
Docker daemon was available. Claiming it works would be exactly the kind of unverified
assertion this project exists to avoid, so the README calls it untested.

### G · The e2e suite mocks the backend

Deliberate (D-031). It tests the frontend deterministically; the real endpoints have
Python coverage. But it does mean no single automated test exercises browser → FastAPI →
Ollama end to end. The `make freshclone` gate does that manually and was run.

### H · `repair_pdf_extraction` cannot place every punctuation mark

The bidi algorithm is not injective. Letters and word order always recover; a full stop
between an Arabic run and a Latin word can land on the wrong side.

---

## Things I looked for and did not find

Recorded because a review that only lists problems is not a review.

- No `TODO`, `FIXME`, stub bodies or commented-out code (AST-checked in CI).
- No bare `except:`. The single `except Exception` in `observability.py` records the error
  on the trace and re-raises.
- No `print()` in `src/`.
- No `type: ignore` without a specific error code.
- No secrets, keys or tokens in tracked files; `detect-private-key` runs on every commit.
- No `dangerouslySetInnerHTML` anywhere in the frontend; model output is rendered as text
  and a test asserts `<script>` stays visible characters.
- No file over 600 lines.
- No number in the README, the CHANGELOG or the LinkedIn drafts that is not derivable
  from a committed JSON file — checked programmatically, twice, after finding the test
  count above.
- Path traversal, symlink escape, disallowed extensions and oversized bodies are all
  blocked, each with a test.
- The README's benchmark tables are machine-checked against the committed JSON on every
  commit, and the check was verified to fail when a number is perturbed.

---

## What I would do next, in order

1. **Raise citation precision.** Constrain the model to quote before it cites, and verify
   each marker against its span *before* the answer is shown rather than scoring it after.
2. **Write an adversarial question set by hand** so the benchmark stops flattering the
   retriever, and report both sets side by side.
3. **Build and run the Docker image**, then remove the "untested" caveat or fix what
   breaks.
4. **One real end-to-end test** — browser to Ollama — run nightly rather than per-commit.
5. **Incremental indexing**, so a changed file does not cost a full rebuild.
