# STATE.md — resume point

> Rewritten at the end of every phase. If you are a new session with zero history,
> read `CLAUDE.md`, then this file.

**Last updated:** end of P8 — **all phases complete, `v1.0.0` tagged**
**Branch:** `main` · **Working tree:** clean

**Verified at release:**
ruff + no-stubs + benchmark-drift + eslint clean · mypy strict clean (66 files) ·
tsc -b clean · **591 Python tests, 86.33% coverage** · **28 vitest** ·
**14 Playwright** · fresh clone works end to end

---

## Where the build is

| Phase | Status | Commit |
|---|---|---|
| P0 Scaffold | ✅ | `3567cdd` |
| P1 Ingestion + Arabic + chunking | ✅ | `7c3e517` |
| P2 Indexing + hybrid retrieval | ✅ | `2558e40` |
| P3 Rerank + generation + citations + streaming API | ✅ | `1934835` |
| P4 Eval harness + gates run | ✅ | `9468b98` |
| P5 Study tools + live gate | ✅ | `363629b` |
| P6 Frontend | ✅ | `ba62b02` |
| P7 Hardening, docs, self-review | ✅ | `82f6f6a`, `dd369ad` |
| P8 Release | ✅ | `661324a` |

## The headline numbers

All from `evals/results/baseline.json` and `docs/benchmarks/ablation.json`, measured on
an Apple M3 Pro / 18 GB / MPS over 119 verified questions (61 ar / 58 en) and 10
unanswerable ones.

| Configuration | Recall@1 | nDCG@10 | p50 |
|---|---:|---:|---:|
| Dense only (BGE-M3) | 0.849 | 0.933 | 31 ms |
| BM25 only | 0.908 | 0.959 | 15 ms |
| Hybrid (RRF) | 0.941 | 0.974 | 41 ms |
| **Hybrid + reranker** | **0.992** | **0.996** | 965 ms |

Answers: groundedness 0.828 · citation precision **0.688** · citation recall 0.850 ·
refusal accuracy 1.000 (10/10) · false refusals 0 · derived citations 0%.
Systems: peak memory 4,984 MB · index build 52.3 s / 71 chunks · generation 4.3 tok/s.

**Citation precision 0.688 is the weakest number and it is deliberately on the front
page** of the README, the Metrics page, the CHANGELOG and all three LinkedIn drafts.

## Reproducing everything

```bash
make setup && ollama pull qwen2.5:7b-instruct-q4_K_M && make demo
make eval             # ~13 min: 119 retrieval + 50 answer evaluations
make eval-ablation    # ~2 min: four arms, retrieval only
make freshclone       # clones to /tmp and runs the README verbatim
```

`make lint` fails if the README's numbers disagree with the committed JSON, so the
tables cannot drift.

## Known issues — all seven from the previous STATE are closed

1. ~~Dataset language balance~~ → fixed by adding 26 Arabic questions (D-026).
2. ~~`web/` empty, three scripts missing~~ → frontend shipped; all three scripts written
   and verified.
3. ~~README a placeholder~~ → README, README.ar.md, ARCHITECTURE, CONTRIBUTING,
   CODE_OF_CONDUCT, SECURITY, CHANGELOG, LINKEDIN, SELF-REVIEW, record_demo all written.
4. ~~Generation slow~~ → still true and now *measured and published* (4.3 tok/s, 10.5 s
   p50). Not a defect; a documented property of a 7B model on this hardware.
5. ~~Citation precision unknown~~ → measured at 0.688 and reported prominently.
6. ~~`repair_pdf_extraction` bidi limit~~ → in README Limitations and SELF-REVIEW (H).
7. ~~`.models/` 4.7 GB~~ → expected; gitignored; documented in the quickstart.

## Accepted weaknesses (not defects — see `docs/SELF-REVIEW.md`)

The question set is easier than real questions and biased toward lexical matching; 71
chunks is a small corpus; answer metrics are lexical rather than semantic; one machine,
one run, no error bars; the Docker image has never been built; the e2e suite mocks the
backend. Each is stated in the README rather than hidden.

## If you pick this up again

The roadmap, in priority order, is at the end of `docs/SELF-REVIEW.md`:

1. Raise citation precision — constrain the model to quote before it cites, and verify
   each marker against its span before showing the answer.
2. Write an adversarial question set by hand and report it beside the current one.
3. Build and run the Docker image; remove the "untested" caveat or fix what breaks.
4. One real browser→Ollama e2e test, nightly rather than per-commit.
5. Incremental indexing.

Nothing is half-finished. There are no unchecked boxes in `PLAN.md`, no `TODO` markers
anywhere in the tree, and every gate in the plan was executed rather than asserted.
