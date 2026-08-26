# STATE.md — resume point

> Rewritten at the end of every phase. If you are a new session with zero history,
> read `CLAUDE.md`, then this file, then run the "next command".

**Last updated:** end of P3
**Branch:** `main` · **Working tree:** clean after the P3 commit

---

## Where the build is

| Phase | Status |
|---|---|
| P0 Scaffold | ✅ done |
| P1 Ingestion + Arabic + chunking | ✅ done |
| P2 Indexing + hybrid retrieval | ✅ done |
| P3 Rerank + generation + citations + streaming API | ✅ done |
| P4 Eval harness + golden dataset + ablation | ⏭ next |
| P5 Study tools | ⬜ |
| P6 Frontend | ⬜ |
| P7 Hardening + docs | ⬜ |
| P8 Release | ⬜ |

## What exists and is verified

**P0–P2** — toolchain and quality gates; Arabic normalization + mojibake repair; five
parsers with exact provenance; provenance-preserving chunker; 15-lecture bilingual
corpus (17 files, 71 chunks); BGE-M3 on MPS + LanceDB + Arabic-aware BM25 + RRF +
fp16 cross-encoder, all four retrieval modes behind one code path.

**P3** —
- `llm/` — `LLMProvider` ABC with **Ollama (default)**, OpenAI-compatible, Anthropic and
  a deterministic `EchoProvider` for CI. Selected purely by `MISHKAT_LLM_PROVIDER`.
- `generation/prompts.py` — separate Arabic and English system prompts, each written in
  its own language, each carrying the exact refusal sentence and a citation-format
  exemplar. Both forbid other writing systems.
- `generation/citations.py` — marker parsing (`[1]`, `[1][3]`, `[1، 3]`, `[٢]`), span
  resolution to exact character offsets, contiguous renumbering, and `attribute_uncited`
  which recovers markers by span matching when the model omits them (`derived=True`).
- `generation/answer.py` — the pipeline, blocking and streaming, plus refusal detection
  and a one-shot retry when the model emits foreign script.
- `api/` — FastAPI: `/health`, `/api/ask`, `/api/ask/stream` (SSE), `/api/search`,
  `/api/library`, `/api/source` (path-traversal + extension guarded),
  `/api/debug/trace/{id}` and `/api/debug/traces`. Trace id minted in middleware.
- CLI: `mishkat ask "..."` with streaming and citation output.

### P3 gate output (real, on this M3 Pro)

```
$ curl -sN -X POST localhost:8000/api/ask/stream -d '{"question":"Why divide by the
  square root of d_k in scaled dot-product attention?","mode":"hybrid+rerank"}'
event: start      → {"trace_id": "c66c857aecf240a4"}
event: sources    → 6 passages, rank 1 = 04_transformers_and_attention.md
event: token      → …streamed…
event: citations  → [1] char_start 114, char_end 408, quote resolves to the exact
                    two sentences about softmax saturation
event: done       → refused=false, 33 tokens, 7583 ms, 4.35 tok/s

$ curl -X POST localhost:8000/api/ask -d '{"question":"What is the atomic mass of
  ununoctium?"}'   → refused: true, citations: 0

$ curl localhost:8000/api/debug/trace/845c1471aa184124
  api.search total 140.33 ms — retrieve.dense 137.54, retrieve.lexical 2.63, fuse 0.01

$ path traversal   ../../../etc/passwd → 403 · /etc/passwd → 403
                   sample_docs/../../../etc/hosts → 403 · pyproject.toml → 403
                   symlink escape → blocked · .env inside corpus → 415
$ oversized body   Content-Length 10^12 → 413

$ make lint / typecheck / test
  All checks passed · Success: no issues found in 50 source files
  397 passed in 14.81s · Total coverage: 89.97% (gate 80%)
```

Arabic answers verified clean: 0.0000 foreign-script ratio, model-written markers
(`derived: 0`), citations resolving to the right Arabic passages.

## Known issues / open threads

- `web/` empty until P6; `scripts/dev.sh|demo.sh|freshclone_check.sh` land in P6/P7.
- `README.md` is a placeholder until P7.
- `evals/` datasets and `baseline.json` are created in P4.
- Generation is the slow stage on this hardware: qwen2.5:7b-q4 runs at ~4–8 tok/s, so a
  short answer takes 7–12 s. Reranking adds ~1 s. Both will be reported honestly.
- Citation precision is the weak spot to watch: the model sometimes cites a plausible
  neighbouring passage. P4 measures exactly this.

## Exact next command

```bash
cd /Users/nourhant/Dev/mishkat
# P4: golden dataset, retrieval + answer + systems metrics, ablation study
make dataset && make eval && make eval-ablation
```
