# STATE.md — resume point

> Rewritten at the end of every phase. If you are a new session with zero history,
> read `CLAUDE.md`, then this file, then run the "next command".

**Last updated:** end of P2
**Branch:** `main` · **Working tree:** clean after the P2 commit

---

## Where the build is

| Phase | Status |
|---|---|
| P0 Scaffold | ✅ done |
| P1 Ingestion + Arabic + chunking | ✅ done |
| P2 Indexing + hybrid retrieval | ✅ done |
| P3 Rerank + generation + streaming API | ⏭ next (reranker itself is done) |
| P4 Eval harness + ablation | ⬜ |
| P5 Study tools | ⬜ |
| P6 Frontend | ⬜ |
| P7 Hardening + docs | ⬜ |
| P8 Release | ⬜ |

## What exists and is verified

**P0** — toolchain, config, structlog + traces, domain models, CI, quality gates.

**P1** — Arabic normalization + mojibake repair, five parsers with exact provenance,
provenance-preserving chunker, a 15-lecture bilingual corpus (17 files, 71 chunks).

**P2** —
- `index/embeddings.py` — BGE-M3 on **MPS** (1024d), fallback chain
  bge-m3 → multilingual-e5-small → deterministic `HashingEmbedder`, which is what lets
  CI run the whole retrieval pipeline with no downloads.
- `index/vectorstore.py` — embedded LanceDB; chunks stored as a JSON payload so
  provenance round-trips byte-exactly; language/doc filters; SQL-quote escaping.
- `index/lexical.py` — bm25s (Lucene k1=1.5, b=0.75) over the **bilingual analyzer**,
  so `الطَّالِب` and `الطالب` are the same term; 2,767-term vocabulary on the corpus.
- `retrieval/rrf.py` — Reciprocal Rank Fusion, k=60, rank-only.
- `retrieval/rerank.py` — bge-reranker-v2-m3, fp16 on Metal, with `NullReranker` bypass.
- `retrieval/hybrid.py` — one code path, four modes (`dense | bm25 | hybrid |
  hybrid+rerank`), used unchanged by the P4 ablation.
- `index/builder.py` — ingest → chunk → embed → persist, writing a manifest that makes
  a model/dimension mismatch a startup error rather than silent nonsense.
- CLI: `mishkat index build|stats|clear`, `mishkat retrieve query|probe`.

### P2 gate output (real, on this M3 Pro)

```
$ python -m mishkat.cli index build --corpus sample_docs
  stage    seconds
  ingest    33.51   (audio transcription dominates)
  chunk      0.08
  embed      4.92   (71 chunks, BGE-M3, MPS)
  persist    0.12
  total     52.27
  71 chunks from 17 documents · BAAI/bge-m3 (1024d) · languages {'en': 36, 'ar': 35}

$ python -m mishkat.cli retrieve probe --mode <mode>     # 5 AR + 5 EN probes
  mode           top-1 source   top-5 source   warm p50   warm p95
  dense           7/10           9/10            47 ms      66 ms
  bm25           10/10          10/10            11 ms      13 ms
  hybrid          9/10          10/10            47 ms      56 ms
  hybrid+rerank  10/10          10/10          1043 ms    1141 ms
```

Note: the probe queries are lexically close to the corpus, which is why BM25 alone does
so well on them. They are a smoke test, not the evaluation — P4's golden set is
paraphrased precisely so it cannot be solved by term overlap.

```
$ make lint / typecheck / test
  All checks passed! · Success: no issues found in 32 source files
  279 passed · Total coverage: 90.02% (gate 80%)
```

## Known issues / open threads

- `web/` empty until P6; `scripts/dev.sh|demo.sh|freshclone_check.sh` land in P6/P7.
- `README.md` is a placeholder until P7.
- `evals/` datasets and `baseline.json` are created in P4.
- Reranking dominates latency (p50 1043 ms of a ~1090 ms hybrid+rerank request). This is
  the honest cost of a 568M-parameter cross-encoder on Metal and will be reported as
  such in the benchmark table.
- `.models/` holds ~4.7 GB (bge-m3, bge-reranker-v2-m3, faster-whisper-small); gitignored.

## Exact next command

```bash
cd /Users/nourhant/Dev/mishkat
# P3: LLM provider abstraction, grounded generation, citation mapping, SSE API
curl -s http://localhost:11434/api/tags | head -c 120   # confirm ollama is up
```
