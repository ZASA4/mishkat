# Retrieval ablation

Four retrieval configurations over the same corpus, the same questions and the
same code path — only the ablated component changes.

- **Dataset:** `mishkat-course-qa` — 119 answerable questions (66 ar / 63 en), 10 unanswerable
- **Corpus:** 71 chunks
- **Embeddings:** `BAAI/bge-m3`
- **Reranker:** `BAAI/bge-reranker-v2-m3`
- **Machine:** Apple M3 Pro · 18.0 GB RAM · device `mps`
- **Run at:** 2026-08-27 08:58 UTC

| Configuration | Recall@1 | Recall@3 | Recall@5 | nDCG@10 | MRR | nDCG@10 (ar) | nDCG@10 (en) | p50 latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense only (BGE-M3) | 0.849 | 0.958 | 0.992 | 0.933 | 0.911 | 0.922 | 0.946 | 31 ms | 44 ms |
| BM25 only | 0.908 | 0.983 | 0.992 | 0.959 | 0.947 | 0.937 | 0.981 | 15 ms | 17 ms |
| Hybrid (RRF) | 0.941 | 0.992 | 1.000 | 0.974 | 0.966 | 0.968 | 0.981 | 41 ms | 54 ms |
| **Hybrid + reranker** | 0.992 | 1.000 | 1.000 | **0.996** | 0.994 | 1.000 | 0.991 | 965 ms | 1066 ms |


![Ablation chart](ablation.png)

## How to read this

Latency is retrieval only — it excludes generation, which dominates end-to-end
time on a local 7B model. All four arms retrieve the same top-k; only the
ordering differs, which is why Recall@10 moves far less than Recall@1.

**Hybrid + reranker** is the strongest arm at nDCG@10 = 0.996, +0.062 (+6.7%) against dense-only retrieval, at 965 ms p50 versus 31 ms.
