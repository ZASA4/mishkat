# ADR 0002 — Hybrid retrieval fused with Reciprocal Rank Fusion

**Status:** accepted · **Date:** 2026-08-26 · **Phase:** P2

## Context

Dense and lexical retrieval fail in complementary ways, and the failures matter
particularly for this product's questions.

Dense retrieval handles paraphrase and cross-language matching — an Arabic question
retrieving an English passage is a headline capability here — and fails on exactly the
tokens students ask about most concretely: `beta-2 = 0.999`, `nDCG@10`, a lecturer's
surname, "slide 7". Those are rare tokens the embedding model has weak representations
for.

BM25 is the mirror image: exact on rare terms, useless when the question and the
passage share no vocabulary, which in a bilingual corpus is most of the time.

Running both is easy. Combining their scores is not: BM25 produces an unbounded,
corpus-dependent score and cosine similarity a bounded, model-dependent one.

## Decision

Run both retrievers and fuse their **ranks**, not their scores, with Reciprocal Rank
Fusion at k = 60:

```
score(d) = Σ over retrievers of  1 / (60 + rank_retriever(d))
```

## Alternatives considered

**Normalise and take a weighted sum** (`α·cos + (1-α)·norm(bm25)`). Rejected. Every
normalisation encodes an assumption about score distributions that the next corpus
invalidates, and α then has to be re-tuned per deployment. For a tool people point at
their own private notes, that tuning will never be done, so the shipped α would be
wrong for almost every real user.

**Learn the fusion weights.** Requires labelled relevance data per corpus. Mishkat has
labelled data for *its sample corpus only*; a weight fitted there would be overfitted to
fifteen machine-learning lectures.

**Dense only.** Measured on the probe set: 7/10 top-1 versus 10/10 for hybrid+reranker.
The ablation in `docs/benchmarks/` quantifies this over the full question set.

**Cascade — BM25 first, dense to re-score.** Inherits BM25's recall ceiling: a passage
BM25 never surfaces can never be recovered.

## Consequences

**Good.** Nothing to calibrate, so the same code is correct on a corpus of fifteen
lectures and on one of fifteen hundred. The 1/(k+rank) shape means a document must rank
well under *more than one* retriever to win, which is what makes the fusion robust
rather than merely averaged. Adding a third retriever later is one more entry in the
dict.

**Bad.** RRF discards magnitude, so a retriever that is *overwhelmingly* confident about
its top hit gets no extra credit for it. The constant k = 60 is inherited from Cormack
et al. (2009) rather than tuned here; it is exposed as `MISHKAT_RRF_K` for anyone who
wants to.

**Consequence for reporting.** A fused score is on a ~1/60 scale and is not a
similarity, so the `min_context_score` floor is applied only in dense-only mode. Applying
a 0.05 similarity floor to an RRF score would discard everything — a bug worth naming,
because it is an easy one to write.
