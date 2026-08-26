# ADR 0003 — BGE-M3 as the embedding model

**Status:** accepted · **Date:** 2026-08-26 · **Phase:** P2

## Context

The product is bilingual in a strong sense: an Arabic question must retrieve an English
passage and vice versa, because a student's course material is routinely mixed —
English slides, Arabic lecture notes, an Arabic recording of an English textbook
chapter. That rules out running two monolingual models and merging, which cannot
produce a cross-language match at all.

Constraints: must run offline on 18 GB of unified memory alongside a 7B LLM and a
cross-encoder; must be under ~5 GB; must be openly licensed.

## Decision

**BAAI/bge-m3**, 1024 dimensions, on Metal (MPS), cached under `./.models`.

Fallback chain, applied automatically and logged:
`bge-m3` → `intfloat/multilingual-e5-small` → deterministic hashing embedder.

## Alternatives considered

**intfloat/multilingual-e5-large.** Comparable quality, and it needs the `query: ` /
`passage: ` instruction prefixes. Those are easy to add and easy to *forget*, and
forgetting them silently costs several points of nDCG with no error anywhere. BGE-M3
was trained without an instruction prefix, which removes a whole class of silent
misconfiguration. (The prefix logic is implemented anyway, for the fallback.)

**sentence-transformers/paraphrase-multilingual-mpnet-base-v2.** Older, weaker on
Arabic, and trained for sentence similarity rather than asymmetric retrieval — a
different objective from "does this passage answer this question".

**Arabic-specific models (AraBERT, CAMeLBERT).** Stronger on Arabic-only tasks and
unable to embed English into the same space, which forfeits the cross-language
capability that motivated the choice.

**OpenAI text-embedding-3.** Best-in-class and requires a paid API key and a network,
both of which the product forbids.

## Consequences

**Good.** One vector space for both languages. Cross-language retrieval measured
directly during development: the Arabic query *«ما هو الانتباه الذاتي؟»* scores the
English self-attention passage 0.522 and its Arabic counterpart 0.558 — both well clear
of an unrelated passage at 0.344. 8,192-token context means no passage is ever truncated.

**Bad.** ~2.2 GB on disk and roughly 2.5 GB resident. Encoding the 71-chunk sample
corpus takes 4.9 s on MPS — fine for a rebuild, too slow for per-keystroke embedding, so
the UI never does that.

**Guarded.** The index manifest records the model name and dimension, and
`index_is_stale()` refuses to query a BGE-M3 index with a different embedder. Querying a
1024-dimensional index with 384-dimensional vectors is not an error any library will
catch for you; it returns confident nonsense.
