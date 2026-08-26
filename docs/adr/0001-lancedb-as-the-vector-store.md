# ADR 0001 — LanceDB as the vector store

**Status:** accepted · **Date:** 2026-08-26 · **Phase:** P2

## Context

Mishkat indexes a student's own course material and must run with no server, no
container and no account, on a laptop, offline. The vector store therefore has to be
embedded in the process, persist to a directory the user can delete, and survive being
opened by a fresh process (the CLI, the API, the eval harness) without coordination.

The corpus is small by vector-database standards — the shipped sample corpus is 71
chunks; a heavy user's semester might reach 20,000. At that size the interesting
properties are not recall-at-scale but startup time, on-disk footprint, and whether
metadata filtering works without a second system.

## Decision

Use **LanceDB**, embedded, persisted at `data/index/lancedb`.

Chunks are stored as five columns: `chunk_id`, `doc_id`, `language`, a `payload`
holding the complete `Chunk` as JSON, and the `vector`. An ANN index is only built past
5,000 rows; below that a brute-force scan over normalised vectors is both faster and
exact.

## Alternatives considered

**Chroma.** The obvious default. Rejected on operational weight: it pulls a large
dependency tree, its persistence format has changed incompatibly between minor versions
more than once, and its embedded mode still spins up machinery this product does not
need.

**FAISS + a sidecar metadata store.** The fastest option at scale and the worst fit
here. FAISS stores vectors and nothing else, so every chunk's provenance would live in
a parallel SQLite file, and the two could drift — which is precisely the failure this
codebase is built to prevent. It also has no metadata filtering, so the language and
document filters would have to be implemented as post-filtering with an inflated
candidate pool.

**pgvector.** Excellent, and it requires PostgreSQL. A study tool that needs a database
server before it can answer a question is not local-first.

**A NumPy array and a pickle.** Genuinely viable at 71 chunks and a trap at 20,000: no
filtering, no incremental update, full load into memory on every process start, and a
pickle file is an arbitrary-code-execution vector aimed at the user's own machine.

## Consequences

**Good.** Zero setup — `make index` produces a directory. Columnar storage means the
eval harness can scan `payload` without loading vectors. Filters (`language = 'ar'`,
`doc_id IN (...)`) push down into the scan, so the library's filter UI needs no
application-side logic. The format is Apache Arrow, so the index is inspectable with
tools that know nothing about Mishkat.

**Bad.** LanceDB is younger than the alternatives and its Python API still moves between
minor versions; the version is pinned and the wrapper in `index/vectorstore.py` is the
only file that touches it. Rust build tooling is required on platforms without a wheel.

**Guarded.** Storing the whole model as JSON means the store cannot silently lose a
field as the domain model evolves; `test_vector_store_round_trips_a_chunk_exactly`
asserts byte equality on the way back out.
