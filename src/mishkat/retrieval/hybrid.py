"""Hybrid retrieval: dense + BM25, fused with RRF, optionally reranked.

The retrieval mode is a first-class parameter rather than a hard-coded pipeline,
because the ablation study in ``mishkat-eval`` has to run the *same* code path four
ways — dense only, BM25 only, hybrid, hybrid plus cross-encoder — and a benchmark that
compares four separate implementations measures the implementations, not the method.
"""

from __future__ import annotations

import time
from enum import StrEnum

from mishkat.config import Settings, get_settings
from mishkat.index.embeddings import Embedder, build_embedder
from mishkat.index.lexical import BM25Index
from mishkat.index.vectorstore import LanceVectorStore
from mishkat.observability import Trace, get_logger, stage
from mishkat.retrieval.rerank import Reranker, build_reranker
from mishkat.retrieval.rrf import reciprocal_rank_fusion
from mishkat.schemas import Chunk, RetrievedChunk, ScoreBreakdown

log = get_logger(__name__)

DENSE = "dense"
LEXICAL = "lexical"


class RetrievalMode(StrEnum):
    """The four configurations the ablation study compares."""

    DENSE = "dense"
    LEXICAL = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid+rerank"

    @property
    def uses_dense(self) -> bool:
        return self is not RetrievalMode.LEXICAL

    @property
    def uses_lexical(self) -> bool:
        return self is not RetrievalMode.DENSE

    @property
    def uses_reranker(self) -> bool:
        return self is RetrievalMode.HYBRID_RERANK


class RetrievalError(RuntimeError):
    """Retrieval could not be performed."""


class HybridRetriever:
    """Searches the built index, in any of the four :class:`RetrievalMode` shapes."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        store: LanceVectorStore | None = None,
        lexical: BM25Index | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._embedder = embedder
        self._store = store
        self._lexical = lexical
        self._reranker = reranker

    # ----------------------------------------------------------------- components

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = build_embedder(self._settings)
        return self._embedder

    @property
    def store(self) -> LanceVectorStore:
        if self._store is None:
            self._store = LanceVectorStore(self._settings.lance_dir, self.embedder.dimension)
        return self._store

    @property
    def lexical(self) -> BM25Index:
        if self._lexical is None:
            self._lexical = BM25Index(self._settings.lexical_dir)
        return self._lexical

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = build_reranker(self._settings)
        return self._reranker

    # --------------------------------------------------------------------- search

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        language: str | None = None,
        doc_ids: list[str] | None = None,
        trace: Trace | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the ``top_k`` most relevant chunks for ``query``."""
        if not query.strip():
            return []

        settings = self._settings
        limit = top_k or settings.retrieval_top_k
        # The reranker needs a deeper candidate pool than the final answer needs.
        candidate_limit = max(limit, settings.rerank_candidates) if mode.uses_reranker else limit

        chunks_by_id: dict[str, Chunk] = {}
        ranked: dict[str, list[tuple[str, float]]] = {}

        if mode.uses_dense:
            with stage(trace, "retrieve.dense") as meta:
                dense_hits = self._dense(query, candidate_limit, language, doc_ids)
                meta["hits"] = len(dense_hits)
            ranked[DENSE] = [(chunk.chunk_id, score) for chunk, score in dense_hits]
            chunks_by_id.update({chunk.chunk_id: chunk for chunk, _ in dense_hits})

        if mode.uses_lexical:
            with stage(trace, "retrieve.lexical") as meta:
                lexical_hits = self._lexical_search(query, candidate_limit, language, doc_ids)
                meta["hits"] = len(lexical_hits)
            ranked[LEXICAL] = lexical_hits
            for chunk_id, _ in lexical_hits:
                if chunk_id not in chunks_by_id:
                    fetched = self.store.get(chunk_id)
                    if fetched is not None:
                        chunks_by_id[chunk_id] = fetched

        if not ranked:
            raise RetrievalError(f"retrieval mode {mode} selected no retrievers")

        with stage(trace, "retrieve.fuse", retrievers=sorted(ranked)) as meta:
            fused = reciprocal_rank_fusion(ranked, k=settings.rrf_k, limit=candidate_limit)
            meta["candidates"] = len(fused)

        results: list[RetrievedChunk] = []
        for position, entry in enumerate(fused, start=1):
            chunk = chunks_by_id.get(entry.key)
            if chunk is None:
                continue
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    rank=position,
                    dense_rank=entry.ranks.get(DENSE),
                    lexical_rank=entry.ranks.get(LEXICAL),
                    scores=ScoreBreakdown(
                        dense=entry.raw_scores.get(DENSE),
                        lexical=entry.raw_scores.get(LEXICAL),
                        # A single-retriever mode has nothing to fuse, so reporting an
                        # RRF score there would be theatre — the raw score is the score.
                        rrf=entry.score if len(ranked) > 1 else None,
                    ),
                )
            )

        if mode.uses_reranker and results:
            with stage(trace, "retrieve.rerank", candidates=len(results)) as meta:
                results = self.reranker.rerank(query, results, top_k=limit)
                meta["kept"] = len(results)
                meta["bypassed"] = not self.reranker.available

        return results[:limit]

    # ------------------------------------------------------------------ internals

    def _dense(
        self, query: str, limit: int, language: str | None, doc_ids: list[str] | None
    ) -> list[tuple[Chunk, float]]:
        vector = self.embedder.encode_query(query)
        return self.store.search(vector, limit, language=language, doc_ids=doc_ids)

    def _lexical_search(
        self, query: str, limit: int, language: str | None, doc_ids: list[str] | None
    ) -> list[tuple[str, float]]:
        """BM25 hits, filtered to match the dense leg's filters.

        BM25 has no metadata filter, so filtering happens after scoring. The candidate
        pool is widened first so that a language filter cannot starve the fusion.
        """
        raw = self.lexical.search(query, limit * 3 if (language or doc_ids) else limit)
        if not (language or doc_ids):
            return raw[:limit]

        kept: list[tuple[str, float]] = []
        for chunk_id, score in raw:
            chunk = self.store.get(chunk_id)
            if chunk is None:
                continue
            if language and chunk.language.value != language:
                continue
            if doc_ids and chunk.doc_id not in doc_ids:
                continue
            kept.append((chunk_id, score))
            if len(kept) >= limit:
                break
        return kept

    def timed_search(self, query: str, **kwargs: object) -> tuple[list[RetrievedChunk], float]:
        """Search, also returning wall-clock milliseconds. Used by the eval harness."""
        started = time.perf_counter()
        results = self.search(query, **kwargs)  # type: ignore[arg-type]
        return results, (time.perf_counter() - started) * 1000.0
