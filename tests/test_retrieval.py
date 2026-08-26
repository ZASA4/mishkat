"""Retrieval: rank fusion, the four modes, filtering and the reranker bypass."""

from __future__ import annotations

from pathlib import Path

import pytest

from mishkat.config import Settings
from mishkat.index.embeddings import HashingEmbedder
from mishkat.retrieval.hybrid import HybridRetriever, RetrievalError, RetrievalMode
from mishkat.retrieval.rerank import NullReranker, Reranker, build_reranker
from mishkat.retrieval.rrf import DEFAULT_RRF_K, reciprocal_rank_fusion
from mishkat.schemas import Chunk, Language, Locator, LocatorKind, RetrievedChunk, SourceKind

# ------------------------------------------------------------------------- RRF


def test_rrf_scores_by_rank_not_by_score() -> None:
    """A tiny BM25 score at rank 1 must beat a huge one at rank 5."""
    fused = reciprocal_rank_fusion(
        {"dense": [("a", 0.01), ("b", 0.99)], "lexical": [("b", 300.0), ("a", 0.1)]}
    )
    assert {result.key for result in fused} == {"a", "b"}
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_rewards_agreement_between_retrievers() -> None:
    fused = reciprocal_rank_fusion(
        {"dense": [("agreed", 1.0), ("dense_only", 0.9)], "lexical": [("agreed", 5.0)]}
    )
    assert fused[0].key == "agreed"
    assert fused[0].ranks == {"dense": 1, "lexical": 1}


def test_rrf_records_ranks_and_raw_scores() -> None:
    fused = reciprocal_rank_fusion({"dense": [("x", 0.5)], "lexical": [("y", 9.0), ("x", 3.0)]})
    entry = next(result for result in fused if result.key == "x")
    assert entry.ranks == {"dense": 1, "lexical": 2}
    assert entry.raw_scores == {"dense": 0.5, "lexical": 3.0}


def test_rrf_weights_shift_the_balance() -> None:
    lists = {"dense": [("d", 1.0)], "lexical": [("l", 1.0)]}
    assert reciprocal_rank_fusion(lists, weights={"dense": 3.0})[0].key == "d"
    assert reciprocal_rank_fusion(lists, weights={"lexical": 3.0})[0].key == "l"


def test_rrf_k_flattens_top_ranks() -> None:
    lists = {"dense": [("a", 1.0), ("b", 0.9)]}
    small_k = reciprocal_rank_fusion(lists, k=1)
    large_k = reciprocal_rank_fusion(lists, k=1000)
    small_gap = small_k[0].score - small_k[1].score
    large_gap = large_k[0].score - large_k[1].score
    assert small_gap > large_gap


def test_rrf_limit_and_determinism() -> None:
    lists = {"dense": [("a", 1.0), ("b", 1.0), ("c", 1.0)]}
    assert len(reciprocal_rank_fusion(lists, limit=2)) == 2
    assert [r.key for r in reciprocal_rank_fusion({"x": [("b", 1.0)], "y": [("a", 1.0)]})] == [
        "a",
        "b",
    ]


def test_rrf_handles_empty_and_rejects_bad_k() -> None:
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"dense": []}) == []
    with pytest.raises(ValueError, match="must be >= 1"):
        reciprocal_rank_fusion({"dense": [("a", 1.0)]}, k=0)


def test_default_rrf_k_is_the_published_constant() -> None:
    assert DEFAULT_RRF_K == 60


# ------------------------------------------------------------------ retrieval mode


@pytest.mark.parametrize(
    ("mode", "dense", "lexical", "rerank"),
    [
        (RetrievalMode.DENSE, True, False, False),
        (RetrievalMode.LEXICAL, False, True, False),
        (RetrievalMode.HYBRID, True, True, False),
        (RetrievalMode.HYBRID_RERANK, True, True, True),
    ],
)
def test_retrieval_mode_flags(
    mode: RetrievalMode, dense: bool, lexical: bool, rerank: bool
) -> None:
    assert mode.uses_dense is dense
    assert mode.uses_lexical is lexical
    assert mode.uses_reranker is rerank


# --------------------------------------------------------------------- retriever


@pytest.fixture
def retriever(indexed: Settings) -> HybridRetriever:
    return HybridRetriever(indexed, embedder=HashingEmbedder(), reranker=NullReranker())


def source_names(hits: list[RetrievedChunk]) -> list[str]:
    return [Path(hit.chunk.source_path).name for hit in hits]


@pytest.mark.parametrize("mode", list(RetrievalMode))
def test_every_mode_finds_the_english_answer(
    retriever: HybridRetriever, mode: RetrievalMode
) -> None:
    hits = retriever.search("what are the default beta values for Adam", top_k=3, mode=mode)
    assert hits
    assert "optimisation.md" in source_names(hits)


@pytest.mark.parametrize("mode", list(RetrievalMode))
def test_every_mode_finds_the_arabic_answer(
    retriever: HybridRetriever, mode: RetrievalMode
) -> None:
    hits = retriever.search("كيف تعمل خوارزمية المتوسطات-ك؟", top_k=3, mode=mode)
    assert hits
    assert "arabic_clustering.md" in source_names(hits)


def test_results_are_ranked_from_one(retriever: HybridRetriever) -> None:
    hits = retriever.search("attention", top_k=5, mode=RetrievalMode.HYBRID)
    assert [hit.rank for hit in hits] == list(range(1, len(hits) + 1))


def test_top_k_is_respected(retriever: HybridRetriever) -> None:
    assert len(retriever.search("attention", top_k=2, mode=RetrievalMode.HYBRID)) <= 2


def test_hybrid_records_both_retriever_ranks(retriever: HybridRetriever) -> None:
    hits = retriever.search("softmax square root of d_k", top_k=5, mode=RetrievalMode.HYBRID)
    assert any(hit.dense_rank is not None for hit in hits)
    assert any(hit.lexical_rank is not None for hit in hits)
    assert any(hit.scores.rrf is not None for hit in hits)


def test_single_retriever_modes_report_no_rrf_score(retriever: HybridRetriever) -> None:
    """Reporting a fusion score when nothing was fused would be theatre."""
    for mode in (RetrievalMode.DENSE, RetrievalMode.LEXICAL):
        for hit in retriever.search("attention", top_k=3, mode=mode):
            assert hit.scores.rrf is None


def test_dense_mode_populates_only_dense_scores(retriever: HybridRetriever) -> None:
    for hit in retriever.search("attention", top_k=3, mode=RetrievalMode.DENSE):
        assert hit.scores.dense is not None
        assert hit.scores.lexical is None


def test_language_filter_restricts_results(retriever: HybridRetriever) -> None:
    arabic = retriever.search("attention", top_k=5, mode=RetrievalMode.HYBRID, language="ar")
    assert arabic
    assert all(hit.chunk.language is Language.ARABIC for hit in arabic)

    english = retriever.search("attention", top_k=5, mode=RetrievalMode.HYBRID, language="en")
    assert english
    assert all(hit.chunk.language is Language.ENGLISH for hit in english)


def test_doc_filter_restricts_results(retriever: HybridRetriever, indexed: Settings) -> None:
    from mishkat.index.builder import load_manifest

    manifest = load_manifest(indexed)
    assert manifest is not None
    target = next(doc for doc in manifest.documents if "optimisation" in doc.source_path)
    hits = retriever.search(
        "attention", top_k=5, mode=RetrievalMode.HYBRID, doc_ids=[target.doc_id]
    )
    assert hits
    assert all(hit.chunk.doc_id == target.doc_id for hit in hits)


def test_empty_query_returns_nothing(retriever: HybridRetriever) -> None:
    assert retriever.search("   ", mode=RetrievalMode.HYBRID) == []


def test_all_stopword_query_still_works_via_the_dense_leg(retriever: HybridRetriever) -> None:
    """BM25 analyses "what is it" to nothing; hybrid must not fall over."""
    assert retriever.search("what is it", top_k=3, mode=RetrievalMode.HYBRID) is not None


def test_timed_search_reports_milliseconds(retriever: HybridRetriever) -> None:
    hits, elapsed = retriever.timed_search("attention", top_k=3, mode=RetrievalMode.HYBRID)
    assert hits
    assert elapsed > 0


def test_retrieved_chunks_keep_full_provenance(retriever: HybridRetriever) -> None:
    hit = retriever.search("Adam optimiser beta", top_k=1, mode=RetrievalMode.HYBRID)[0]
    assert hit.chunk.source_path
    assert hit.chunk.locator.label
    assert hit.chunk.char_end > hit.chunk.char_start
    assert hit.chunk.title


# ---------------------------------------------------------------------- reranker


def _hit(chunk_id: str, rank: int) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        doc_id="d",
        source_path="x.md",
        title="T",
        source_kind=SourceKind.MARKDOWN,
        text=f"text {chunk_id}",
        normalized_text=f"text {chunk_id}",
        locator=Locator(kind=LocatorKind.PAGE, number=1),
    )
    return RetrievedChunk(chunk=chunk, rank=rank)


def test_null_reranker_preserves_order_and_truncates() -> None:
    reranker: Reranker = NullReranker()
    hits = [_hit("a", 1), _hit("b", 2), _hit("c", 3)]
    assert [hit.chunk.chunk_id for hit in reranker.rerank("q", hits)] == ["a", "b", "c"]
    assert len(reranker.rerank("q", hits, top_k=2)) == 2
    assert reranker.available is False


def test_build_reranker_bypasses_when_disabled() -> None:
    reranker = build_reranker(Settings(_env_file=None, rerank_enabled=False))
    assert isinstance(reranker, NullReranker)


def test_build_reranker_bypasses_when_the_model_is_missing() -> None:
    """A failed model load degrades the product; it must never take it down."""
    settings = Settings(
        _env_file=None, rerank_enabled=True, reranker_model="definitely/not-real-xyz"
    )
    assert isinstance(build_reranker(settings), NullReranker)


def test_retriever_with_no_retrievers_selected_raises(indexed: Settings) -> None:
    """The guard exists so a future mode cannot silently return an empty ranking."""

    class NoRetrievers:
        uses_dense = False
        uses_lexical = False
        uses_reranker = False

    retriever = HybridRetriever(indexed, embedder=HashingEmbedder(), reranker=NullReranker())
    with pytest.raises(RetrievalError, match="selected no retrievers"):
        retriever.search("attention", mode=NoRetrievers())  # type: ignore[arg-type]
