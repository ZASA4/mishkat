"""Index construction: embeddings, LanceDB, BM25 and the manifest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mishkat.config import Settings
from mishkat.index.builder import IndexBuilder, IndexBuildError, index_is_stale, load_manifest
from mishkat.index.embeddings import (
    HASH_EMBEDDING_DIM,
    Embedder,
    HashingEmbedder,
    build_embedder,
    l2_normalise,
    resolve_device,
)
from mishkat.index.lexical import BM25Index, LexicalIndexError, analyze_chunk
from mishkat.index.vectorstore import LanceVectorStore, VectorStoreError
from mishkat.schemas import Chunk, Language, Locator, LocatorKind, SourceKind


def make_chunk(index: int, text: str, language: Language = Language.ENGLISH) -> Chunk:
    from mishkat.arabic import normalize_for_index

    return Chunk(
        chunk_id=f"doc-1:{index:04d}",
        doc_id="doc-1",
        source_path="sample_docs/x.md",
        title="Test Lecture",
        source_kind=SourceKind.MARKDOWN,
        text=text,
        normalized_text=normalize_for_index(text),
        locator=Locator(kind=LocatorKind.PAGE, number=index + 1),
        language=language,
        ordinal=index,
        char_end=len(text),
        token_count=len(text.split()),
    )


# ------------------------------------------------------------------- embeddings


def test_l2_normalise_makes_unit_rows() -> None:
    matrix = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normalised = l2_normalise(matrix)
    assert np.allclose(np.linalg.norm(normalised[0]), 1.0)
    assert np.allclose(normalised[1], 0.0)  # a zero row stays zero, never NaN


def test_hashing_embedder_is_deterministic() -> None:
    first = HashingEmbedder().encode_documents(["self attention"])
    second = HashingEmbedder().encode_documents(["self attention"])
    assert np.array_equal(first, second)


def test_hashing_embedder_shape_and_norm() -> None:
    embedder = HashingEmbedder()
    vectors = embedder.encode_documents(["a", "b", "c"])
    assert vectors.shape == (3, HASH_EMBEDDING_DIM)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_hashing_embedder_ranks_the_relevant_document_first() -> None:
    embedder = HashingEmbedder()
    documents = embedder.encode_documents(
        [
            "self attention weighs every token against every other token",
            "gradient descent uses a learning rate alpha",
            "الانتباه الذاتي يزن كل رمز مقابل كل رمز اخر",
        ]
    )
    english = documents @ embedder.encode_query("what is self attention")
    arabic = documents @ embedder.encode_query("ما هو الانتباه الذاتي")
    assert int(np.argmax(english)) == 0
    assert int(np.argmax(arabic)) == 2


def test_hashing_embedder_is_diacritic_insensitive() -> None:
    """It shares the Arabic normalisation pipeline, so orthography must not matter."""
    embedder = HashingEmbedder()
    with_marks = embedder.encode_documents(["الطَّالِبُ يَقْرَأُ"])
    without = embedder.encode_documents(["الطالب يقرا"])
    assert float((with_marks @ without.T)[0, 0]) > 0.99


def test_hashing_embedder_handles_empty_input() -> None:
    assert HashingEmbedder().encode_documents([]).shape == (0, HASH_EMBEDDING_DIM)


def test_build_embedder_honours_the_test_sentinel() -> None:
    embedder = build_embedder(Settings(_env_file=None, embedding_model="hash-test"))
    assert isinstance(embedder, HashingEmbedder)
    assert embedder.name == "hash-test"


def test_build_embedder_falls_back_when_every_model_fails() -> None:
    """The documented fallback chain must degrade, never crash."""
    settings = Settings(
        _env_file=None,
        embedding_model="definitely/not-a-real-model-xyz",
        embedding_fallback_model="also/not-real-xyz",
    )
    embedder = build_embedder(settings)
    assert isinstance(embedder, HashingEmbedder)


@pytest.mark.parametrize("requested", ["cpu", "cuda", "mps"])
def test_resolve_device_passes_explicit_choices_through(requested: str) -> None:
    assert resolve_device(requested) == requested


def test_resolve_device_auto_returns_something_real() -> None:
    assert resolve_device("auto") in {"cpu", "cuda", "mps"}


def test_encode_query_returns_one_dimension() -> None:
    assert HashingEmbedder().encode_query("hello").ndim == 1


# ------------------------------------------------------------------ vector store


def test_vector_store_round_trips_a_chunk_exactly(tmp_path: Path) -> None:
    """The payload is the whole model, so provenance cannot be lost in storage."""
    embedder: Embedder = HashingEmbedder()
    chunks = [make_chunk(0, "self attention"), make_chunk(1, "gradient descent")]
    vectors = embedder.encode_documents([chunk.text for chunk in chunks])

    store = LanceVectorStore(tmp_path / "lance", embedder.dimension)
    assert store.write(chunks, vectors) == 2
    assert store.count() == 2

    restored = store.get("doc-1:0000")
    assert restored is not None
    assert restored.model_dump() == chunks[0].model_dump()


def test_vector_store_search_orders_by_similarity(tmp_path: Path) -> None:
    embedder = HashingEmbedder()
    chunks = [
        make_chunk(0, "self attention weighs tokens against tokens"),
        make_chunk(1, "gradient descent learning rate alpha"),
    ]
    vectors = embedder.encode_documents([chunk.text for chunk in chunks])
    store = LanceVectorStore(tmp_path / "lance", embedder.dimension)
    store.write(chunks, vectors)

    results = store.search(embedder.encode_query("what is self attention"), limit=2)
    assert results[0][0].chunk_id == "doc-1:0000"
    assert results[0][1] > results[1][1]


def test_vector_store_filters_by_language(tmp_path: Path) -> None:
    embedder = HashingEmbedder()
    chunks = [
        make_chunk(0, "self attention", Language.ENGLISH),
        make_chunk(1, "الانتباه الذاتي", Language.ARABIC),
    ]
    vectors = embedder.encode_documents([chunk.text for chunk in chunks])
    store = LanceVectorStore(tmp_path / "lance", embedder.dimension)
    store.write(chunks, vectors)

    results = store.search(embedder.encode_query("attention"), limit=5, language="ar")
    assert [chunk.chunk_id for chunk, _ in results] == ["doc-1:0001"]


def test_vector_store_filters_by_doc_id(tmp_path: Path) -> None:
    embedder = HashingEmbedder()
    chunks = [make_chunk(0, "one"), make_chunk(1, "two")]
    vectors = embedder.encode_documents([chunk.text for chunk in chunks])
    store = LanceVectorStore(tmp_path / "lance", embedder.dimension)
    store.write(chunks, vectors)

    assert store.search(embedder.encode_query("one"), 5, doc_ids=["nope"]) == []
    assert len(store.search(embedder.encode_query("one"), 5, doc_ids=["doc-1"])) == 2


def test_vector_store_rejects_a_dimension_mismatch(tmp_path: Path) -> None:
    store = LanceVectorStore(tmp_path / "lance", dimension=8)
    with pytest.raises(VectorStoreError, match="dimension mismatch"):
        store.write([make_chunk(0, "x")], np.zeros((1, 4), dtype=np.float32))


def test_vector_store_rejects_mismatched_counts(tmp_path: Path) -> None:
    store = LanceVectorStore(tmp_path / "lance", dimension=4)
    with pytest.raises(VectorStoreError, match="count mismatch"):
        store.write([make_chunk(0, "x")], np.zeros((3, 4), dtype=np.float32))


def test_vector_store_refuses_an_empty_index(tmp_path: Path) -> None:
    store = LanceVectorStore(tmp_path / "lance", dimension=4)
    with pytest.raises(VectorStoreError, match="empty index"):
        store.write([], np.zeros((0, 4), dtype=np.float32))


def test_vector_store_raises_before_it_is_built(tmp_path: Path) -> None:
    store = LanceVectorStore(tmp_path / "lance", dimension=4)
    assert store.exists is False
    with pytest.raises(VectorStoreError, match="no index at"):
        store.count()


def test_vector_store_escapes_quotes_in_ids(tmp_path: Path) -> None:
    """A file named `it's mine.pdf` must not be able to break the SQL filter."""
    embedder = HashingEmbedder()
    chunk = make_chunk(0, "content").model_copy(update={"chunk_id": "it's:0000"})
    vectors = embedder.encode_documents([chunk.text])
    store = LanceVectorStore(tmp_path / "lance", embedder.dimension)
    store.write([chunk], vectors)
    assert store.get("it's:0000") is not None


def test_vector_store_drop_removes_the_directory(tmp_path: Path) -> None:
    embedder = HashingEmbedder()
    store = LanceVectorStore(tmp_path / "lance", embedder.dimension)
    store.write([make_chunk(0, "x")], embedder.encode_documents(["x"]))
    store.drop()
    assert not (tmp_path / "lance").exists()


# --------------------------------------------------------------------- BM25 index


def test_analyze_chunk_indexes_title_and_headings() -> None:
    chunk = make_chunk(0, "the body sentence").model_copy(
        update={"title": "Attention", "heading_path": ["Multi-head"]}
    )
    tokens = analyze_chunk(chunk)
    assert "attention" in tokens
    assert "multi" in tokens
    assert "body" in tokens


def test_bm25_finds_the_right_chunk(tmp_path: Path) -> None:
    chunks = [
        make_chunk(0, "self attention weighs every token against every other token"),
        make_chunk(1, "gradient descent uses a learning rate alpha"),
    ]
    index = BM25Index(tmp_path / "bm25")
    assert index.build(chunks) == 2
    results = index.search("learning rate", limit=2)
    assert results[0][0] == "doc-1:0001"


def test_bm25_matches_arabic_across_orthographic_variants(tmp_path: Path) -> None:
    chunks = [make_chunk(0, "درس الطَّالِبُ مسألة الانحدار", Language.ARABIC)]
    index = BM25Index(tmp_path / "bm25")
    index.build(chunks)
    assert index.search("الطالب", limit=1)
    assert index.search("مسالة", limit=1)


def test_bm25_returns_nothing_for_an_all_stopword_query(tmp_path: Path) -> None:
    index = BM25Index(tmp_path / "bm25")
    index.build([make_chunk(0, "self attention")])
    assert index.search("what is it", limit=5) == []


def test_bm25_persists_and_reloads(tmp_path: Path) -> None:
    chunks = [make_chunk(0, "reciprocal rank fusion"), make_chunk(1, "cross encoder reranking")]
    BM25Index(tmp_path / "bm25").build(chunks)

    reopened = BM25Index(tmp_path / "bm25")
    assert reopened.exists
    reopened.load()
    assert len(reopened) == 2
    assert reopened.search("fusion", limit=1)[0][0] == "doc-1:0000"


def test_bm25_refuses_an_empty_corpus(tmp_path: Path) -> None:
    with pytest.raises(LexicalIndexError, match="empty lexical index"):
        BM25Index(tmp_path / "bm25").build([])


def test_bm25_raises_before_it_is_built(tmp_path: Path) -> None:
    with pytest.raises(LexicalIndexError, match="no lexical index"):
        BM25Index(tmp_path / "bm25").search("anything", limit=1)


def test_bm25_score_distribution(tmp_path: Path) -> None:
    index = BM25Index(tmp_path / "bm25")
    index.build([make_chunk(0, "reciprocal rank fusion"), make_chunk(1, "cross encoder")])
    stats = index.score_distribution()
    assert stats["documents"] == 2
    assert stats["vocabulary"] > 0


def test_bm25_drop(tmp_path: Path) -> None:
    index = BM25Index(tmp_path / "bm25")
    index.build([make_chunk(0, "x y z")])
    index.drop()
    assert not index.exists


# ---------------------------------------------------------------------- builder


def test_builder_produces_a_manifest(indexed: Settings) -> None:
    manifest = load_manifest(indexed)
    assert manifest is not None
    assert manifest.embedding_model == "hash-test"
    assert manifest.embedding_dimension == HASH_EMBEDDING_DIM
    assert manifest.document_count == 4
    assert manifest.chunk_count >= 8
    assert set(manifest.stage_seconds) == {"ingest", "chunk", "embed", "persist"}
    assert manifest.build_seconds > 0


def test_manifest_language_counts_cover_both(indexed: Settings) -> None:
    manifest = load_manifest(indexed)
    assert manifest is not None
    assert manifest.language_counts.get("ar", 0) > 0
    assert manifest.language_counts.get("en", 0) > 0


def test_builder_refuses_an_empty_corpus(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", embedding_model="hash-test")
    with pytest.raises(IndexBuildError, match="no ingestible documents"):
        IndexBuilder(settings).build(empty)


def test_index_is_stale_detects_a_model_change(indexed: Settings) -> None:
    class OtherEmbedder(HashingEmbedder):
        name = "some/other-model"

    assert index_is_stale(HashingEmbedder(), indexed) is None
    reason = index_is_stale(OtherEmbedder(), indexed)
    assert reason is not None
    assert "other-model" in reason


def test_index_is_stale_detects_a_dimension_change(indexed: Settings) -> None:
    smaller = HashingEmbedder(dimension=64)
    reason = index_is_stale(smaller, indexed)
    assert reason is not None
    assert "dimensional" in reason


def test_index_is_stale_reports_a_missing_index(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "nothing")
    assert index_is_stale(HashingEmbedder(), settings) == "no index has been built yet"


def test_load_manifest_returns_none_without_an_index(tmp_path: Path) -> None:
    assert load_manifest(Settings(_env_file=None, data_dir=tmp_path / "nothing")) is None
