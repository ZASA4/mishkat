"""Index building: corpus directory in, queryable hybrid index out.

The builder writes three things to ``data/index``: the LanceDB table, the BM25 index,
and a manifest. The manifest is what makes the index *auditable* — it records which
embedding model produced the vectors, which chunking parameters were used and how long
each stage took, so a stale or mismatched index is detected at load time instead of
producing quietly wrong answers.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from mishkat.chunking import chunk_document, embedding_text
from mishkat.config import Settings, get_settings
from mishkat.index.embeddings import Embedder, build_embedder
from mishkat.index.lexical import BM25Index
from mishkat.index.vectorstore import LanceVectorStore
from mishkat.ingest.registry import ParserRegistry
from mishkat.observability import Trace, get_logger, stage
from mishkat.schemas import Chunk

log = get_logger(__name__)


class IndexBuildError(RuntimeError):
    """The index could not be built."""


class DocumentSummary(BaseModel):
    """What one source file contributed to the index."""

    doc_id: str
    source_path: str
    title: str
    source_kind: str
    language: str
    units: int
    chunks: int
    used_ocr: bool = False


class IndexManifest(BaseModel):
    """Everything needed to decide whether an index is still valid."""

    built_at: datetime
    embedding_model: str
    embedding_dimension: int
    chunk_count: int
    document_count: int
    chunk_target_tokens: int
    chunk_overlap_ratio: float
    build_seconds: float
    stage_seconds: dict[str, float] = Field(default_factory=dict)
    documents: list[DocumentSummary] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)

    @property
    def language_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for document in self.documents:
            counts[document.language] = counts.get(document.language, 0) + document.chunks
        return counts


class IndexBuilder:
    """Orchestrates ingest → chunk → embed → persist."""

    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None) -> None:
        self._settings = settings or get_settings()
        self._embedder = embedder

    @property
    def embedder(self) -> Embedder:
        """The embedder, constructed lazily so `--help` never loads a model."""
        if self._embedder is None:
            self._embedder = build_embedder(self._settings)
        return self._embedder

    def build(self, corpus: Path, *, trace: Trace | None = None) -> IndexManifest:
        """Build the whole index from ``corpus`` and persist it."""
        started = time.perf_counter()
        settings = self._settings
        settings.ensure_dirs()

        registry = ParserRegistry(settings)
        with stage(trace, "ingest", corpus=str(corpus)) as meta:
            ingest_started = time.perf_counter()
            result = registry.ingest_directory(corpus)
            meta["documents"] = len(result.documents)
            meta["failures"] = len(result.failures)
            ingest_seconds = time.perf_counter() - ingest_started

        if not result.documents:
            raise IndexBuildError(
                f"no ingestible documents under {corpus}; supported extensions: "
                f"{sorted(registry.supported_suffixes)}"
            )

        with stage(trace, "chunk") as meta:
            chunk_started = time.perf_counter()
            chunks: list[Chunk] = []
            summaries: list[DocumentSummary] = []
            for document in result.documents:
                document_chunks = chunk_document(document, settings)
                chunks.extend(document_chunks)
                summaries.append(
                    DocumentSummary(
                        doc_id=document.doc_id,
                        source_path=document.source_path,
                        title=document.title,
                        source_kind=document.source_kind.value,
                        language=document.language.value,
                        units=len(document.units),
                        chunks=len(document_chunks),
                        used_ocr=document.used_ocr,
                    )
                )
            meta["chunks"] = len(chunks)
            chunk_seconds = time.perf_counter() - chunk_started

        if not chunks:
            raise IndexBuildError(f"{len(result.documents)} documents produced no chunks")

        embedder = self.embedder
        with stage(trace, "embed", model=embedder.name, chunks=len(chunks)) as meta:
            embed_started = time.perf_counter()
            vectors = embedder.encode_documents([embedding_text(chunk) for chunk in chunks])
            meta["dimension"] = int(vectors.shape[1])
            embed_seconds = time.perf_counter() - embed_started

        with stage(trace, "persist") as meta:
            persist_started = time.perf_counter()
            store = LanceVectorStore(settings.lance_dir, dimension=embedder.dimension)
            store.write(chunks, np.asarray(vectors, dtype=np.float32))
            lexical = BM25Index(settings.lexical_dir)
            lexical.build(chunks)
            meta["rows"] = len(chunks)
            persist_seconds = time.perf_counter() - persist_started

        manifest = IndexManifest(
            built_at=datetime.now(UTC),
            embedding_model=embedder.name,
            embedding_dimension=embedder.dimension,
            chunk_count=len(chunks),
            document_count=len(result.documents),
            chunk_target_tokens=settings.chunk_target_tokens,
            chunk_overlap_ratio=settings.chunk_overlap_ratio,
            build_seconds=round(time.perf_counter() - started, 3),
            stage_seconds={
                "ingest": round(ingest_seconds, 3),
                "chunk": round(chunk_seconds, 3),
                "embed": round(embed_seconds, 3),
                "persist": round(persist_seconds, 3),
            },
            documents=summaries,
            failures=[f"{path}: {error}" for path, error in result.failures],
        )
        settings.manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

        log.info(
            "index.built",
            chunks=manifest.chunk_count,
            documents=manifest.document_count,
            model=manifest.embedding_model,
            seconds=manifest.build_seconds,
            **manifest.stage_seconds,
        )
        return manifest


def load_manifest(settings: Settings | None = None) -> IndexManifest | None:
    """Read the manifest of the index on disk, or None if there is no index."""
    config = settings or get_settings()
    if not config.manifest_path.is_file():
        return None
    return IndexManifest.model_validate_json(config.manifest_path.read_text(encoding="utf-8"))


def index_is_stale(embedder: Embedder, settings: Settings | None = None) -> str | None:
    """Explain why the on-disk index cannot be used with ``embedder``, or None if it can.

    Querying a BGE-M3 index with vectors from a different model returns confident
    nonsense, so this check is a correctness guard, not a convenience.
    """
    manifest = load_manifest(settings)
    if manifest is None:
        return "no index has been built yet"
    if manifest.embedding_model != embedder.name:
        return (
            f"the index was built with {manifest.embedding_model!r} but the configured "
            f"embedder is {embedder.name!r}"
        )
    if manifest.embedding_dimension != embedder.dimension:
        return (
            f"the index has {manifest.embedding_dimension}-dimensional vectors but the "
            f"embedder produces {embedder.dimension}"
        )
    return None
