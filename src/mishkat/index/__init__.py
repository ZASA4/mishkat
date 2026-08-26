"""Index construction and storage: embeddings, LanceDB and BM25."""

from mishkat.index.builder import (
    DocumentSummary,
    IndexBuilder,
    IndexBuildError,
    IndexManifest,
    index_is_stale,
    load_manifest,
)
from mishkat.index.embeddings import (
    Embedder,
    EmbeddingError,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    build_embedder,
    l2_normalise,
    resolve_device,
)
from mishkat.index.lexical import BM25Index, LexicalIndexError, analyze_chunk
from mishkat.index.vectorstore import LanceVectorStore, VectorStoreError

__all__ = [
    "BM25Index",
    "DocumentSummary",
    "Embedder",
    "EmbeddingError",
    "HashingEmbedder",
    "IndexBuildError",
    "IndexBuilder",
    "IndexManifest",
    "LanceVectorStore",
    "LexicalIndexError",
    "SentenceTransformerEmbedder",
    "VectorStoreError",
    "analyze_chunk",
    "build_embedder",
    "index_is_stale",
    "l2_normalise",
    "load_manifest",
    "resolve_device",
]
