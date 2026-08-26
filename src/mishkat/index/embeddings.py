"""Dense embeddings: BGE-M3 on Metal, with two fallbacks that keep the product working.

Three implementations sit behind one interface:

``SentenceTransformerEmbedder``
    The real one. BGE-M3 by default — it is the strongest openly available model for
    Arabic-English retrieval and it shares one vector space across both languages, so
    an Arabic question can retrieve an English passage. Runs on MPS.

``HashingEmbedder``
    A deterministic character-n-gram hashing embedder selected by
    ``MISHKAT_EMBEDDING_MODEL=hash-test``. It is degenerate but *real*: the same
    interface, the same normalisation, actual lexical signal. CI therefore exercises
    the whole retrieval pipeline — fusion, ranking, citation mapping — without ever
    downloading two gigabytes of weights.

The documented fallback path (bge-m3 → multilingual-e5-small → hashing) means a model
that will not load degrades the product rather than crashing it.
"""

from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mishkat.arabic import normalize_for_index
from mishkat.config import HASH_TEST_EMBEDDER, Settings, get_settings
from mishkat.observability import get_logger, stage

log = get_logger(__name__)

Vector = NDArray[np.float32]

#: Dimension of the deterministic test embedder. Small enough to be fast, large
#: enough that hash collisions do not dominate the similarity.
HASH_EMBEDDING_DIM = 384

#: BGE-M3 was trained with an instruction-free query format, so no prefix is added.
#: E5 models were not — they require "query: " / "passage: " and silently lose several
#: points of nDCG without it.
_E5_QUERY_PREFIX = "query: "
_E5_PASSAGE_PREFIX = "passage: "


class EmbeddingError(RuntimeError):
    """No embedding backend could be constructed."""


class Embedder(ABC):
    """Encodes text into L2-normalised vectors."""

    #: The name reported in the index manifest, so a stale index is detectable.
    name: str = "abstract"
    #: Output dimension.
    dimension: int = 0

    @abstractmethod
    def encode_documents(self, texts: list[str]) -> Vector:
        """Encode passages. Returns an ``(n, dimension)`` float32 array."""

    @abstractmethod
    def encode_queries(self, texts: list[str]) -> Vector:
        """Encode queries. Returns an ``(n, dimension)`` float32 array."""

    def encode_query(self, text: str) -> Vector:
        """Encode a single query into a 1-D vector."""
        vector: Vector = self.encode_queries([text])[0]
        return vector


def l2_normalise(matrix: Vector) -> Vector:
    """Scale each row to unit length so cosine similarity is a plain dot product."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedder(Embedder):
    """A deterministic, dependency-free embedder used by the tests and by CI.

    Text is normalised with the same Arabic pipeline the real embedder sees, then
    hashed into a fixed-dimension bag of character 3-grams and word unigrams with
    sublinear term weighting. It behaves like a crude lexical model: good enough that
    relevant passages outrank irrelevant ones, so ranking, fusion and the eval harness
    are all genuinely exercised.
    """

    name = HASH_TEST_EMBEDDER

    def __init__(self, dimension: int = HASH_EMBEDDING_DIM) -> None:
        self.dimension = dimension

    def _encode(self, texts: list[str]) -> Vector:
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            normalized = normalize_for_index(text)
            counts: dict[int, float] = {}
            for token in normalized.split():
                self._accumulate(counts, f"w:{token}", 1.0)
                padded = f"^{token}$"
                for start in range(len(padded) - 2):
                    self._accumulate(counts, f"c:{padded[start : start + 3]}", 0.5)
            for bucket, weight in counts.items():
                matrix[row, bucket] += 1.0 + math.log(weight)
        return l2_normalise(matrix)

    def _accumulate(self, counts: dict[int, float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest, "big") % self.dimension
        counts[bucket] = counts.get(bucket, 0.0) + weight

    def encode_documents(self, texts: list[str]) -> Vector:
        return self._encode(texts)

    def encode_queries(self, texts: list[str]) -> Vector:
        return self._encode(texts)


class SentenceTransformerEmbedder(Embedder):
    """Wraps a sentence-transformers model, on MPS where available."""

    def __init__(self, model_name: str, settings: Settings) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed; run `uv sync --all-extras`"
            ) from exc

        device = resolve_device(settings.embedding_device)
        settings.models_dir.mkdir(parents=True, exist_ok=True)
        with stage(None, "embedder.load", model=model_name, device=device):
            try:
                self._model = SentenceTransformer(
                    model_name,
                    device=device,
                    cache_folder=str(settings.models_dir),
                )
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                raise EmbeddingError(f"could not load {model_name!r}: {exc}") from exc

        self._model.max_seq_length = min(
            settings.embedding_max_length,
            self._model.max_seq_length or settings.embedding_max_length,
        )
        self.name = model_name
        # sentence-transformers renamed this method in 5.x; support both.
        dimension_getter = getattr(
            self._model, "get_embedding_dimension", self._model.get_sentence_embedding_dimension
        )
        self.dimension = int(dimension_getter() or 0)
        self._batch_size = settings.embedding_batch_size
        self._needs_e5_prefix = "e5" in model_name.lower()
        log.info(
            "embedder.ready",
            model=model_name,
            device=device,
            dimension=self.dimension,
            max_seq_length=self._model.max_seq_length,
        )

    def _encode(self, texts: list[str], prefix: str) -> Vector:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        prepared = [prefix + text for text in texts] if prefix else texts
        vectors: Any = self._model.encode(
            prepared,
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_documents(self, texts: list[str]) -> Vector:
        return self._encode(texts, _E5_PASSAGE_PREFIX if self._needs_e5_prefix else "")

    def encode_queries(self, texts: list[str]) -> Vector:
        return self._encode(texts, _E5_QUERY_PREFIX if self._needs_e5_prefix else "")


def resolve_device(requested: str) -> str:
    """Turn ``auto`` into the best device actually present on this machine."""
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_embedder(settings: Settings | None = None) -> Embedder:
    """Construct the configured embedder, walking the documented fallback chain.

    ``bge-m3`` → ``multilingual-e5-small`` → deterministic hashing. Each failure is
    logged loudly; none of them takes the product down.
    """
    config = settings or get_settings()

    if config.uses_test_embedder:
        log.info("embedder.selected", model=HASH_TEST_EMBEDDER, reason="configured")
        return HashingEmbedder()

    candidates = [config.embedding_model, config.embedding_fallback_model]
    errors: list[str] = []
    for model_name in candidates:
        try:
            return SentenceTransformerEmbedder(model_name, config)
        except EmbeddingError as exc:
            errors.append(f"{model_name}: {exc}")
            log.warning("embedder.load_failed", model=model_name, error=str(exc))

    log.error("embedder.all_failed", errors=errors, falling_back_to=HASH_TEST_EMBEDDER)
    return HashingEmbedder()
