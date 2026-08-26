"""Cross-encoder reranking, with a graceful bypass.

A bi-encoder embeds query and passage independently, which is what makes the index
pre-computable — and also means the two never interact before scoring. A cross-encoder
concatenates them and runs a transformer over the pair, so every query token attends to
every passage token. It is much more accurate and far too expensive to run over a whole
corpus, hence the standard two-stage shape: retrieve ~30 candidates cheaply, rerank
those, keep the top handful.

The bypass matters as much as the model. If the reranker cannot be loaded — no ML
extra installed, a failed download, `MISHKAT_RERANK_ENABLED=false`, or a CI runner with
no model at all — :class:`NullReranker` passes the fused order straight through. The
product gets worse; it does not stop working.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from mishkat.config import Settings, get_settings
from mishkat.index.embeddings import resolve_device
from mishkat.observability import get_logger, stage
from mishkat.schemas import RetrievedChunk

log = get_logger(__name__)


class RerankerError(RuntimeError):
    """The reranker model could not be loaded."""


class Reranker(ABC):
    """Reorders retrieved chunks by cross-encoder relevance."""

    name: str = "abstract"
    #: False when this is a bypass rather than a real model.
    available: bool = False

    @abstractmethod
    def rerank(
        self, query: str, results: list[RetrievedChunk], *, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        """Return ``results`` reordered, with ``scores.rerank`` populated."""


class NullReranker(Reranker):
    """The documented bypass: keep the fused order, change nothing."""

    name = "bypass"
    available = False

    def rerank(
        self, query: str, results: list[RetrievedChunk], *, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        del query
        return results[:top_k] if top_k is not None else results


class CrossEncoderReranker(Reranker):
    """BGE-reranker-v2-m3 — multilingual, and strong on Arabic-English pairs."""

    def __init__(self, model_name: str, settings: Settings) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RerankerError(
                "sentence-transformers is not installed; run `uv sync --all-extras`"
            ) from exc

        device = resolve_device(settings.embedding_device)
        settings.models_dir.mkdir(parents=True, exist_ok=True)
        model_kwargs = _half_precision_kwargs(device)
        with stage(None, "reranker.load", model=model_name, device=device):
            try:
                self._model = CrossEncoder(
                    model_name,
                    device=device,
                    max_length=settings.rerank_max_length,
                    cache_folder=str(settings.models_dir),
                    model_kwargs=model_kwargs,
                )
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                raise RerankerError(f"could not load reranker {model_name!r}: {exc}") from exc

        self.name = model_name
        self.available = True
        self._batch_size = settings.rerank_batch_size
        log.info(
            "reranker.ready",
            model=model_name,
            device=device,
            half_precision=bool(model_kwargs),
        )

    def rerank(
        self, query: str, results: list[RetrievedChunk], *, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        if not results:
            return []

        pairs = [[query, self._passage(result)] for result in results]
        try:
            raw: Any = self._model.predict(
                pairs, batch_size=self._batch_size, show_progress_bar=False
            )
        except (RuntimeError, ValueError) as exc:
            log.warning("reranker.failed_bypassing", error=str(exc), candidates=len(results))
            return results[:top_k] if top_k is not None else results

        scored = [
            result.model_copy(
                update={"scores": result.scores.model_copy(update={"rerank": float(score)})}
            )
            for result, score in zip(results, raw, strict=True)
        ]
        scored.sort(key=lambda item: (-(item.scores.rerank or 0.0), item.chunk.chunk_id))
        reranked = [item.model_copy(update={"rank": rank}) for rank, item in enumerate(scored, 1)]
        return reranked[:top_k] if top_k is not None else reranked

    @staticmethod
    def _passage(result: RetrievedChunk) -> str:
        """The text handed to the cross-encoder — same context the embedder saw."""
        chunk = result.chunk
        context = " › ".join(filter(None, [chunk.title, *chunk.heading_path]))
        return f"{context}\n{chunk.text}" if context else chunk.text


def _half_precision_kwargs(device: str) -> dict[str, Any]:
    """fp16 weights on an accelerator; full precision on CPU.

    Measured on the M3 Pro: 24 pairs at 512 tokens take 1.23 s in fp16 against 1.52 s
    in fp32, with identical scores to three decimal places. On CPU fp16 has no kernel
    support and is slower, so it is not requested there.
    """
    if device not in {"mps", "cuda"}:
        return {}
    try:
        import torch
    except ImportError:
        return {}
    return {"torch_dtype": torch.float16}


def build_reranker(settings: Settings | None = None) -> Reranker:
    """Construct the configured reranker, bypassing on any failure."""
    config = settings or get_settings()
    if not config.rerank_enabled:
        log.info("reranker.disabled")
        return NullReranker()
    try:
        return CrossEncoderReranker(config.reranker_model, config)
    except RerankerError as exc:
        log.warning("reranker.unavailable_bypassing", error=str(exc))
        return NullReranker()
