"""Request and response models for the HTTP API.

These are deliberately separate from the domain models in :mod:`mishkat.schemas`. The
wire format is a contract with the frontend and should be free to change — adding a
display label, flattening a locator — without dragging the ingestion pipeline with it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from mishkat.schemas import Answer, Citation, Language, RetrievedChunk


class AskRequest(BaseModel):
    """A question, plus the retrieval knobs the UI exposes."""

    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=30)
    mode: Literal["dense", "bm25", "hybrid", "hybrid+rerank"] = "hybrid+rerank"
    language: Literal["ar", "en", ""] = ""
    doc_ids: list[str] = Field(default_factory=list, max_length=100)


class SearchRequest(BaseModel):
    """Retrieval without generation, used by the library's search box."""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=50)
    mode: Literal["dense", "bm25", "hybrid", "hybrid+rerank"] = "hybrid"
    language: Literal["ar", "en", ""] = ""


class LocatorView(BaseModel):
    """A locator flattened for the frontend, with both language labels."""

    kind: str
    label: str
    label_ar: str
    page: int | None = None
    slide: int | None = None
    start_seconds: float | None = None
    end_seconds: float | None = None
    anchor: str | None = None


class CitationView(BaseModel):
    """A citation as the UI needs it: enough to render a chip and open the source."""

    marker: int
    chunk_id: str
    doc_id: str
    title: str
    source_path: str
    source_name: str
    source_kind: str
    locator: LocatorView
    quote: str
    char_start: int
    char_end: int
    score: float
    derived: bool


class PassageView(BaseModel):
    """A retrieved passage with its ranking provenance."""

    chunk_id: str
    doc_id: str
    title: str
    source_path: str
    source_name: str
    source_kind: str
    locator: LocatorView
    text: str
    heading_trail: str
    language: str
    score: float
    rank: int
    dense_rank: int | None = None
    lexical_rank: int | None = None


class AnswerResponse(BaseModel):
    """A complete, non-streamed answer."""

    question: str
    answer: str
    refused: bool
    language: str
    citations: list[CitationView]
    passages: list[PassageView]
    trace_id: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    generation_ms: float = 0.0
    tokens_per_second: float = 0.0


class SearchResponse(BaseModel):
    """Ranked passages for a raw search."""

    query: str
    mode: str
    passages: list[PassageView]
    elapsed_ms: float


class DocumentView(BaseModel):
    """One document in the library."""

    doc_id: str
    title: str
    source_path: str
    source_name: str
    source_kind: str
    language: str
    units: int
    chunks: int
    used_ocr: bool


class LibraryResponse(BaseModel):
    """Everything indexed, plus how it was indexed."""

    documents: list[DocumentView]
    chunk_count: int
    document_count: int
    embedding_model: str
    embedding_dimension: int
    built_at: str
    build_seconds: float
    language_counts: dict[str, int]


class HealthResponse(BaseModel):
    """Liveness plus the state of every dependency."""

    status: Literal["ok", "degraded"]
    version: str
    index_ready: bool
    index_detail: str
    llm_ready: bool
    llm_detail: str
    llm_provider: str
    embedding_model: str
    rerank_enabled: bool
    device: str


class ErrorResponse(BaseModel):
    """A structured error, always carrying the trace id."""

    error: str
    detail: str = ""
    trace_id: str | None = None


# --------------------------------------------------------------------- converters


def to_locator_view(locator: object) -> LocatorView:
    """Flatten a domain :class:`~mishkat.schemas.Locator` for the wire."""
    from mishkat.schemas import Locator, LocatorKind

    if not isinstance(locator, Locator):
        raise TypeError(f"expected a Locator, got {type(locator).__name__}")
    return LocatorView(
        kind=locator.kind.value,
        label=locator.label,
        label_ar=locator.label_ar,
        page=locator.number if locator.kind is LocatorKind.PAGE else None,
        slide=locator.number if locator.kind is LocatorKind.SLIDE else None,
        start_seconds=locator.start_seconds,
        end_seconds=locator.end_seconds,
        anchor=locator.anchor,
    )


def to_citation_view(citation: Citation) -> CitationView:
    from pathlib import Path

    return CitationView(
        marker=citation.marker,
        chunk_id=citation.chunk_id,
        doc_id=citation.doc_id,
        title=citation.title,
        source_path=citation.source_path,
        source_name=Path(citation.source_path).name,
        source_kind=citation.source_kind.value,
        locator=to_locator_view(citation.locator),
        quote=citation.quote,
        char_start=citation.char_start,
        char_end=citation.char_end,
        score=citation.score,
        derived=citation.derived,
    )


def to_passage_view(hit: RetrievedChunk) -> PassageView:
    from pathlib import Path

    chunk = hit.chunk
    return PassageView(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        title=chunk.title,
        source_path=chunk.source_path,
        source_name=Path(chunk.source_path).name,
        source_kind=chunk.source_kind.value,
        locator=to_locator_view(chunk.locator),
        text=chunk.text,
        heading_trail=chunk.heading_trail,
        language=chunk.language.value,
        score=hit.score,
        rank=hit.rank,
        dense_rank=hit.dense_rank,
        lexical_rank=hit.lexical_rank,
    )


def to_answer_response(answer: Answer) -> AnswerResponse:
    return AnswerResponse(
        question=answer.question,
        answer=answer.text,
        refused=answer.refused,
        language=answer.language.value if isinstance(answer.language, Language) else "unknown",
        citations=[to_citation_view(citation) for citation in answer.citations],
        passages=[to_passage_view(hit) for hit in answer.retrieved],
        trace_id=answer.trace_id,
        prompt_tokens=answer.usage.prompt_tokens,
        completion_tokens=answer.usage.completion_tokens,
        generation_ms=round(answer.usage.generation_ms, 1),
        tokens_per_second=round(answer.usage.tokens_per_second, 2),
    )
