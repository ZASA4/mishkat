"""Asking questions: a blocking endpoint and a streaming one."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from mishkat.api.deps import AppState
from mishkat.api.schemas import (
    AnswerResponse,
    AskRequest,
    SearchRequest,
    SearchResponse,
    to_answer_response,
    to_citation_view,
    to_passage_view,
)
from mishkat.api.sse import SSE_HEADERS, format_event
from mishkat.llm.base import LLMError
from mishkat.observability import bind_trace, get_logger
from mishkat.retrieval.hybrid import RetrievalMode

log = get_logger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])


def _require_index(state: AppState) -> None:
    ready, detail = state.index_status()
    if not ready:
        raise HTTPException(status_code=503, detail=detail)


def _trace_id(request: Request) -> str | None:
    """The id minted by TraceHeaderMiddleware, so header and registry agree."""
    value = getattr(request.state, "trace_id", None)
    return str(value) if value else None


@router.post("/ask", response_model=AnswerResponse)
async def ask(request: Request, payload: AskRequest) -> AnswerResponse:
    """Answer a question and return everything at once."""
    state: AppState = request.app.state.mishkat
    _require_index(state)

    with bind_trace(
        "api.ask",
        trace_id=_trace_id(request),
        question=payload.question[:200],
        mode=payload.mode,
    ) as trace:
        try:
            answer = await state.engine.answer(
                payload.question,
                top_k=payload.top_k,
                mode=RetrievalMode(payload.mode),
                language=payload.language or None,
                doc_ids=payload.doc_ids or None,
                trace=trace,
            )
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return to_answer_response(answer)


@router.post("/ask/stream")
async def ask_stream(request: Request, payload: AskRequest) -> StreamingResponse:
    """Answer a question, streaming tokens as they are produced.

    Event order is fixed and the frontend depends on it: ``sources`` first (so citation
    chips can render before the first token), then ``token`` repeatedly, then
    ``citations`` with the resolved spans, then ``done``. ``error`` may replace the
    tail at any point.
    """
    state: AppState = request.app.state.mishkat
    _require_index(state)

    stream_trace_id = _trace_id(request)

    async def event_stream() -> AsyncIterator[str]:
        with bind_trace(
            "api.ask.stream",
            trace_id=stream_trace_id,
            question=payload.question[:200],
            mode=payload.mode,
        ) as trace:
            yield format_event("start", {"trace_id": trace.trace_id})
            try:
                async for event in state.engine.stream(
                    payload.question,
                    top_k=payload.top_k,
                    mode=RetrievalMode(payload.mode),
                    language=payload.language or None,
                    doc_ids=payload.doc_ids or None,
                    trace=trace,
                ):
                    # A client that navigates away should stop the generation rather
                    # than have the server keep burning tokens for nobody.
                    if await request.is_disconnected():
                        log.info("api.stream.client_disconnected", trace_id=trace.trace_id)
                        return

                    if event.kind == "sources":
                        yield format_event(
                            "sources",
                            {
                                "passages": [
                                    to_passage_view(hit).model_dump()
                                    for hit in (event.sources or [])
                                ]
                            },
                        )
                    elif event.kind == "token":
                        if event.text:
                            yield format_event("token", {"text": event.text})
                    elif event.kind == "citations":
                        yield format_event(
                            "citations",
                            {
                                "answer": event.text,
                                "citations": [
                                    to_citation_view(citation).model_dump()
                                    for citation in (event.citations or [])
                                ],
                            },
                        )
                    elif event.kind == "error":
                        yield format_event("error", {"detail": event.detail})
                        return
                    elif event.kind == "done":
                        usage = event.usage
                        yield format_event(
                            "done",
                            {
                                "answer": event.text,
                                "refused": event.refused,
                                "trace_id": trace.trace_id,
                                "citations": [
                                    to_citation_view(citation).model_dump()
                                    for citation in (event.citations or [])
                                ],
                                "completion_tokens": usage.completion_tokens if usage else 0,
                                "generation_ms": round(usage.generation_ms, 1) if usage else 0.0,
                                "tokens_per_second": (
                                    round(usage.tokens_per_second, 2) if usage else 0.0
                                ),
                            },
                        )
            except LLMError as exc:
                log.exception("api.stream.llm_error", error=str(exc))
                yield format_event("error", {"detail": str(exc)})

    return StreamingResponse(
        event_stream(), media_type="text/event-stream", headers=dict(SSE_HEADERS)
    )


@router.post("/search", response_model=SearchResponse)
async def search(request: Request, payload: SearchRequest) -> SearchResponse:
    """Retrieval without generation — the library's search box."""
    state: AppState = request.app.state.mishkat
    _require_index(state)

    started = time.perf_counter()
    with bind_trace(
        "api.search",
        trace_id=_trace_id(request),
        query=payload.query[:200],
        mode=payload.mode,
    ) as trace:
        hits = state.retriever.search(
            payload.query,
            top_k=payload.top_k,
            mode=RetrievalMode(payload.mode),
            language=payload.language or None,
            trace=trace,
        )

    return SearchResponse(
        query=payload.query,
        mode=payload.mode,
        passages=[to_passage_view(hit) for hit in hits],
        elapsed_ms=round((time.perf_counter() - started) * 1000.0, 1),
    )
