"""Health and readiness."""

from __future__ import annotations

from fastapi import APIRouter, Request

from mishkat import __version__
from mishkat.api.deps import AppState
from mishkat.api.schemas import HealthResponse
from mishkat.index.embeddings import resolve_device

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Liveness plus the real state of the index and the LLM.

    Returns 200 even when degraded, with the reasons in the body: a load balancer needs
    to know the process is alive, and a developer needs to know *which* dependency is
    missing. Collapsing both into a status code loses the second.
    """
    state: AppState = request.app.state.mishkat
    index_ready, index_detail = state.index_status()

    try:
        llm_ready, llm_detail = await state.llm.health()
        provider = state.llm.provider
    except (RuntimeError, OSError) as exc:
        llm_ready, llm_detail = False, str(exc)
        provider = state.settings.llm_provider

    return HealthResponse(
        status="ok" if (index_ready and llm_ready) else "degraded",
        version=__version__,
        index_ready=index_ready,
        index_detail=index_detail,
        llm_ready=llm_ready,
        llm_detail=llm_detail,
        llm_provider=provider,
        embedding_model=state.settings.embedding_model,
        rerank_enabled=state.settings.rerank_enabled,
        device=resolve_device(state.settings.embedding_device),
    )
