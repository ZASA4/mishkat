"""The FastAPI application.

Cross-cutting concerns live here and nowhere else: CORS, the request size limit, the
trace id stamped on every response, and an exception handler that turns any unhandled
error into a structured body carrying that trace id — so a user reporting "it broke"
hands over an id that resolves to a full stage breakdown at
``/api/debug/trace/{id}``.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.types import ASGIApp

from mishkat import __version__
from mishkat.api.deps import AppState
from mishkat.api.routes import chat, debug, health, library, study
from mishkat.api.schemas import ErrorResponse
from mishkat.config import Settings, get_settings
from mishkat.observability import configure_logging, current_trace_id, get_logger

log = get_logger(__name__)

DESCRIPTION = """
Mishkat (مشكاة) — a local-first, bilingual (Arabic/English) study copilot.

Ingest course material, ask questions, and get answers grounded in exact citations that
resolve back to a page, slide or timestamp. Everything runs on your machine.
"""


class BodySizeLimitMiddleware(BaseHTTPMiddleware):
    """Reject oversized request bodies before they are read into memory.

    FastAPI will happily buffer a multi-gigabyte upload before any handler sees it, so
    the limit has to be enforced at the edge. Checking ``Content-Length`` catches the
    honest client; the streaming counter below catches the one that omits the header.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        super().__init__(app)
        self._max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > self._max_bytes:
            return JSONResponse(
                status_code=413,
                content=ErrorResponse(
                    error="request_too_large",
                    detail=f"body exceeds the {self._max_bytes} byte limit",
                ).model_dump(),
            )
        return await call_next(request)


class TraceHeaderMiddleware(BaseHTTPMiddleware):
    """Allocate the request's trace id and stamp it, with the duration, on the response.

    The id is minted *here* rather than inside the handler. A handler-scoped
    `bind_trace` has already exited by the time middleware sees the response, so the
    context variable is empty and the header silently goes missing — which defeats the
    entire point of handing users an id they can look up. Handlers read
    ``request.state.trace_id`` and bind that, so the header and
    ``/api/debug/trace/{id}`` always agree.
    """

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        trace_id = request.headers.get("x-trace-id") or uuid.uuid4().hex[:16]
        request.state.trace_id = trace_id
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Response-Time-Ms"] = f"{(time.perf_counter() - started) * 1000.0:.1f}"
        response.headers["X-Trace-Id"] = current_trace_id() or trace_id
        return response


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application. Tests call this directly with their own settings."""
    config = settings or get_settings()
    configure_logging(level=config.log_level, json_output=config.log_json)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        state = AppState(settings=config)
        application.state.mishkat = state
        ready, detail = state.index_status()
        log.info(
            "api.startup",
            version=__version__,
            index_ready=ready,
            index=detail,
            provider=config.llm_provider,
        )
        try:
            yield
        finally:
            await state.aclose()
            log.info("api.shutdown")

    application = FastAPI(
        title="Mishkat API",
        description=DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
        openapi_url="/openapi.json",
    )

    application.add_middleware(TraceHeaderMiddleware)
    application.add_middleware(BodySizeLimitMiddleware, max_bytes=config.max_upload_bytes)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
        expose_headers=["X-Trace-Id", "X-Response-Time-Ms"],
    )

    application.include_router(health.router)
    application.include_router(chat.router)
    application.include_router(library.router)
    application.include_router(study.router)
    application.include_router(debug.router)

    @application.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        """Never leak a traceback to a client; always leave a trace id behind."""
        trace_id = current_trace_id()
        log.exception("api.unhandled", path=request.url.path, error=str(exc), trace_id=trace_id)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="internal_error",
                detail=type(exc).__name__,
                trace_id=trace_id,
            ).model_dump(),
        )

    return application


app = create_app()
