"""Per-request traces — what turns "that felt slow" into a stage breakdown."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from mishkat.observability import TRACES

router = APIRouter(prefix="/api/debug", tags=["debug"])


@router.get("/trace/{trace_id}")
async def get_trace(trace_id: str) -> dict[str, Any]:
    """The stage-by-stage timing of one request.

    Every response carries its trace id in the ``X-Trace-Id`` header and in the answer
    body, so any slow answer can be taken apart without reproducing it.
    """
    trace = TRACES.get(trace_id)
    if trace is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"no trace {trace_id!r}. Traces are kept in a bounded in-memory buffer "
                "and are lost on restart."
            ),
        )
    return trace.to_dict()


@router.get("/traces")
async def recent_traces(limit: int = Query(default=20, ge=1, le=200)) -> dict[str, Any]:
    """The most recent traces, newest first."""
    return {"traces": [trace.to_dict() for trace in TRACES.recent(limit=limit)]}
