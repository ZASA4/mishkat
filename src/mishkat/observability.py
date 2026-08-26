"""Structured logging, trace ids, and per-stage timing.

Every API request gets a trace id. Every pipeline stage records its duration into
the active trace, which is kept in a bounded in-memory ring buffer and exposed at
``/api/debug/trace/{id}``. That endpoint is what turns "the answer felt slow" into
"reranking took 812 ms".
"""

from __future__ import annotations

import contextvars
import io
import logging
import sys
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from typing import TextIO

import structlog

_TRACE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "mishkat_trace_id", default=None
)


@dataclass(slots=True)
class StageTiming:
    """How long one pipeline stage took, plus whatever it wanted to record."""

    stage: str
    duration_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Trace:
    """A single traced operation: its stages, timings and outcome."""

    trace_id: str
    label: str
    started_at: float
    stages: list[StageTiming] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    finished_at: float | None = None
    error: str | None = None

    @property
    def total_ms(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.perf_counter()
        return (end - self.started_at) * 1000.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "label": self.label,
            "total_ms": round(self.total_ms, 2),
            "error": self.error,
            "metadata": self.metadata,
            "stages": [
                {
                    "stage": stage.stage,
                    "duration_ms": round(stage.duration_ms, 2),
                    "metadata": stage.metadata,
                }
                for stage in self.stages
            ],
        }


class TraceRegistry:
    """A bounded, thread-safe LRU of recent traces."""

    def __init__(self, max_size: int = 256) -> None:
        self._max_size = max_size
        self._traces: OrderedDict[str, Trace] = OrderedDict()
        self._lock = Lock()

    def start(self, label: str, trace_id: str | None = None, **metadata: Any) -> Trace:
        trace = Trace(
            trace_id=trace_id or uuid.uuid4().hex[:16],
            label=label,
            started_at=time.perf_counter(),
            metadata=dict(metadata),
        )
        with self._lock:
            self._traces[trace.trace_id] = trace
            while len(self._traces) > self._max_size:
                self._traces.popitem(last=False)
        return trace

    def get(self, trace_id: str) -> Trace | None:
        with self._lock:
            return self._traces.get(trace_id)

    def recent(self, limit: int = 20) -> list[Trace]:
        with self._lock:
            return list(reversed(list(self._traces.values())))[:limit]

    def clear(self) -> None:
        with self._lock:
            self._traces.clear()


TRACES = TraceRegistry()


def current_trace_id() -> str | None:
    """The trace id bound to the current context, if any."""
    return _TRACE_ID.get()


@contextmanager
def bind_trace(label: str, trace_id: str | None = None, **metadata: Any) -> Iterator[Trace]:
    """Start a trace, bind its id to the context and to structlog."""
    trace = TRACES.start(label, trace_id=trace_id, **metadata)
    token = _TRACE_ID.set(trace.trace_id)
    structlog.contextvars.bind_contextvars(trace_id=trace.trace_id, op=label)
    try:
        yield trace
    except Exception as exc:
        trace.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        trace.finished_at = time.perf_counter()
        structlog.contextvars.unbind_contextvars("trace_id", "op")
        _TRACE_ID.reset(token)


@contextmanager
def stage(trace: Trace | None, name: str, **metadata: Any) -> Iterator[dict[str, Any]]:
    """Time a pipeline stage and attach it to ``trace``.

    Yields the stage's metadata dict so the body can enrich it, e.g.::

        with stage(trace, "retrieve") as meta:
            hits = retriever.search(q)
            meta["hits"] = len(hits)
    """
    started = time.perf_counter()
    meta: dict[str, Any] = dict(metadata)
    try:
        yield meta
    finally:
        duration_ms = (time.perf_counter() - started) * 1000.0
        if trace is not None:
            trace.stages.append(StageTiming(stage=name, duration_ms=duration_ms, metadata=meta))
        get_logger("mishkat.stage").debug(
            "stage.complete", stage=name, duration_ms=round(duration_ms, 2), **meta
        )


def _add_trace_id(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """structlog processor: stamp the active trace id onto every log event."""
    trace_id = _TRACE_ID.get()
    if trace_id is not None:
        event_dict.setdefault("trace_id", trace_id)
    return event_dict


class _LateBoundStderr(io.TextIOBase):
    """A file-like proxy that resolves ``sys.stderr`` at write time.

    Binding the stream once at configuration time looks harmless and is not: anything
    that replaces ``sys.stderr`` afterwards — pytest's capture, a CLI that redirects
    output, a supervisor that rotates the log — leaves structlog writing to a closed
    file and raising ``ValueError: I/O operation on closed file`` from inside a log
    call. Resolving late costs one attribute lookup per line.
    """

    def write(self, message: str, /) -> int:
        return sys.stderr.write(message)

    def flush(self) -> None:
        sys.stderr.flush()

    def isatty(self) -> bool:
        return _stderr_is_a_tty()


_CONFIGURED = False


def _stderr_is_a_tty() -> bool:
    """Whether colour output is appropriate, tolerating a detached stream."""
    try:
        return bool(sys.stderr.isatty())
    except (ValueError, AttributeError):
        return False


def configure_logging(level: str = "INFO", json_output: bool = False) -> None:
    """Configure structlog + stdlib logging. Idempotent."""
    global _CONFIGURED

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stderr,
        level=getattr(logging, level.upper(), logging.INFO),
        force=True,
    )
    for noisy in ("httpx", "httpcore", "urllib3", "PIL", "matplotlib", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # ConsoleRenderer formats exceptions itself; adding `format_exc_info` in front of
    # it double-renders and structlog warns. JSON output does need it.
    tail: list[structlog.typing.Processor] = (
        [structlog.processors.format_exc_info, structlog.processors.JSONRenderer()]
        if json_output
        else [structlog.dev.ConsoleRenderer(colors=_stderr_is_a_tty())]
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            _add_trace_id,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            *tail,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(file=cast("TextIO", _LateBoundStderr())),
        cache_logger_on_first_use=True,
    )
    _CONFIGURED = True


def get_logger(name: str = "mishkat") -> structlog.stdlib.BoundLogger:
    """Return a bound structlog logger, configuring logging on first use."""
    if not _CONFIGURED:
        configure_logging()
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
