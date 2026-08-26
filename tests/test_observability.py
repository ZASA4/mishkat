"""Trace registry, stage timing and structlog wiring."""

from __future__ import annotations

import pytest

from mishkat.observability import (
    TRACES,
    TraceRegistry,
    bind_trace,
    configure_logging,
    current_trace_id,
    get_logger,
    stage,
)


def test_bind_trace_records_stages_and_total() -> None:
    TRACES.clear()
    with bind_trace("answer", question="q") as trace:
        assert current_trace_id() == trace.trace_id
        with stage(trace, "retrieve") as meta:
            meta["hits"] = 5
        with stage(trace, "generate"):
            pass
    assert current_trace_id() is None

    stored = TRACES.get(trace.trace_id)
    assert stored is not None
    payload = stored.to_dict()
    assert [s["stage"] for s in payload["stages"]] == ["retrieve", "generate"]
    assert payload["stages"][0]["metadata"]["hits"] == 5
    assert payload["metadata"]["question"] == "q"
    assert payload["total_ms"] >= 0
    assert payload["error"] is None


def test_trace_records_exception_and_reraises() -> None:
    TRACES.clear()
    with pytest.raises(ValueError, match="boom"), bind_trace("failing") as trace:
        raise ValueError("boom")

    stored = TRACES.get(trace.trace_id)
    assert stored is not None
    assert stored.error == "ValueError: boom"
    assert stored.finished_at is not None


def test_explicit_trace_id_is_used() -> None:
    with bind_trace("labelled", trace_id="deadbeef") as trace:
        assert trace.trace_id == "deadbeef"
    assert TRACES.get("deadbeef") is not None


def test_registry_is_bounded_lru() -> None:
    registry = TraceRegistry(max_size=3)
    ids = [registry.start(f"op{i}").trace_id for i in range(5)]
    assert registry.get(ids[0]) is None
    assert registry.get(ids[4]) is not None
    assert len(registry.recent(limit=10)) == 3
    registry.clear()
    assert registry.recent() == []


def test_stage_without_trace_is_a_no_op() -> None:
    with stage(None, "orphan") as meta:
        meta["ok"] = True


def test_logger_is_usable_in_json_mode(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json_output=True)
    get_logger("test").info("hello", answer=42)
    err = capsys.readouterr().err
    assert '"event": "hello"' in err
    assert '"answer": 42' in err
    configure_logging(level="INFO", json_output=False)


def test_logging_survives_a_replaced_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    """structlog must resolve sys.stderr lazily, or pytest capture breaks logging."""
    import io
    import sys

    configure_logging(level="INFO", json_output=True)
    get_logger("test").info("before")

    original = sys.stderr
    replacement = io.StringIO()
    sys.stderr = replacement
    try:
        get_logger("test").info("after")
        assert '"event": "after"' in replacement.getvalue()
    finally:
        sys.stderr = original

    replacement.close()
    get_logger("test").info("still_working")
    assert '"event": "still_working"' in capsys.readouterr().err
    configure_logging(level="INFO", json_output=False)
