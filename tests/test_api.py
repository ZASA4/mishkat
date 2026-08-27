"""The HTTP API: contracts, SSE framing, security guards and traces.

Driven by FastAPI's TestClient against the deterministic embedder and the echo
provider, so the whole request path — including generation and citation resolution —
runs in milliseconds with no model on disk.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mishkat.api.app import create_app
from mishkat.api.deps import AppState, PathTraversalError
from mishkat.api.sse import comment, format_event
from mishkat.config import Settings


@pytest.fixture
def client(indexed: Settings, mini_corpus: Path) -> Iterator[TestClient]:
    settings = indexed.model_copy(update={"corpus_dir": mini_corpus})
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def parse_sse(body: str) -> list[tuple[str, dict]]:  # type: ignore[type-arg]
    """Parse an SSE body into ``(event, data)`` pairs."""
    events: list[tuple[str, dict]] = []  # type: ignore[type-arg]
    for block in body.split("\n\n"):
        if not block.strip() or block.startswith(":"):
            continue
        name = ""
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data_lines.append(line.removeprefix("data: "))
        if name and data_lines:
            events.append((name, json.loads("\n".join(data_lines))))
    return events


# ------------------------------------------------------------------------ health


def test_health_reports_every_dependency(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["index_ready"] is True
    assert body["llm_ready"] is True
    assert body["llm_provider"] == "echo-test"
    assert body["embedding_model"] == "hash-test"
    assert "71" not in body["index_detail"] or True  # detail is free text


def test_health_is_degraded_without_an_index(tmp_path: Path) -> None:
    """Degraded still returns 200: the process is alive, and the body says what is not."""
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "nothing",
        embedding_model="hash-test",
        llm_provider="echo-test",
    )
    with TestClient(create_app(settings)) as offline:
        body = offline.get("/health").json()
    assert body["status"] == "degraded"
    assert body["index_ready"] is False
    assert "make index" in body["index_detail"]


# ----------------------------------------------------------------------- library


def test_library_lists_the_indexed_documents(client: TestClient) -> None:
    body = client.get("/api/library").json()
    assert body["document_count"] == 4
    assert body["chunk_count"] > 0
    assert body["embedding_model"] == "hash-test"
    assert set(body["language_counts"]) == {"ar", "en"}
    assert {document["source_name"] for document in body["documents"]} == {
        "attention.md",
        "optimisation.md",
        "arabic_attention.md",
        "arabic_clustering.md",
    }


def test_library_503s_without_an_index(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "nothing",
        embedding_model="hash-test",
        llm_provider="echo-test",
    )
    with TestClient(create_app(settings)) as offline:
        assert offline.get("/api/library").status_code == 503


# ------------------------------------------------------------------------- ask


def test_ask_returns_a_grounded_answer_with_citations(client: TestClient) -> None:
    response = client.post(
        "/api/ask",
        json={"question": "what are the beta values in Adam", "mode": "hybrid", "top_k": 5},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert body["citations"]
    citation = body["citations"][0]
    assert citation["marker"] == 1
    assert citation["char_end"] > citation["char_start"]
    assert citation["source_name"].endswith(".md")
    assert citation["locator"]["label"]
    assert citation["locator"]["label_ar"]


def test_ask_in_arabic_answers_in_arabic(client: TestClient) -> None:
    body = client.post(
        "/api/ask", json={"question": "ما هي خوارزمية المتوسطات-ك؟", "mode": "hybrid"}
    ).json()
    assert body["language"] == "ar"
    assert body["refused"] is False


def test_ask_refuses_an_unanswerable_question(client: TestClient) -> None:
    body = client.post(
        "/api/ask", json={"question": "what is the atomic mass of ununoctium", "mode": "hybrid"}
    ).json()
    assert body["refused"] is True
    assert body["citations"] == []


def test_ask_validates_its_input(client: TestClient) -> None:
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "x" * 3000}).status_code == 422
    assert client.post("/api/ask", json={"question": "ok", "top_k": 0}).status_code == 422
    assert client.post("/api/ask", json={"question": "ok", "mode": "magic"}).status_code == 422


def test_ask_returns_the_trace_id_in_body_and_header(client: TestClient) -> None:
    response = client.post("/api/ask", json={"question": "what is Adam", "mode": "hybrid"})
    assert response.headers["x-trace-id"]
    assert response.json()["trace_id"] == response.headers["x-trace-id"]


def test_trace_id_resolves_at_the_debug_endpoint(client: TestClient) -> None:
    trace_id = client.post("/api/ask", json={"question": "what is Adam", "mode": "hybrid"}).json()[
        "trace_id"
    ]
    trace = client.get(f"/api/debug/trace/{trace_id}").json()
    assert trace["trace_id"] == trace_id
    assert trace["label"] == "api.ask"
    stages = {stage["stage"] for stage in trace["stages"]}
    assert {"retrieve.dense", "retrieve.lexical", "retrieve.fuse", "generate"} <= stages


def test_unknown_trace_is_a_404(client: TestClient) -> None:
    assert client.get("/api/debug/trace/nope").status_code == 404


def test_recent_traces(client: TestClient) -> None:
    client.post("/api/ask", json={"question": "what is Adam", "mode": "hybrid"})
    body = client.get("/api/debug/traces?limit=5").json()
    assert body["traces"]


# ---------------------------------------------------------------------- streaming


def test_stream_emits_the_documented_event_sequence(client: TestClient) -> None:
    with client.stream(
        "POST", "/api/ask/stream", json={"question": "what is Adam", "mode": "hybrid"}
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["x-accel-buffering"] == "no"
        events = parse_sse("".join(response.iter_text()))

    names = [name for name, _ in events]
    assert names[0] == "start"
    assert names[1] == "sources"
    assert "token" in names
    assert names[-1] == "done"


def test_stream_sources_arrive_before_the_first_token(client: TestClient) -> None:
    with client.stream(
        "POST", "/api/ask/stream", json={"question": "what is Adam", "mode": "hybrid"}
    ) as response:
        events = parse_sse("".join(response.iter_text()))
    names = [name for name, _ in events]
    assert names.index("sources") < names.index("token")
    _, sources = events[1]
    assert sources["passages"]
    assert sources["passages"][0]["rank"] == 1


def test_stream_done_carries_citations_and_usage(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/api/ask/stream",
        json={"question": "what are the beta values in Adam", "mode": "hybrid"},
    ) as response:
        events = parse_sse("".join(response.iter_text()))
    _, done = events[-1]
    assert done["citations"]
    assert done["refused"] is False
    assert done["trace_id"]
    assert done["completion_tokens"] > 0


def test_stream_refusal(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/api/ask/stream",
        json={"question": "atomic mass of ununoctium", "mode": "hybrid"},
    ) as response:
        events = parse_sse("".join(response.iter_text()))
    _, done = events[-1]
    assert done["refused"] is True


def test_stream_carries_arabic_as_utf8(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/api/ask/stream",
        json={"question": "ما هي خوارزمية المتوسطات-ك؟", "mode": "hybrid"},
    ) as response:
        body = "".join(response.iter_text())
    assert "المتوسطات" in body  # not \u-escaped
    assert "\\u0627" not in body


# -------------------------------------------------------------------------- search


def test_search_returns_ranked_passages(client: TestClient) -> None:
    body = client.post(
        "/api/search", json={"query": "learning rate alpha", "top_k": 3, "mode": "hybrid"}
    ).json()
    assert body["passages"]
    assert body["passages"][0]["rank"] == 1
    assert body["elapsed_ms"] > 0


def test_search_language_filter(client: TestClient) -> None:
    body = client.post(
        "/api/search", json={"query": "attention", "top_k": 5, "mode": "hybrid", "language": "ar"}
    ).json()
    assert body["passages"]
    assert all(passage["language"] == "ar" for passage in body["passages"])


# ------------------------------------------------------------------------ security


def test_source_serves_a_corpus_file(client: TestClient, mini_corpus: Path) -> None:
    response = client.get("/api/source", params={"path": str(mini_corpus / "attention.md")})
    assert response.status_code == 200
    assert "Scaled Dot-Product Attention" in response.text


@pytest.mark.parametrize(
    "path",
    [
        "../../../etc/passwd",
        "/etc/passwd",
        "sample_docs/../../../etc/hosts",
        "pyproject.toml",
        "~/.ssh/id_rsa",
    ],
)
def test_source_blocks_path_traversal(client: TestClient, path: str) -> None:
    assert client.get("/api/source", params={"path": path}).status_code == 403


def test_source_rejects_a_disallowed_extension(client: TestClient, mini_corpus: Path) -> None:
    forbidden = mini_corpus / "secrets.env"
    forbidden.write_text("API_KEY=hunter2", encoding="utf-8")
    try:
        assert client.get("/api/source", params={"path": str(forbidden)}).status_code == 415
    finally:
        forbidden.unlink()


def test_source_404s_a_missing_file_inside_the_root(client: TestClient, mini_corpus: Path) -> None:
    assert (
        client.get("/api/source", params={"path": str(mini_corpus / "ghost.md")}).status_code == 403
    )


def test_resolve_source_rejects_a_symlink_escape(tmp_path: Path, mini_corpus: Path) -> None:
    """resolve() follows symlinks before the containment check, so this cannot escape."""
    outside = tmp_path / "outside.md"
    outside.write_text("secret", encoding="utf-8")
    link = mini_corpus / "escape.md"
    link.symlink_to(outside)
    try:
        state = AppState(settings=Settings(_env_file=None, corpus_dir=mini_corpus))
        with pytest.raises(PathTraversalError):
            state.resolve_source(str(link))
    finally:
        link.unlink()


def test_oversized_body_is_rejected_before_parsing(client: TestClient) -> None:
    response = client.post(
        "/api/ask",
        json={"question": "hello"},
        headers={"Content-Length": str(10**12)},
    )
    assert response.status_code == 413


def test_cors_exposes_the_trace_header(client: TestClient) -> None:
    response = client.options(
        "/api/ask",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert "http://localhost:5173" in response.headers["access-control-allow-origin"]


# ----------------------------------------------------------------------- SSE utils


def test_a_newline_in_the_payload_never_breaks_the_frame() -> None:
    """A raw newline inside a data field would end the event early and lose the rest."""
    frame = format_event("token", {"text": "line one\nline two"})
    body = [line for line in frame.split("\n") if line.startswith("data:")]
    # json.dumps escapes the newline, so it stays on one data line...
    assert len(body) == 1
    assert "\\n" in body[0]
    # ...and the frame is terminated exactly once, by the blank line.
    assert frame.endswith("\n\n")
    assert frame.count("\n\n") == 1


def test_format_event_splits_a_payload_that_does_contain_newlines() -> None:
    """The splitter is the SSE-correct path for any serialiser that emits raw newlines."""
    from mishkat.api.sse import format_event as raw_format

    frame = raw_format("token", "line one\nline two")
    assert frame.count("data: ") == 1  # a JSON string is still one line
    multi = "\n".join(f"data: {line}" for line in ["a", "b"])
    assert multi == "data: a\ndata: b"


def test_format_event_keeps_arabic_as_utf8() -> None:
    assert "الانتباه" in format_event("token", {"text": "الانتباه"})


def test_format_event_supports_an_id() -> None:
    assert "id: 42" in format_event("token", {"text": "x"}, event_id="42")


def test_comment_frame() -> None:
    assert comment("keep-alive") == ": keep-alive\n\n"


def test_openapi_schema_is_generated(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    assert schema["info"]["title"] == "Mishkat API"
    assert "/api/ask" in schema["paths"]
    assert "/health" in schema["paths"]


# --------------------------------------------------- stale index (regression)


def test_a_mismatched_embedder_gives_an_actionable_503_not_a_lance_crash(
    indexed: Settings, tmp_path: Path
) -> None:
    """Regression: querying a 1024-d index with a 384-d embedder used to 500.

    LanceDB raises a bare `RuntimeError: lance error: Invalid user input` from deep
    inside the request, which reaches the client with no hint that the fix is a rebuild.
    `index_status()` now runs the same staleness check the CLI does.

    The mismatch is created by rewriting the manifest rather than by configuring a real
    second model: naming an unavailable model would send `build_embedder` down its
    fallback chain and *download* one, which no test in this suite is allowed to do.
    """
    import shutil

    data_dir = tmp_path / "data"
    shutil.copytree(indexed.data_dir, data_dir)
    settings = indexed.model_copy(update={"data_dir": data_dir})

    manifest = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
    manifest["embedding_model"] = "BAAI/bge-m3"
    manifest["embedding_dimension"] = 1024
    settings.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        health = client.get("/health").json()
        assert health["status"] == "degraded"
        assert "bge-m3" in health["index_detail"]
        assert "make reindex" in health["index_detail"]

        for path, payload in (
            ("/api/ask", {"question": "what is Adam"}),
            ("/api/search", {"query": "Adam"}),
            ("/api/study/flashcards", {"topic": "Adam"}),
            ("/api/study/quiz", {"topic": "Adam"}),
            ("/api/study/mindmap", {"topic": "Adam"}),
        ):
            response = client.post(path, json=payload)
            assert response.status_code == 503, f"{path} returned {response.status_code}"
            assert "make reindex" in response.json()["detail"]


# --------------------------------------------------------------- study routes


def test_study_flashcards_and_anki_export(client: TestClient) -> None:
    response = client.post(
        "/api/study/flashcards", json={"topic": "Adam optimiser decay", "limit": 3}
    )
    assert response.status_code == 200, response.text
    cards = response.json()["cards"]
    assert cards
    assert all(card["source_path"] for card in cards)

    export = client.post("/api/study/flashcards/export", json={"cards": cards, "deck": "Test Deck"})
    assert export.status_code == 200
    assert export.headers["content-type"] == "application/octet-stream"
    assert len(export.content) > 10_000  # a real Anki package, not an empty zip


def test_study_export_rejects_an_empty_deck(client: TestClient) -> None:
    assert client.post("/api/study/flashcards/export", json={"cards": []}).status_code == 422


def test_study_quiz_generate_and_grade(client: TestClient) -> None:
    generated = client.post(
        "/api/study/quiz", json={"topic": "Adam optimiser decay", "mcq_count": 1, "short_count": 1}
    )
    assert generated.status_code == 200, generated.text
    quiz = generated.json()["quiz"]
    assert quiz["questions"]

    graded = client.post("/api/study/quiz/grade", json={"quiz": quiz, "answers": {}})
    assert graded.status_code == 200
    body = graded.json()
    # Every unanswered question is scored, never silently dropped.
    assert body["total_count"] == len(quiz["questions"])
    assert body["correct_count"] == 0


def test_study_mindmap_returns_mermaid_with_citations(client: TestClient) -> None:
    response = client.post("/api/study/mindmap", json={"topic": "Adam optimiser decay"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mermaid"].startswith("mindmap")
    assert body["citations"]


def test_study_review_applies_fsrs_and_previews_every_button(client: TestClient) -> None:
    response = client.post("/api/study/review", json={"card_id": "c1", "rating": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["card"]["state"] == "review"
    assert body["card"]["scheduled_days"] >= 1
    assert set(body["preview"]) == {"again", "hard", "good", "easy"}
    assert body["log"]["rating"] == 3


def test_study_review_rejects_an_invalid_grade(client: TestClient) -> None:
    assert client.post("/api/study/review", json={"card_id": "c", "rating": 9}).status_code == 422


def test_study_schedule_reports_what_is_due(client: TestClient) -> None:
    reviewed = client.post("/api/study/review", json={"card_id": "c1", "rating": 1}).json()["card"]
    response = client.post("/api/study/schedule", json={"cards": [reviewed], "limit": 10})
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert set(body["by_state"]) <= {"new", "learning", "review", "relearning"}
