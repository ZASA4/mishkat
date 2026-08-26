"""Domain model invariants — chiefly that provenance cannot be malformed."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mishkat.schemas import (
    BoundingBox,
    Chunk,
    Language,
    Locator,
    LocatorKind,
    QuizChoice,
    QuizQuestion,
    Rating,
    RetrievedChunk,
    ScoreBreakdown,
    SourceKind,
    format_timestamp,
)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "00:00"), (9.4, "00:09"), (61, "01:01"), (247.4, "04:07"), (3725, "1:02:05")],
)
def test_format_timestamp(seconds: float, expected: str) -> None:
    assert format_timestamp(seconds) == expected


def test_page_locator_labels_in_both_languages() -> None:
    locator = Locator(kind=LocatorKind.PAGE, number=12)
    assert locator.label == "p. 12"
    assert locator.label_ar == "ص 12"


def test_slide_and_timestamp_labels() -> None:
    assert Locator(kind=LocatorKind.SLIDE, number=3).label == "slide 3"
    assert Locator(kind=LocatorKind.SLIDE, number=3).label_ar == "شريحة 3"
    stamp = Locator(kind=LocatorKind.TIMESTAMP, start_seconds=247.4, end_seconds=260.0)
    assert stamp.label == "04:07" == stamp.label_ar


def test_section_locator_uses_anchor() -> None:
    assert Locator(kind=LocatorKind.SECTION, anchor="Intro").label == "Intro"
    assert Locator(kind=LocatorKind.SECTION).label_ar == "قسم"


def test_page_locator_requires_number() -> None:
    with pytest.raises(ValidationError, match="requires a 1-based"):
        Locator(kind=LocatorKind.PAGE)


def test_timestamp_locator_requires_start() -> None:
    with pytest.raises(ValidationError, match="requires `start_seconds`"):
        Locator(kind=LocatorKind.TIMESTAMP)


def test_timestamp_end_cannot_precede_start() -> None:
    with pytest.raises(ValidationError, match="must not precede"):
        Locator(kind=LocatorKind.TIMESTAMP, start_seconds=10, end_seconds=5)


def test_locator_sort_key_orders_pages_then_time() -> None:
    page = Locator(kind=LocatorKind.PAGE, number=4)
    stamp = Locator(kind=LocatorKind.TIMESTAMP, start_seconds=30)
    assert page.sort_key() == (4, 0.0)
    assert stamp.sort_key() == (0, 30.0)


def test_bounding_box_ratios() -> None:
    box = BoundingBox(x0=10, y0=20, x1=110, y1=70, page_width=200, page_height=100)
    assert box.as_ratios() == (0.05, 0.2, 0.55, 0.7)


def _chunk(**overrides: object) -> Chunk:
    payload: dict[str, object] = {
        "chunk_id": "c1",
        "doc_id": "d1",
        "source_path": "sample_docs/a.pdf",
        "title": "Attention",
        "source_kind": SourceKind.PDF,
        "text": "Self-attention weighs every token against every other token.",
        "normalized_text": "self attention weighs every token against every other token",
        "locator": Locator(kind=LocatorKind.PAGE, number=3),
        "heading_path": ["Transformers", "Self-Attention"],
        "language": Language.ENGLISH,
    }
    payload.update(overrides)
    return Chunk.model_validate(payload)


def test_chunk_citation_label_and_heading_trail() -> None:
    chunk = _chunk()
    assert chunk.citation_label == "Attention — p. 3"
    assert chunk.heading_trail == "Transformers › Self-Attention"


def test_score_breakdown_prefers_the_most_refined_score() -> None:
    assert ScoreBreakdown(dense=0.2).final == 0.2
    assert ScoreBreakdown(dense=0.2, rrf=0.3).final == 0.3
    assert ScoreBreakdown(dense=0.2, rrf=0.3, rerank=0.9).final == 0.9
    assert ScoreBreakdown().final == 0.0


def test_retrieved_chunk_exposes_final_score() -> None:
    hit = RetrievedChunk(chunk=_chunk(), rank=1, scores=ScoreBreakdown(rrf=0.42))
    assert hit.score == 0.42


def test_mcq_requires_a_valid_correct_key() -> None:
    with pytest.raises(ValidationError, match="not among"):
        QuizQuestion(
            question_id="q1",
            kind="mcq",
            prompt="Which?",
            choices=[QuizChoice(key="A", text="a"), QuizChoice(key="B", text="b")],
            correct_key="C",
        )


def test_short_answer_requires_a_reference_answer() -> None:
    with pytest.raises(ValidationError, match="reference_answer"):
        QuizQuestion(question_id="q2", kind="short", prompt="Explain.", reference_answer="  ")


def test_rating_is_an_int_enum() -> None:
    assert int(Rating.AGAIN) == 1
    assert int(Rating.EASY) == 4
