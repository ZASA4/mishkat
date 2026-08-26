"""Chunking: token budgets, overlap, and the provenance invariant.

The invariant under test is the one the whole product rests on: a chunk's
``[char_start, char_end)`` range must slice its source unit back to exactly the chunk
text, and a chunk must never straddle two units.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

from mishkat.chunking import (
    Segment,
    chunk_document,
    detect_chunk_language,
    embedding_text,
    segment_unit,
)
from mishkat.config import Settings
from mishkat.schemas import (
    Language,
    Locator,
    LocatorKind,
    ParsedBlock,
    ParsedDocument,
    ParsedUnit,
    SourceKind,
)
from mishkat.tokenization import estimate_tokens


def make_unit(number: int, paragraphs: list[str], heading: str | None = None) -> ParsedUnit:
    """Build a page unit whose block offsets are correct by construction."""
    blocks: list[ParsedBlock] = []
    parts: list[str] = []
    cursor = 0
    locator = Locator(kind=LocatorKind.PAGE, number=number)
    entries = ([(heading, "heading")] if heading else []) + [(p, "body") for p in paragraphs]
    for text, block_type in entries:
        separator = "\n" if parts else ""
        start = cursor + len(separator)
        end = start + len(text)
        blocks.append(
            ParsedBlock(
                text=text,
                locator=locator,
                heading_path=[heading] if heading else [],
                block_type=block_type,  # type: ignore[arg-type]
                char_start=start,
                char_end=end,
            )
        )
        parts.append(separator + text)
        cursor = end
    return ParsedUnit(locator=locator, text="".join(parts), blocks=blocks)


def make_document(units: list[ParsedUnit], title: str = "Test Lecture") -> ParsedDocument:
    return ParsedDocument(
        doc_id="doc-abc123",
        source_path="sample_docs/test.pdf",
        title=title,
        source_kind=SourceKind.PDF,
        units=units,
        language=Language.ENGLISH,
    )


LONG_SENTENCES = [
    f"Sentence number {index} explains gradient descent, learning rates and the way "
    f"mini-batch sizes between thirty-two and two hundred and fifty-six trade "
    f"hardware efficiency against gradient noise in run {index}."
    for index in range(1, 40)
]


# ------------------------------------------------------------------- segmentation


def test_segment_unit_splits_body_into_sentences() -> None:
    unit = make_unit(1, ["First sentence here. Second sentence here. Third one."])
    segments = segment_unit(unit)
    assert [segment.text for segment in segments] == [
        "First sentence here.",
        "Second sentence here.",
        "Third one.",
    ]


def test_segment_offsets_index_back_into_the_unit() -> None:
    unit = make_unit(1, ["Alpha beta. Gamma delta.", "Epsilon zeta."], heading="Heading")
    for segment in segment_unit(unit):
        assert unit.text[segment.start : segment.end] == segment.text


def test_headings_lists_and_tables_are_never_split() -> None:
    locator = Locator(kind=LocatorKind.SLIDE, number=2)
    text = "A. B. C."
    unit = ParsedUnit(
        locator=locator,
        text=text,
        blocks=[
            ParsedBlock(
                text=text,
                locator=locator,
                block_type="list",
                char_start=0,
                char_end=len(text),
            )
        ],
    )
    segments = segment_unit(unit)
    assert len(segments) == 1
    assert segments[0].text == text


def test_segment_unit_handles_arabic_terminators() -> None:
    unit = make_unit(1, ["ما هو الانتباه؟ هو آلية ترجيح. وتُحسب بسوفت-ماكس۔"])
    assert len(segment_unit(unit)) == 3


def test_repeated_sentences_get_distinct_offsets() -> None:
    """Offsets are tracked, never re-found by substring search."""
    unit = make_unit(1, ["Same text. Same text. Same text."])
    segments = segment_unit(unit)
    assert len({(segment.start, segment.end) for segment in segments}) == 3


# ------------------------------------------------------------------------ packing


def test_chunks_respect_the_token_target() -> None:
    settings = Settings(_env_file=None, chunk_target_tokens=200, chunk_min_tokens=64)
    document = make_document([make_unit(1, LONG_SENTENCES)])
    chunks = chunk_document(document, settings)

    assert len(chunks) > 3
    # Overlap means a chunk can exceed the target by up to one segment plus the tail.
    assert all(chunk.token_count <= 200 * 1.6 for chunk in chunks)


def test_chunks_never_span_two_units() -> None:
    settings = Settings(_env_file=None, chunk_target_tokens=750)
    units = [make_unit(number, ["Short page body."]) for number in range(1, 6)]
    chunks = chunk_document(make_document(units), settings)

    assert len(chunks) == 5
    assert [chunk.locator.number for chunk in chunks] == [1, 2, 3, 4, 5]


def test_chunk_offsets_slice_the_unit_exactly() -> None:
    settings = Settings(_env_file=None, chunk_target_tokens=200, chunk_min_tokens=64)
    unit = make_unit(1, LONG_SENTENCES, heading="Optimisation")
    document = make_document([unit])
    for chunk in chunk_document(document, settings):
        assert unit.text[chunk.char_start : chunk.char_end].strip() == chunk.text


def test_overlap_repeats_the_tail_of_the_previous_chunk() -> None:
    settings = Settings(
        _env_file=None, chunk_target_tokens=400, chunk_min_tokens=64, chunk_overlap_ratio=0.25
    )
    chunks = chunk_document(make_document([make_unit(1, LONG_SENTENCES)]), settings)
    assert len(chunks) >= 2
    overlapping = [left for left, right in pairwise(chunks) if right.char_start < left.char_end]
    assert overlapping, "consecutive chunks should share a tail"


def test_zero_overlap_produces_disjoint_chunks() -> None:
    settings = Settings(
        _env_file=None, chunk_target_tokens=400, chunk_min_tokens=64, chunk_overlap_ratio=0.0
    )
    chunks = chunk_document(make_document([make_unit(1, LONG_SENTENCES)]), settings)
    for left, right in pairwise(chunks):
        assert right.char_start >= left.char_end


def test_undersized_tail_is_folded_into_the_previous_chunk() -> None:
    settings = Settings(
        _env_file=None, chunk_target_tokens=120, chunk_min_tokens=110, chunk_overlap_ratio=0.0
    )
    sentences = [*LONG_SENTENCES[:6], "Tiny."]
    chunks = chunk_document(make_document([make_unit(1, sentences)]), settings)
    assert chunks[-1].text.endswith("Tiny.")
    assert chunks[-1].token_count >= settings.chunk_min_tokens


def test_a_single_oversized_segment_becomes_its_own_chunk() -> None:
    settings = Settings(_env_file=None, chunk_target_tokens=64, chunk_min_tokens=16)
    giant = " ".join(f"clause{index}" for index in range(300)) + "."
    chunks = chunk_document(make_document([make_unit(1, [giant])]), settings)
    assert len(chunks) == 1
    assert chunks[0].token_count > 64


# -------------------------------------------------------------------- chunk fields


def test_chunk_ids_are_stable_and_ordered() -> None:
    document = make_document([make_unit(number, ["Body text here."]) for number in (1, 2, 3)])
    chunks = chunk_document(document, Settings(_env_file=None))
    assert [chunk.chunk_id for chunk in chunks] == [
        "doc-abc123:0000",
        "doc-abc123:0001",
        "doc-abc123:0002",
    ]
    assert [chunk.ordinal for chunk in chunks] == [0, 1, 2]


def test_chunk_carries_normalised_text_for_lexical_matching() -> None:
    document = make_document([make_unit(1, ["الطَّالِبُ يَقْرَأُ الكِتابَ."])])
    chunk = chunk_document(document, Settings(_env_file=None))[0]
    assert "َّ" in chunk.text or "ّ" in chunk.text  # display text keeps its diacritics
    assert chunk.normalized_text == "الطالب يقرا الكتاب."
    assert chunk.language is Language.ARABIC


def test_chunk_drops_the_bounding_box_of_its_unit() -> None:
    """A chunk spans many blocks, so a single block's box would be misleading."""
    document = make_document([make_unit(1, ["First. Second."])])
    assert chunk_document(document, Settings(_env_file=None))[0].locator.bbox is None


def test_chunk_keeps_the_heading_trail() -> None:
    document = make_document([make_unit(1, ["Body sentence."], heading="Backpropagation")])
    chunk = chunk_document(document, Settings(_env_file=None))[0]
    assert chunk.heading_path == ["Backpropagation"]
    assert chunk.heading_trail == "Backpropagation"


def test_token_count_is_populated_and_plausible() -> None:
    document = make_document([make_unit(1, LONG_SENTENCES[:4])])
    chunk = chunk_document(document, Settings(_env_file=None))[0]
    assert chunk.token_count == estimate_tokens(chunk.text)
    assert chunk.token_count > 20


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("الشبكات العصبية العميقة", Language.ARABIC),
        ("deep neural networks", Language.ENGLISH),
        ("الانتباه الذاتي self-attention mechanism", Language.MIXED),
        ("2017 (2048)", Language.ENGLISH),
    ],
)
def test_detect_chunk_language(text: str, expected: Language) -> None:
    assert detect_chunk_language(text) == expected


def test_embedding_text_prefixes_title_and_headings() -> None:
    document = make_document([make_unit(1, ["Body sentence."], heading="Attention")])
    chunk = chunk_document(document, Settings(_env_file=None))[0]
    assert embedding_text(chunk).startswith("Test Lecture › Attention\n")


def test_embedding_text_without_context_is_just_the_text() -> None:
    document = make_document([make_unit(1, ["Body sentence without headings."])], title="")
    chunk = chunk_document(document, Settings(_env_file=None))[0]
    assert embedding_text(chunk) == chunk.text


def test_empty_document_yields_no_chunks() -> None:
    document = ParsedDocument(
        doc_id="d",
        source_path="x.md",
        title="Empty",
        source_kind=SourceKind.MARKDOWN,
        units=[ParsedUnit(locator=Locator(kind=LocatorKind.PAGE, number=1), text="", blocks=[])],
    )
    assert chunk_document(document, Settings(_env_file=None)) == []


def test_segment_dataclass_flags_headings() -> None:
    heading = Segment("H", 0, 1, 1, (), "heading")
    body = Segment("B", 0, 1, 1, (), "body")
    assert heading.is_heading and not body.is_heading
