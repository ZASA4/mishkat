"""Ingestion: provenance accuracy for every format, and failure handling.

The assertions that matter here are the provenance ones — that a sentence known to be
on page 2 is reported as page 2, that slide 3 is slide 3, and that every block's
character offsets index back into its unit text exactly. Everything downstream
(citations, highlighting, the eval harness) is built on those being true.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mishkat.config import Settings
from mishkat.ingest.audio import AudioParser
from mishkat.ingest.base import (
    EmptyDocumentError,
    ParseError,
    UnsupportedFormatError,
    detect_language,
    fingerprint,
    humanize_title,
    make_doc_id,
)
from mishkat.ingest.docx import DocxParser
from mishkat.ingest.pdf import PdfParser
from mishkat.ingest.pptx import PptxParser
from mishkat.ingest.registry import ParserRegistry
from mishkat.ingest.text import TextParser
from mishkat.schemas import Language, Locator, LocatorKind, ParsedDocument, SourceKind


def assert_offsets_are_exact(document: ParsedDocument) -> None:
    """Every block must index back into its unit text character-for-character."""
    for unit in document.units:
        for block in unit.blocks:
            assert unit.text[block.char_start : block.char_end] == block.text, (
                f"offset mismatch in {document.source_path} at {unit.locator.label}"
            )


# ------------------------------------------------------------------------ helpers


def test_fingerprint_is_content_based(tmp_path: Path) -> None:
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("identical content", encoding="utf-8")
    second.write_text("identical content", encoding="utf-8")
    assert fingerprint(first) == fingerprint(second)

    second.write_text("different content!", encoding="utf-8")
    assert fingerprint(first) != fingerprint(second)


def test_doc_id_combines_stem_and_fingerprint(tmp_path: Path) -> None:
    path = tmp_path / "lecture_04.txt"
    path.write_text("body", encoding="utf-8")
    doc_id = make_doc_id(path)
    assert doc_id.startswith("lecture_04-")
    assert len(doc_id.split("-")[-1]) == 16


def test_humanize_title_prefers_embedded_then_filename(tmp_path: Path) -> None:
    path = tmp_path / "03_neural-networks.pdf"
    assert humanize_title(path, "Real Embedded Title") == "Real Embedded Title"
    assert humanize_title(path, "   ") == "Neural Networks"
    assert humanize_title(path, None) == "Neural Networks"


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        (["الشبكات العصبية العميقة"], Language.ARABIC),
        (["deep neural networks"], Language.ENGLISH),
        (["الشبكات العصبية and neural networks"], Language.MIXED),
        (["12345 !!!"], Language.UNKNOWN),
    ],
)
def test_detect_language(texts: list[str], expected: Language) -> None:
    assert detect_language(texts) == expected


# ---------------------------------------------------------------------------- PDF


def test_pdf_page_numbers_are_exact(fixture_pdf: Path) -> None:
    document = PdfParser().parse(fixture_pdf)
    assert document.source_kind is SourceKind.PDF
    assert len(document.units) == 3
    for expected_number, unit in enumerate(document.units, start=1):
        assert unit.locator.kind is LocatorKind.PAGE
        assert unit.locator.number == expected_number
        assert f"Page marker {expected_number}" in unit.text


def test_pdf_finds_a_sentence_on_the_right_page(fixture_pdf: Path) -> None:
    document = PdfParser().parse(fixture_pdf)
    matches = [
        unit.locator.number for unit in document.units if "Self-attention on page 2" in unit.text
    ]
    assert matches == [2]


def test_pdf_blocks_carry_normalised_bounding_boxes(fixture_pdf: Path) -> None:
    document = PdfParser().parse(fixture_pdf)
    block = document.units[0].blocks[0]
    assert block.locator.bbox is not None
    x0, y0, x1, y1 = block.locator.bbox.as_ratios()
    assert 0.0 <= x0 < x1 <= 1.0
    assert 0.0 <= y0 < y1 <= 1.0


def test_pdf_offsets_are_exact(fixture_pdf: Path) -> None:
    assert_offsets_are_exact(PdfParser().parse(fixture_pdf))


def test_pdf_uses_embedded_title(fixture_pdf: Path) -> None:
    assert PdfParser().parse(fixture_pdf).title == "Three Page Fixture"


def test_pdf_reports_page_count_metadata(fixture_pdf: Path) -> None:
    document = PdfParser().parse(fixture_pdf)
    assert document.metadata["page_count"] == 3
    assert document.metadata["ocr_pages"] == 0
    assert document.used_ocr is False


def test_pdf_raises_on_a_corrupt_file(tmp_path: Path) -> None:
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4 this is not a pdf")
    with pytest.raises(ParseError, match="could not open PDF"):
        PdfParser().parse(broken)


def test_pdf_with_no_text_and_ocr_disabled_raises(tmp_path: Path) -> None:
    import pymupdf

    path = tmp_path / "blank.pdf"
    document = pymupdf.open()
    document.new_page()
    document.save(path)
    document.close()

    settings = Settings(_env_file=None, ocr_enabled=False)
    with pytest.raises(EmptyDocumentError, match="no extractable text"):
        PdfParser(settings).parse(path)


# --------------------------------------------------------------------------- PPTX


def test_pptx_slide_numbers_are_exact(fixture_pptx: Path) -> None:
    document = PptxParser().parse(fixture_pptx)
    assert document.source_kind is SourceKind.PPTX
    assert len(document.units) == 4
    for expected_number, unit in enumerate(document.units, start=1):
        assert unit.locator.kind is LocatorKind.SLIDE
        assert unit.locator.number == expected_number


def test_pptx_locates_the_arabic_slide(fixture_pptx: Path) -> None:
    document = PptxParser().parse(fixture_pptx)
    matches = [unit.locator.number for unit in document.units if "الانتباه الذاتي" in unit.text]
    assert matches == [3]
    assert document.units[2].locator.label == "slide 3"
    assert document.units[2].locator.label_ar == "شريحة 3"


def test_pptx_keeps_speaker_notes(fixture_pptx: Path) -> None:
    document = PptxParser().parse(fixture_pptx)
    notes = [
        block for unit in document.units for block in unit.blocks if block.block_type == "notes"
    ]
    assert len(notes) == 1
    assert "Adam defaults to 0.001" in notes[0].text


def test_pptx_first_block_is_the_slide_heading(fixture_pptx: Path) -> None:
    document = PptxParser().parse(fixture_pptx)
    first_block = document.units[1].blocks[0]
    assert first_block.block_type == "heading"
    assert first_block.text == "Gradient Descent"


def test_pptx_offsets_are_exact(fixture_pptx: Path) -> None:
    assert_offsets_are_exact(PptxParser().parse(fixture_pptx))


def test_pptx_raises_on_a_non_pptx(tmp_path: Path) -> None:
    fake = tmp_path / "fake.pptx"
    fake.write_bytes(b"not a zip archive")
    with pytest.raises(ParseError, match="could not open PPTX"):
        PptxParser().parse(fake)


# --------------------------------------------------------------------------- DOCX


def test_docx_sections_follow_headings(fixture_docx: Path) -> None:
    document = DocxParser().parse(fixture_docx)
    assert document.source_kind is SourceKind.DOCX
    anchors = [unit.locator.anchor for unit in document.units]
    assert anchors[:4] == [
        "Evaluation Notes",
        "Precision and Recall",
        "مقاييس الاسترجاع",
        "Refusal",
    ]
    assert all(unit.locator.kind is LocatorKind.SECTION for unit in document.units)


def test_docx_arabic_section_round_trips_without_mojibake(fixture_docx: Path) -> None:
    document = DocxParser().parse(fixture_docx)
    arabic = next(unit for unit in document.units if unit.locator.anchor == "مقاييس الاسترجاع")
    assert "الاستدعاء عند ك هو نسبة الاستعلامات الناجحة." in arabic.text
    assert "�" not in arabic.text


def test_docx_captures_tables(fixture_docx: Path) -> None:
    document = DocxParser().parse(fixture_docx)
    tables = [
        block for unit in document.units for block in unit.blocks if block.block_type == "table"
    ]
    assert len(tables) == 1
    assert "nDCG@10 | 0.87" in tables[0].text


def test_docx_offsets_are_exact(fixture_docx: Path) -> None:
    assert_offsets_are_exact(DocxParser().parse(fixture_docx))


def test_docx_raises_on_a_non_docx(tmp_path: Path) -> None:
    fake = tmp_path / "fake.docx"
    fake.write_bytes(b"still not a zip")
    with pytest.raises(ParseError, match="could not open DOCX"):
        DocxParser().parse(fake)


# ----------------------------------------------------------------- text / markdown


def test_markdown_sections_and_front_matter(fixture_markdown: Path) -> None:
    document = TextParser().parse(fixture_markdown)
    assert document.title == "Hybrid Retrieval"
    assert document.metadata["language"] == "en"
    anchors = [unit.locator.anchor for unit in document.units]
    assert anchors == ["Hybrid Retrieval", "Reciprocal Rank Fusion", "التطبيع العربي"]


def test_markdown_ignores_headings_inside_code_fences(fixture_markdown: Path) -> None:
    document = TextParser().parse(fixture_markdown)
    assert all(unit.locator.anchor != "not a heading" for unit in document.units)
    fenced = [
        block
        for unit in document.units
        for block in unit.blocks
        if "score = 1 / (60 + rank)" in block.text
    ]
    assert len(fenced) == 1


def test_markdown_detects_list_blocks(fixture_markdown: Path) -> None:
    document = TextParser().parse(fixture_markdown)
    lists = [
        block for unit in document.units for block in unit.blocks if block.block_type == "list"
    ]
    assert lists
    assert "Robust to incomparable score scales." in lists[0].text


def test_markdown_heading_path_nests(fixture_markdown: Path) -> None:
    document = TextParser().parse(fixture_markdown)
    rrf_unit = next(
        unit for unit in document.units if unit.locator.anchor == "Reciprocal Rank Fusion"
    )
    assert rrf_unit.blocks[0].heading_path == ["Hybrid Retrieval", "Reciprocal Rank Fusion"]


def test_markdown_offsets_are_exact(fixture_markdown: Path) -> None:
    assert_offsets_are_exact(TextParser().parse(fixture_markdown))


def test_plain_text_falls_back_to_fixed_sections(fixture_plain_text: Path) -> None:
    document = TextParser().parse(fixture_plain_text)
    assert document.source_kind is SourceKind.TEXT
    assert len(document.units) == 3  # 15 paragraphs, 6 per section
    assert document.units[0].locator.anchor == "raw · part 1"
    assert_offsets_are_exact(document)


def test_setext_headings_are_recognised(tmp_path: Path) -> None:
    path = tmp_path / "setext.md"
    path.write_text("Title Here\n==========\n\nBody text.\n", encoding="utf-8")
    document = TextParser().parse(path)
    assert document.units[0].locator.anchor == "Title Here"


def test_empty_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.md"
    path.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        TextParser().parse(path)


def test_undecodable_bytes_are_replaced_not_crashed(tmp_path: Path) -> None:
    path = tmp_path / "latin1.txt"
    path.write_bytes("Café optimisation notes.\n\nSecond paragraph.".encode("latin-1"))
    document = TextParser().parse(path)
    assert "optimisation notes" in document.units[0].text


# -------------------------------------------------------------------------- audio


def test_audio_segments_group_into_timestamped_units() -> None:
    """The grouping logic is tested directly — it is what owns timestamp provenance."""
    segments = [
        (0.0, 12.0, "First segment about attention.", 0.0),
        (12.0, 28.0, "Second segment about softmax.", 0.0),
        (28.0, 44.0, "Third segment about scaling.", 0.0),
        (44.0, 70.0, "Fourth segment crosses the minute boundary.", 0.0),
        (70.0, 82.0, "Fifth segment starts a new unit.", 0.0),
    ]
    units = AudioParser._group(segments)

    assert len(units) == 2
    assert units[0].locator.kind is LocatorKind.TIMESTAMP
    assert units[0].locator.start_seconds == 0.0
    assert units[0].locator.end_seconds == 70.0
    assert units[1].locator.start_seconds == 70.0

    block_starts = [block.locator.start_seconds for block in units[0].blocks]
    assert block_starts == [0.0, 12.0, 28.0, 44.0]
    assert units[0].blocks[2].locator.label == "00:28"


def test_audio_unit_offsets_are_exact() -> None:
    segments = [(float(i * 10), float(i * 10 + 10), f"Segment {i}.", 0.0) for i in range(6)]
    for unit in AudioParser._group(segments):
        for block in unit.blocks:
            assert unit.text[block.char_start : block.char_end] == block.text


def test_audio_grouping_splits_on_character_budget() -> None:
    long_text = "word " * 200
    segments = [(float(i * 2), float(i * 2 + 2), long_text, 0.0) for i in range(4)]
    units = AudioParser._group(segments)
    assert len(units) == 4


def test_audio_parser_claims_common_extensions() -> None:
    parser = AudioParser(Settings(_env_file=None))
    assert parser.handles(Path("lecture.mp3"))
    assert parser.handles(Path("lecture.M4A"))
    assert not parser.handles(Path("lecture.pdf"))


# ----------------------------------------------------------------------- registry


def test_registry_dispatches_by_extension() -> None:
    registry = ParserRegistry(Settings(_env_file=None))
    assert isinstance(registry.parser_for(Path("a.pdf")), PdfParser)
    assert isinstance(registry.parser_for(Path("a.PPTX")), PptxParser)
    assert isinstance(registry.parser_for(Path("a.docx")), DocxParser)
    assert isinstance(registry.parser_for(Path("a.md")), TextParser)
    assert isinstance(registry.parser_for(Path("a.wav")), AudioParser)


def test_registry_rejects_unknown_formats() -> None:
    registry = ParserRegistry(Settings(_env_file=None))
    with pytest.raises(UnsupportedFormatError, match="no parser for"):
        registry.parser_for(Path("archive.zip"))


def test_registry_walk_skips_noise(tmp_path: Path) -> None:
    (tmp_path / "good.md").write_text("# Heading\n\nBody.\n", encoding="utf-8")
    (tmp_path / ".hidden.md").write_text("# Hidden\n\nBody.\n", encoding="utf-8")
    (tmp_path / "~$temp.docx").write_bytes(b"lock file")
    (tmp_path / ".DS_Store").write_bytes(b"junk")
    (tmp_path / "archive.zip").write_bytes(b"zip")
    nested = tmp_path / "week1"
    nested.mkdir()
    (nested / "deep.txt").write_text("Content.\n\nMore.\n", encoding="utf-8")

    registry = ParserRegistry(Settings(_env_file=None))
    found = {path.name for path in registry.walk(tmp_path)}
    assert found == {"good.md", "deep.txt"}


def test_registry_collects_failures_without_aborting(tmp_path: Path) -> None:
    (tmp_path / "fine.md").write_text("# Heading\n\nBody text here.\n", encoding="utf-8")
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.4 nope")
    (tmp_path / "blank.md").write_text("   \n", encoding="utf-8")

    registry = ParserRegistry(Settings(_env_file=None))
    result = registry.ingest_directory(tmp_path)

    assert len(result) == 1
    assert result.documents[0].title == "Heading"
    assert [path.name for path, _ in result.failures] == ["broken.pdf"]
    assert [path.name for path in result.skipped] == ["blank.md"]
    assert result.total_units == 1


def test_registry_rejects_a_file_as_a_directory(tmp_path: Path) -> None:
    path = tmp_path / "single.md"
    path.write_text("# Heading\n\nBody.\n", encoding="utf-8")
    registry = ParserRegistry(Settings(_env_file=None))
    with pytest.raises(ParseError, match="is not a directory"):
        registry.ingest_directory(path)


def test_registry_rejects_a_missing_file(tmp_path: Path) -> None:
    registry = ParserRegistry(Settings(_env_file=None))
    with pytest.raises(ParseError, match="is not a file"):
        registry.parse(tmp_path / "nope.md")


def test_locator_labels_cover_every_kind() -> None:
    assert Locator(kind=LocatorKind.PAGE, number=1).label == "p. 1"
    assert Locator(kind=LocatorKind.SLIDE, number=1).label == "slide 1"
    assert Locator(kind=LocatorKind.TIMESTAMP, start_seconds=65).label == "01:05"
    assert Locator(kind=LocatorKind.SECTION, anchor="Intro").label == "Intro"
