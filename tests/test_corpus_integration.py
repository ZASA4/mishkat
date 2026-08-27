"""Integration over the committed sample corpus.

These tests read the real files in ``sample_docs/`` rather than synthetic fixtures,
because the thing most likely to break in ingestion is a real file format quirk, not
the logic. Audio is excluded: transcription needs a model download, and the audio
grouping logic is unit-tested directly in ``test_ingest.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mishkat.arabic import contains_arabic, has_presentation_forms, normalize_for_index
from mishkat.chunking import chunk_document
from mishkat.config import Settings
from mishkat.ingest.ocr import tesseract_available
from mishkat.ingest.registry import ParserRegistry
from mishkat.schemas import Language, LocatorKind, ParsedDocument

CORPUS = Path(__file__).resolve().parent.parent / "sample_docs"
#: Audio is handled separately — it needs a model download.
DOCUMENT_SUFFIXES = {".pdf", ".pptx", ".docx", ".md"}


def corpus_files() -> list[Path]:
    return sorted(path for path in CORPUS.glob("*") if path.suffix.lower() in DOCUMENT_SUFFIXES)


# The corpus deliberately contains a scanned, text-layer-free Arabic PDF, so parsing all
# of it *requires* an OCR engine. Without one the whole module is skipped with a reason
# rather than erroring: `make test` must stay green for a contributor who has not
# installed Tesseract. CI installs it (see .github/workflows/ci.yml), so the OCR path is
# still genuinely exercised on every push.
pytestmark = [
    pytest.mark.skipif(not corpus_files(), reason="sample_docs/ is empty — run `make sample-docs`"),
    pytest.mark.skipif(
        not tesseract_available(),
        reason="Tesseract is not installed; the corpus contains a scanned PDF that "
        "cannot be parsed without it. Install tesseract-ocr with the ara and eng "
        "language packs to run these.",
    ),
]


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings(_env_file=None)


@pytest.fixture(scope="module")
def documents(settings: Settings) -> list[ParsedDocument]:
    registry = ParserRegistry(settings)
    return [registry.parse(path) for path in corpus_files()]


def test_corpus_has_material_in_both_languages(documents: list[ParsedDocument]) -> None:
    languages = {document.language for document in documents}
    assert Language.ARABIC in languages
    assert Language.ENGLISH in languages


def test_every_corpus_file_parses(documents: list[ParsedDocument]) -> None:
    assert len(documents) == len(corpus_files())
    assert all(document.units for document in documents)


def test_every_locator_kind_is_represented(documents: list[ParsedDocument]) -> None:
    kinds = {unit.locator.kind for document in documents for unit in document.units}
    assert {LocatorKind.PAGE, LocatorKind.SLIDE, LocatorKind.SECTION} <= kinds


def test_all_block_offsets_are_exact(documents: list[ParsedDocument]) -> None:
    for document in documents:
        for unit in document.units:
            for block in unit.blocks:
                assert unit.text[block.char_start : block.char_end] == block.text


def test_arabic_never_arrives_as_mojibake(documents: list[ParsedDocument]) -> None:
    """No replacement characters, and no unrepaired Arabic presentation forms."""
    for document in documents:
        for unit in document.units:
            assert "�" not in unit.text, f"replacement char in {document.source_path}"
            assert not has_presentation_forms(unit.text), (
                f"unrepaired presentation forms in {document.source_path}"
            )


def test_arabic_documents_carry_real_arabic(documents: list[ParsedDocument]) -> None:
    arabic_docs = [doc for doc in documents if doc.language is Language.ARABIC]
    assert len(arabic_docs) >= 4
    for document in arabic_docs:
        joined = " ".join(unit.text for unit in document.units)
        assert contains_arabic(joined)
        assert normalize_for_index(joined)


def test_the_scanned_pdf_is_ocred(documents: list[ParsedDocument]) -> None:
    """The Arabic scan has no text layer at all, so ingestion must have OCR'd it."""
    scanned = next(doc for doc in documents if "muaalajat" in doc.source_path)
    assert scanned.used_ocr is True
    assert scanned.language is Language.ARABIC
    assert scanned.metadata["ocr_pages"] == scanned.metadata["page_count"]
    assert all(block.locator.bbox is not None for unit in scanned.units for block in unit.blocks)


def test_born_digital_pdfs_are_not_ocred(documents: list[ParsedDocument]) -> None:
    intro = next(doc for doc in documents if "intro_to_machine_learning" in doc.source_path)
    assert intro.used_ocr is False
    assert intro.metadata["ocr_pages"] == 0


def test_chunking_the_whole_corpus_preserves_provenance(
    documents: list[ParsedDocument], settings: Settings
) -> None:
    total = 0
    for document in documents:
        units_by_locator = {unit.locator.sort_key(): unit for unit in document.units}
        for chunk in chunk_document(document, settings):
            total += 1
            unit = units_by_locator[chunk.locator.sort_key()]
            assert unit.text[chunk.char_start : chunk.char_end].strip() == chunk.text
            assert chunk.source_path == document.source_path
            assert chunk.doc_id == document.doc_id
            assert chunk.token_count > 0
    assert total >= 40


def test_corpus_chunks_are_language_balanced(
    documents: list[ParsedDocument], settings: Settings
) -> None:
    """A bilingual eval is only meaningful if both languages are actually present."""
    chunks = [chunk for document in documents for chunk in chunk_document(document, settings)]
    arabic = sum(1 for chunk in chunks if chunk.language is Language.ARABIC)
    english = sum(1 for chunk in chunks if chunk.language is Language.ENGLISH)
    assert arabic >= 20
    assert english >= 20
    assert 0.5 <= arabic / english <= 2.0


def test_chunk_ids_are_unique_across_the_corpus(
    documents: list[ParsedDocument], settings: Settings
) -> None:
    ids = [chunk.chunk_id for doc in documents for chunk in chunk_document(doc, settings)]
    assert len(ids) == len(set(ids))
