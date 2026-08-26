"""Document ingestion: file in, :class:`~mishkat.schemas.ParsedDocument` out."""

from mishkat.ingest.audio import AudioParser, TranscriptionUnavailableError
from mishkat.ingest.base import (
    EmptyDocumentError,
    ParseError,
    Parser,
    UnsupportedFormatError,
    detect_language,
    fingerprint,
    humanize_title,
    make_doc_id,
)
from mishkat.ingest.docx import DocxParser
from mishkat.ingest.ocr import OCRUnavailableError, recognise_lines, tesseract_available
from mishkat.ingest.pdf import PdfParser
from mishkat.ingest.pptx import PptxParser
from mishkat.ingest.registry import IngestionResult, ParserRegistry
from mishkat.ingest.text import TextParser

__all__ = [
    "AudioParser",
    "DocxParser",
    "EmptyDocumentError",
    "IngestionResult",
    "OCRUnavailableError",
    "ParseError",
    "Parser",
    "ParserRegistry",
    "PdfParser",
    "PptxParser",
    "TextParser",
    "TranscriptionUnavailableError",
    "UnsupportedFormatError",
    "detect_language",
    "fingerprint",
    "humanize_title",
    "make_doc_id",
    "recognise_lines",
    "tesseract_available",
]
