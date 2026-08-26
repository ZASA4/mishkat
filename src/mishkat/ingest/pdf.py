"""PDF parsing: text layer first, OCR fallback for scanned pages.

Three things make this parser more than a `get_text()` wrapper:

* **Per-page OCR fallback.** A page is judged scanned by how little text it yields, so
  a mixed PDF — a born-digital report with photocopied appendices — gets the right
  treatment page by page rather than being classified as a whole.
* **Bounding boxes.** Every block carries the rectangle it occupied, normalised against
  the page size, so a citation can be highlighted on the rendered page.
* **Arabic repair.** Text layers that store shaped glyphs in visual order are repaired
  on the way in (see :func:`mishkat.arabic.repair_pdf_extraction`), which is the
  difference between an Arabic PDF being searchable and being mojibake.
"""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
from PIL import Image

from mishkat.arabic import repair_pdf_extraction
from mishkat.config import Settings, get_settings
from mishkat.ingest.base import ParseError, Parser, UnitBuilder
from mishkat.ingest.ocr import OCRUnavailableError, recognise_lines, tesseract_available
from mishkat.observability import get_logger
from mishkat.schemas import (
    BoundingBox,
    Locator,
    LocatorKind,
    ParsedDocument,
    ParsedUnit,
    SourceKind,
)

#: One extracted text block: its repaired text and its rectangle on the page.
TextBlock = tuple[str, tuple[float, float, float, float]]

log = get_logger(__name__)

#: DPI used when rasterising a page for OCR. 200 is the accuracy/speed knee for
#: Tesseract on A4 body text; below ~150 Arabic diacritics start to be lost.
OCR_DPI = 200

#: A text block shorter than this is treated as a stray artefact, not content.
MIN_BLOCK_CHARS = 3


class PdfParser(Parser):
    """Parse a PDF into one :class:`~mishkat.schemas.ParsedUnit` per page."""

    suffixes = (".pdf",)
    source_kind = SourceKind.PDF

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def parse(self, path: Path) -> ParsedDocument:
        try:
            document = pymupdf.open(path)
        except (pymupdf.FileDataError, RuntimeError) as exc:
            raise ParseError(f"could not open PDF {path}: {exc}") from exc

        units: list[ParsedUnit] = []
        ocr_pages = 0
        with document:
            for index in range(document.page_count):
                page: pymupdf.Page = document.load_page(index)
                unit = self._parse_page(page, index + 1)
                if unit is None:
                    continue
                ocr_pages += int(unit.ocr)
                units.append(unit)
            embedded_title = str(document.metadata.get("title") or "") if document.metadata else ""
            page_count = document.page_count

        log.info(
            "ingest.pdf.parsed",
            path=str(path),
            pages=page_count,
            ocr_pages=ocr_pages,
        )
        return self._assemble(
            path,
            units,
            title=embedded_title,
            metadata={"page_count": page_count, "ocr_pages": ocr_pages},
        )

    # ------------------------------------------------------------------ internals

    def _parse_page(self, page: pymupdf.Page, number: int) -> ParsedUnit | None:
        """Parse a single page, falling back to OCR when the text layer is thin."""
        blocks = self._text_blocks(page)
        extracted_chars = sum(len(text) for text, _ in blocks)

        if extracted_chars >= self._settings.ocr_min_chars_per_page:
            return self._build_text_unit(page, number, blocks)

        if not self._settings.ocr_enabled:
            log.warning("ingest.pdf.page_empty", page=number, chars=extracted_chars)
            return self._build_text_unit(page, number, blocks) if blocks else None

        try:
            return self._build_ocr_unit(page, number)
        except (OCRUnavailableError, ValueError) as exc:
            log.warning("ingest.pdf.ocr_failed", page=number, error=str(exc))
            return self._build_text_unit(page, number, blocks) if blocks else None

    @staticmethod
    def _text_blocks(page: pymupdf.Page) -> list[TextBlock]:
        """Extract text blocks and their rectangles, repaired and in reading order."""
        raw = page.get_text("blocks")
        blocks: list[TextBlock] = []
        for x0, y0, x1, y1, text, _block_no, block_type in raw:
            if block_type != 0:  # 1 == image block
                continue
            repaired = repair_pdf_extraction(text).strip()
            if len(repaired) < MIN_BLOCK_CHARS:
                continue
            blocks.append((repaired, (x0, y0, x1, y1)))
        return blocks

    def _build_text_unit(
        self, page: pymupdf.Page, number: int, blocks: list[TextBlock]
    ) -> ParsedUnit | None:
        if not blocks:
            return None
        locator = Locator(kind=LocatorKind.PAGE, number=number)
        builder = UnitBuilder(locator)
        width, height = page.rect.width, page.rect.height
        for text, (x0, y0, x1, y1) in blocks:
            builder.add(
                text,
                bbox=BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1, page_width=width, page_height=height),
            )
        return None if builder.is_empty else builder.build()

    def _build_ocr_unit(self, page: pymupdf.Page, number: int) -> ParsedUnit:
        """Rasterise the page and OCR it, mapping word boxes back to page coordinates."""
        if not tesseract_available():
            raise OCRUnavailableError("tesseract binary not found")

        pixmap = page.get_pixmap(dpi=OCR_DPI)
        image = Image.open(io.BytesIO(pixmap.tobytes("png")))
        lines = recognise_lines(image, self._settings.ocr_languages)
        if not lines:
            raise ValueError(f"OCR produced no text for page {number}")

        # Pixel coordinates at OCR_DPI back to PDF points (72 per inch).
        scale = 72.0 / OCR_DPI
        locator = Locator(kind=LocatorKind.PAGE, number=number)
        builder = UnitBuilder(locator, ocr=True)
        width, height = page.rect.width, page.rect.height
        for line in lines:
            builder.add(
                line.text,
                bbox=BoundingBox(
                    x0=line.x0 * scale,
                    y0=line.y0 * scale,
                    x1=line.x1 * scale,
                    y1=line.y1 * scale,
                    page_width=width,
                    page_height=height,
                ),
            )
        if builder.is_empty:
            raise ValueError(f"OCR produced no usable lines for page {number}")
        log.info("ingest.pdf.ocr_page", page=number, lines=len(lines))
        return builder.build()
