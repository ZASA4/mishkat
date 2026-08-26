"""PowerPoint parsing: one unit per slide, with speaker notes kept separate.

Slide decks are the most common form a student's course material takes, and they are
also the format where naive extraction loses the most: text boxes come out in shape
order rather than reading order, tables collapse, and speaker notes — often the only
prose on the slide — are dropped entirely. This parser fixes all three.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.exc import PackageNotFoundError

from mishkat.ingest.base import ParseError, Parser, UnitBuilder
from mishkat.observability import get_logger
from mishkat.schemas import Locator, LocatorKind, ParsedDocument, ParsedUnit, SourceKind

log = get_logger(__name__)


class PptxParser(Parser):
    """Parse a .pptx into one :class:`~mishkat.schemas.ParsedUnit` per slide."""

    suffixes = (".pptx",)
    source_kind = SourceKind.PPTX

    def parse(self, path: Path) -> ParsedDocument:
        try:
            presentation = Presentation(str(path))
        except (PackageNotFoundError, ValueError, KeyError) as exc:
            raise ParseError(f"could not open PPTX {path}: {exc}") from exc

        units: list[ParsedUnit] = []
        deck_title = ""
        slide_count = 0
        for number, slide in enumerate(presentation.slides, start=1):
            slide_count = number
            unit = self._parse_slide(slide, number)
            if unit is None:
                continue
            if not deck_title and unit.blocks:
                deck_title = unit.blocks[0].text.splitlines()[0]
            units.append(unit)

        log.info("ingest.pptx.parsed", path=str(path), slides=len(units))
        return self._assemble(
            path,
            units,
            title=deck_title,
            metadata={"slide_count": slide_count},
        )

    # ------------------------------------------------------------------ internals

    def _parse_slide(self, slide: object, number: int) -> ParsedUnit | None:
        locator = Locator(kind=LocatorKind.SLIDE, number=number)
        builder = UnitBuilder(locator)

        title_text = self._slide_title(slide)
        heading_path = [title_text] if title_text else []
        if title_text:
            builder.add(title_text, block_type="heading")

        for shape in self._reading_order(slide):
            if shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text and text != title_text:
                    builder.add(text, heading_path=heading_path)
            elif getattr(shape, "has_table", False):
                builder.add(
                    self._table_text(shape.table), block_type="table", heading_path=heading_path
                )

        notes = self._notes(slide)
        if notes:
            builder.add(notes, block_type="notes", heading_path=heading_path)

        return None if builder.is_empty else builder.build()

    @staticmethod
    def _reading_order(slide: object) -> list:  # type: ignore[type-arg]
        """Sort shapes top-to-bottom then left-to-right, so text reads as it looks.

        Shape order in the XML is z-order — the order the author *created* boxes in —
        which routinely puts a footnote before the heading it belongs under.
        """
        shapes = list(slide.shapes)  # type: ignore[attr-defined]
        return sorted(
            shapes,
            key=lambda shape: (
                round((shape.top or 0) / 100_000),
                round((shape.left or 0) / 100_000),
            ),
        )

    @staticmethod
    def _slide_title(slide: object) -> str:
        """The slide's title placeholder, or the topmost text box as a stand-in."""
        title_shape = getattr(slide.shapes, "title", None)  # type: ignore[attr-defined]
        if title_shape is not None and title_shape.has_text_frame:
            text = str(title_shape.text_frame.text).strip()
            if text:
                return text
        candidates = [
            shape
            for shape in slide.shapes  # type: ignore[attr-defined]
            if shape.has_text_frame and shape.text_frame.text.strip()
        ]
        if not candidates:
            return ""
        topmost = min(candidates, key=lambda shape: shape.top or 0)
        first_line = topmost.text_frame.text.strip().splitlines()[0]
        return first_line if len(first_line) <= 120 else ""

    @staticmethod
    def _table_text(table: object) -> str:
        """Flatten a table to pipe-separated rows, which survives chunking intact."""
        rows = []
        for row in table.rows:  # type: ignore[attr-defined]
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        return "\n".join(rows)

    @staticmethod
    def _notes(slide: object) -> str:
        """Speaker notes, which frequently carry the actual explanation."""
        if not getattr(slide, "has_notes_slide", False):
            return ""
        notes_frame = slide.notes_slide.notes_text_frame  # type: ignore[attr-defined]
        return notes_frame.text.strip() if notes_frame is not None else ""
