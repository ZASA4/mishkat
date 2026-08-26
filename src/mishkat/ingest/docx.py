"""Word parsing: sections delimited by real heading styles.

A .docx has no pages — pagination happens at render time in Word — so inventing page
numbers would be a lie. Instead each top-level heading opens a
:class:`~mishkat.schemas.LocatorKind.SECTION` unit anchored on the heading text, which
is both honest and more useful: "Backpropagation" is a better citation than "p. 4".
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.opc.exceptions import PackageNotFoundError

from mishkat.ingest.base import ParseError, Parser, UnitBuilder
from mishkat.observability import get_logger
from mishkat.schemas import Locator, LocatorKind, ParsedDocument, ParsedUnit, SourceKind

log = get_logger(__name__)

#: Style names that open a new section, by prefix (covers localised Word installs
#: that use "Heading 1" as well as templates using "Title".)
_HEADING_PREFIXES = ("heading", "title", "subtitle")


class DocxParser(Parser):
    """Parse a .docx into one unit per top-level section."""

    suffixes = (".docx",)
    source_kind = SourceKind.DOCX

    def parse(self, path: Path) -> ParsedDocument:
        try:
            document = Document(str(path))
        except (PackageNotFoundError, ValueError, KeyError) as exc:
            raise ParseError(f"could not open DOCX {path}: {exc}") from exc

        units: list[ParsedUnit] = []
        doc_title = ""
        heading_path: list[str] = []
        builder: UnitBuilder | None = None
        section_number = 0

        def flush() -> None:
            nonlocal builder
            if builder is not None and not builder.is_empty:
                units.append(builder.build())
            builder = None

        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            level = self._heading_level(paragraph.style.name if paragraph.style else "")

            if level is not None and level <= 1:
                flush()
                section_number += 1
                if not doc_title:
                    doc_title = text
                heading_path = [text]
                builder = UnitBuilder(
                    Locator(kind=LocatorKind.SECTION, anchor=text, number=section_number)
                )
                builder.add(text, block_type="heading", heading_path=heading_path)
                continue

            if builder is None:
                section_number += 1
                heading_path = [doc_title] if doc_title else []
                builder = UnitBuilder(
                    Locator(
                        kind=LocatorKind.SECTION,
                        anchor=doc_title or path.stem,
                        number=section_number,
                    )
                )

            if level is not None:
                heading_path = [*heading_path[:1], text]
                builder.add(text, block_type="heading", heading_path=heading_path)
            else:
                block_type = "list" if self._is_list(paragraph) else "body"
                builder.add(text, block_type=block_type, heading_path=heading_path)

        flush()

        for table in document.tables:
            text = self._table_text(table)
            if not text:
                continue
            section_number += 1
            table_builder = UnitBuilder(
                Locator(kind=LocatorKind.SECTION, anchor="Table", number=section_number)
            )
            table_builder.add(text, block_type="table")
            units.append(table_builder.build())

        log.info("ingest.docx.parsed", path=str(path), sections=len(units))
        return self._assemble(path, units, title=doc_title, metadata={"section_count": len(units)})

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _heading_level(style_name: str) -> int | None:
        """The outline level of a paragraph style, or None if it is body text."""
        lowered = style_name.strip().lower()
        if not lowered.startswith(_HEADING_PREFIXES):
            return None
        if lowered.startswith(("title", "subtitle")):
            return 0
        digits = "".join(char for char in lowered if char.isdigit())
        return int(digits) if digits else 1

    @staticmethod
    def _is_list(paragraph: object) -> bool:
        style_name = getattr(getattr(paragraph, "style", None), "name", "") or ""
        return "list" in style_name.lower()

    @staticmethod
    def _table_text(table: object) -> str:
        rows = []
        for row in table.rows:  # type: ignore[attr-defined]
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        return "\n".join(rows)
