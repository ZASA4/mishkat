"""Markdown and plain-text parsing, with sections anchored on headings.

Markdown gets structure for free: ATX headings delimit sections, so a citation can say
"Multi-head attention" instead of "line 214". Plain text without headings falls back to
fixed-size sections, which is honest — there is nothing else to anchor on.
"""

from __future__ import annotations

import re
from pathlib import Path

from mishkat.ingest.base import ParseError, Parser, UnitBuilder
from mishkat.observability import get_logger
from mishkat.schemas import Locator, LocatorKind, ParsedDocument, ParsedUnit, SourceKind

log = get_logger(__name__)

_ATX_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*$")
_SETEXT_UNDERLINE = re.compile(r"^(=+|-{3,})\s*$")
_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_FRONT_MATTER_FIELD = re.compile(r"^(\w+):\s*(.*)$", re.MULTILINE)
_FENCE = re.compile(r"^(```|~~~)")

#: Paragraphs per section when a plain-text file has no headings at all.
PARAGRAPHS_PER_FALLBACK_SECTION = 6


class TextParser(Parser):
    """Parse Markdown or plain text into heading-delimited sections."""

    suffixes = (".md", ".markdown", ".txt", ".text")
    source_kind = SourceKind.MARKDOWN

    def parse(self, path: Path) -> ParsedDocument:
        try:
            raw = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
                log.warning("ingest.text.replaced_undecodable_bytes", path=str(path))
            except OSError as exc:
                raise ParseError(f"could not read {path}: {exc}") from exc
        except OSError as exc:
            raise ParseError(f"could not read {path}: {exc}") from exc

        front_matter, body = self._split_front_matter(raw)
        units = self._sectionise(body, path)

        self.source_kind = (
            SourceKind.MARKDOWN if path.suffix.lower() in {".md", ".markdown"} else SourceKind.TEXT
        )
        log.info("ingest.text.parsed", path=str(path), sections=len(units))
        return self._assemble(
            path,
            units,
            title=front_matter.get("title") or self._first_heading(body),
            metadata={"section_count": len(units), **front_matter},
        )

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _split_front_matter(raw: str) -> tuple[dict[str, str], str]:
        """Peel off a YAML front-matter block without needing a YAML parser."""
        match = _FRONT_MATTER.match(raw)
        if match is None:
            return {}, raw
        fields = {
            key: value.strip().strip("\"'")
            for key, value in _FRONT_MATTER_FIELD.findall(match.group(1))
        }
        return fields, raw[match.end() :]

    @staticmethod
    def _first_heading(body: str) -> str:
        for line in body.splitlines():
            match = _ATX_HEADING.match(line)
            if match:
                return match.group(2)
        return ""

    def _sectionise(self, body: str, path: Path) -> list[ParsedUnit]:
        lines = body.splitlines()
        headings = self._heading_positions(lines)

        if not headings:
            return self._fallback_sections(body, path)

        units: list[ParsedUnit] = []
        heading_path: list[str] = []
        for number, (index, level, title) in enumerate(headings, start=1):
            end = headings[number][0] if number < len(headings) else len(lines)
            heading_path = [*heading_path[: max(level - 1, 0)], title]

            builder = UnitBuilder(Locator(kind=LocatorKind.SECTION, anchor=title, number=number))
            builder.add(title, block_type="heading", heading_path=heading_path)
            for block, block_type in self._blocks(lines[index + 1 : end]):
                builder.add(block, block_type=block_type, heading_path=heading_path)
            if not builder.is_empty:
                units.append(builder.build())
        return units

    @staticmethod
    def _heading_positions(lines: list[str]) -> list[tuple[int, int, str]]:
        """Find ATX and Setext headings, ignoring anything inside a fenced code block."""
        positions: list[tuple[int, int, str]] = []
        in_fence = False
        for index, line in enumerate(lines):
            if _FENCE.match(line.strip()):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            match = _ATX_HEADING.match(line)
            if match:
                positions.append((index, len(match.group(1)), match.group(2).strip()))
                continue
            if (
                index > 0
                and _SETEXT_UNDERLINE.match(line)
                and lines[index - 1].strip()
                and not _ATX_HEADING.match(lines[index - 1])
            ):
                level = 1 if line.strip().startswith("=") else 2
                positions.append((index - 1, level, lines[index - 1].strip()))
        return positions

    @staticmethod
    def _blocks(lines: list[str]) -> list[tuple[str, str]]:
        """Group lines into paragraphs, list runs and fenced code blocks."""
        blocks: list[tuple[str, str]] = []
        buffer: list[str] = []
        buffer_type = "body"
        in_fence = False

        def flush() -> None:
            nonlocal buffer, buffer_type
            if buffer:
                blocks.append(("\n".join(buffer).strip(), buffer_type))
                buffer = []
                buffer_type = "body"

        for raw_line in lines:
            line = raw_line.rstrip()
            stripped = line.strip()

            if _FENCE.match(stripped):
                if in_fence:
                    buffer.append(line)
                    flush()
                    in_fence = False
                else:
                    flush()
                    in_fence = True
                    buffer_type = "caption"
                    buffer.append(line)
                continue

            if in_fence:
                buffer.append(line)
                continue

            if not stripped:
                flush()
                continue

            is_list_item = bool(re.match(r"^\s*([-*+]|\d+[.)])\s+", line))
            line_type = "list" if is_list_item else "body"
            if buffer and line_type != buffer_type:
                flush()
            buffer_type = line_type
            buffer.append(stripped)

        flush()
        return [(text, kind) for text, kind in blocks if text]

    def _fallback_sections(self, body: str, path: Path) -> list[ParsedUnit]:
        """Plain text with no headings: fixed-size sections anchored on the filename."""
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
        units: list[ParsedUnit] = []
        for number, start in enumerate(
            range(0, len(paragraphs), PARAGRAPHS_PER_FALLBACK_SECTION), start=1
        ):
            chunk = paragraphs[start : start + PARAGRAPHS_PER_FALLBACK_SECTION]
            builder = UnitBuilder(
                Locator(
                    kind=LocatorKind.SECTION,
                    anchor=f"{path.stem} · part {number}",
                    number=number,
                )
            )
            for paragraph in chunk:
                builder.add(paragraph)
            if not builder.is_empty:
                units.append(builder.build())
        return units
