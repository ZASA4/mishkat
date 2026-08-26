"""Shared machinery for every parser: identity, language detection, unit assembly.

A parser's whole job is to turn a file into a :class:`~mishkat.schemas.ParsedDocument`
whose units carry exact provenance. The helpers here make that mechanical, so each
format-specific parser only has to answer "what text is on this page/slide/segment,
and where is it?".
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from pathlib import Path

from mishkat.arabic import clean_display_text, detect_language_tokens
from mishkat.schemas import (
    BoundingBox,
    Language,
    Locator,
    ParsedBlock,
    ParsedDocument,
    ParsedUnit,
    SourceKind,
)

#: Read this many bytes when fingerprinting a file for its stable document id.
FINGERPRINT_BYTES = 1_048_576

_SLUG_SEPARATORS = re.compile(r"[_\-]+")
_LEADING_INDEX = re.compile(r"^\d{1,3}[_\-. ]+")


class ParseError(RuntimeError):
    """A file could not be parsed."""


class UnsupportedFormatError(ParseError):
    """No parser is registered for this file's extension."""


class EmptyDocumentError(ParseError):
    """The file parsed successfully but yielded no extractable text."""


def fingerprint(path: Path) -> str:
    """A stable content fingerprint: SHA-256 over the size and the first MiB.

    Content-based rather than path-based, so moving a file does not orphan its chunks,
    and re-ingesting an unchanged file is a no-op the index builder can detect.
    """
    digest = hashlib.sha256()
    digest.update(str(path.stat().st_size).encode())
    with path.open("rb") as handle:
        digest.update(handle.read(FINGERPRINT_BYTES))
    return digest.hexdigest()[:16]


def make_doc_id(path: Path) -> str:
    """Document id: the file stem plus its content fingerprint."""
    return f"{path.stem[:40]}-{fingerprint(path)}"


def humanize_title(path: Path, embedded_title: str | None = None) -> str:
    """Prefer the title embedded in the file; otherwise derive one from the filename."""
    if embedded_title:
        cleaned = clean_display_text(embedded_title)
        if cleaned:
            return cleaned
    stem = _LEADING_INDEX.sub("", path.stem)
    return _SLUG_SEPARATORS.sub(" ", stem).strip().title() or path.stem


def detect_language(texts: list[str]) -> Language:
    """Classify a document as Arabic, English or mixed from its Arabic letter ratio.

    Text with no alphabetic characters at all — a page of nothing but figures — is
    ``UNKNOWN`` rather than English, because an Arabic ratio of zero is ambiguous
    between "all Latin" and "no letters".
    """
    if not any(char.isalpha() for text in texts for char in text):
        return Language.UNKNOWN
    ratio = detect_language_tokens(texts)
    if ratio >= 0.65:
        return Language.ARABIC
    if ratio <= 0.10:
        return Language.ENGLISH
    return Language.MIXED


class UnitBuilder:
    """Accumulates blocks into a :class:`ParsedUnit`, tracking character offsets.

    Offsets are what make a citation highlightable: every block records the exact
    ``[char_start, char_end)`` range it occupies in the finished unit text, so the
    viewer can map a cited passage back to a rectangle on a page or a moment in audio.
    """

    def __init__(self, locator: Locator, *, ocr: bool = False) -> None:
        self._locator = locator
        self._ocr = ocr
        self._blocks: list[ParsedBlock] = []
        self._parts: list[str] = []
        self._cursor = 0

    def add(
        self,
        text: str,
        *,
        block_type: str = "body",
        heading_path: list[str] | None = None,
        bbox: BoundingBox | None = None,
        locator: Locator | None = None,
    ) -> None:
        """Append a block. Empty or whitespace-only text is silently ignored.

        ``locator`` overrides the unit's own locator for this block, which is how an
        audio segment keeps its individual timestamp inside a minute-long unit.
        """
        cleaned = clean_display_text(text)
        if not cleaned:
            return
        separator = "\n" if self._parts else ""
        start = self._cursor + len(separator)
        end = start + len(cleaned)
        locator = locator or self._locator
        if bbox is not None:
            locator = locator.model_copy(update={"bbox": bbox})
        self._blocks.append(
            ParsedBlock(
                text=cleaned,
                locator=locator,
                heading_path=list(heading_path or []),
                block_type=block_type,  # type: ignore[arg-type]
                char_start=start,
                char_end=end,
                ocr=self._ocr,
            )
        )
        self._parts.append(separator + cleaned)
        self._cursor = end

    @property
    def is_empty(self) -> bool:
        return not self._blocks

    def build(self) -> ParsedUnit:
        return ParsedUnit(
            locator=self._locator,
            text="".join(self._parts),
            blocks=self._blocks,
            ocr=self._ocr,
        )


class Parser(ABC):
    """Base class for format parsers."""

    #: Lower-cased file extensions this parser claims, including the leading dot.
    suffixes: tuple[str, ...] = ()
    #: The :class:`SourceKind` the parser produces.
    source_kind: SourceKind = SourceKind.TEXT

    @abstractmethod
    def parse(self, path: Path) -> ParsedDocument:
        """Parse ``path`` into a document with full provenance."""

    def handles(self, path: Path) -> bool:
        return path.suffix.lower() in self.suffixes

    def _assemble(
        self,
        path: Path,
        units: list[ParsedUnit],
        *,
        title: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> ParsedDocument:
        """Finish a document: drop empty units, detect the language, attach metadata."""
        populated = [unit for unit in units if unit.text.strip()]
        if not populated:
            raise EmptyDocumentError(f"no extractable text in {path}")
        return ParsedDocument(
            doc_id=make_doc_id(path),
            source_path=str(path),
            title=humanize_title(path, title),
            source_kind=self.source_kind,
            units=populated,
            language=detect_language([unit.text for unit in populated]),
            metadata={"filename": path.name, "bytes": path.stat().st_size, **(metadata or {})},
        )
