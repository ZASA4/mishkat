"""Parser registry and directory walking — the front door of the ingestion pipeline."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from mishkat.config import Settings, get_settings
from mishkat.ingest.audio import AudioParser
from mishkat.ingest.base import EmptyDocumentError, ParseError, Parser, UnsupportedFormatError
from mishkat.ingest.docx import DocxParser
from mishkat.ingest.pdf import PdfParser
from mishkat.ingest.pptx import PptxParser
from mishkat.ingest.text import TextParser
from mishkat.observability import get_logger, stage
from mishkat.schemas import ParsedDocument

log = get_logger(__name__)

#: Files and directories never worth walking into.
_IGNORED_NAMES = frozenset({".DS_Store", "Thumbs.db", "__MACOSX"})
_IGNORED_PREFIXES = (".", "~$")


class IngestionResult:
    """What one directory ingestion produced, including what it could not read."""

    def __init__(self) -> None:
        self.documents: list[ParsedDocument] = []
        self.failures: list[tuple[Path, str]] = []
        self.skipped: list[Path] = []

    @property
    def total_units(self) -> int:
        return sum(len(document.units) for document in self.documents)

    def __len__(self) -> int:
        return len(self.documents)


class ParserRegistry:
    """Maps a file extension to the parser that owns it."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._parsers: tuple[Parser, ...] = (
            PdfParser(self._settings),
            PptxParser(),
            DocxParser(),
            TextParser(),
            AudioParser(self._settings),
        )

    @property
    def supported_suffixes(self) -> frozenset[str]:
        return frozenset(suffix for parser in self._parsers for suffix in parser.suffixes)

    def parser_for(self, path: Path) -> Parser:
        """The parser that handles ``path``.

        Raises:
            UnsupportedFormatError: if no registered parser claims the extension.
        """
        for parser in self._parsers:
            if parser.handles(path):
                return parser
        raise UnsupportedFormatError(
            f"no parser for {path.suffix!r}; supported: {sorted(self.supported_suffixes)}"
        )

    def parse(self, path: Path) -> ParsedDocument:
        """Parse one file, raising :class:`ParseError` subclasses on failure."""
        resolved = Path(path)
        if not resolved.is_file():
            raise ParseError(f"{resolved} is not a file")
        parser = self.parser_for(resolved)
        with stage(None, "parse", path=str(resolved), parser=type(parser).__name__):
            return parser.parse(resolved)

    def walk(self, root: Path) -> Iterator[Path]:
        """Yield every ingestible file under ``root``, in a stable order."""
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if any(part in _IGNORED_NAMES for part in path.parts):
                continue
            if path.name.startswith(_IGNORED_PREFIXES):
                continue
            if path.suffix.lower() in self.supported_suffixes:
                yield path

    def ingest_directory(self, root: Path) -> IngestionResult:
        """Parse every supported file under ``root``, collecting failures rather than raising.

        One unreadable file must not abort a 300-file course folder, so failures are
        recorded and reported at the end. Nothing is swallowed silently.
        """
        result = IngestionResult()
        if not root.is_dir():
            raise ParseError(f"{root} is not a directory")

        for path in self.walk(root):
            try:
                result.documents.append(self.parse(path))
            except EmptyDocumentError as exc:
                log.warning("ingest.empty", path=str(path), error=str(exc))
                result.skipped.append(path)
            except ParseError as exc:
                log.exception("ingest.failed", path=str(path), error=str(exc))
                result.failures.append((path, str(exc)))

        log.info(
            "ingest.directory.complete",
            root=str(root),
            documents=len(result.documents),
            units=result.total_units,
            failures=len(result.failures),
            skipped=len(result.skipped),
        )
        return result
