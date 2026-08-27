"""OCR for scanned pages, with word-level bounding boxes.

Mishkat's citation viewer highlights the exact passage inside a rendered page, which
means OCR has to give back more than a wall of text — it has to say *where* each word
was. Tesseract's TSV output does exactly that, so the boxes survive all the way to the
frontend and an Arabic scan can be cited as precisely as a born-digital PDF.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache

import pytesseract
from PIL import Image

from mishkat.observability import get_logger

log = get_logger(__name__)

#: Tesseract confidence below which a word is discarded as noise.
MIN_WORD_CONFIDENCE = 35.0


class OCRUnavailableError(RuntimeError):
    """Tesseract is not installed, or the requested language pack is missing."""


@dataclass(slots=True)
class OCRWord:
    """One recognised word and the box it occupied, in image pixel coordinates."""

    text: str
    confidence: float
    x0: float
    y0: float
    x1: float
    y1: float
    line_id: tuple[int, int, int, int]


@dataclass(slots=True)
class OCRLine:
    """A recognised line: its text and the union of its word boxes."""

    text: str
    confidence: float
    x0: float
    y0: float
    x1: float
    y1: float


@lru_cache(maxsize=1)
def tesseract_available() -> bool:
    """True if the tesseract binary can be found *and* runs.

    `CalledProcessError` has to be caught alongside the obvious ones. It is what
    `pytesseract` raises when the binary exists on PATH but exits non-zero — a broken
    install, a missing shared library, a wrapper script that fails — and it is a
    `SubprocessError`, not an `OSError`, so the narrower except let it escape. A
    capability probe that raises instead of returning False defeats its own purpose and
    breaks the invariant that a missing optional dependency degrades the product rather
    than stopping it.
    """
    if shutil.which("tesseract") is None:
        return False
    try:
        pytesseract.get_tesseract_version()
    except (pytesseract.TesseractNotFoundError, OSError, subprocess.SubprocessError) as exc:
        log.warning("ocr.unavailable", error=str(exc))
        return False
    return True


@lru_cache(maxsize=1)
def available_languages() -> frozenset[str]:
    """The language packs tesseract has installed."""
    if not tesseract_available():
        return frozenset()
    try:
        return frozenset(pytesseract.get_languages(config=""))
    except (pytesseract.TesseractError, OSError, subprocess.SubprocessError) as exc:
        log.warning("ocr.languages_unavailable", error=str(exc))
        return frozenset()


def resolve_languages(requested: str) -> str:
    """Keep only the requested language packs that are actually installed.

    ``ara+eng`` on a machine with no Arabic pack silently returns garbage from
    Tesseract rather than an error, so filtering up front is the difference between a
    clear log line and a corpus full of noise.
    """
    installed = available_languages()
    if not installed:
        raise OCRUnavailableError("tesseract is not installed or has no language data")
    wanted = [code for code in requested.split("+") if code]
    usable = [code for code in wanted if code in installed]
    if not usable:
        raise OCRUnavailableError(
            f"none of the requested OCR languages {wanted} are installed; "
            f"available: {sorted(installed)}"
        )
    if len(usable) != len(wanted):
        log.warning(
            "ocr.language_missing",
            requested=wanted,
            using=usable,
            available=sorted(installed),
        )
    return "+".join(usable)


def recognise_words(image: Image.Image, languages: str) -> list[OCRWord]:
    """Run Tesseract and return every confident word with its bounding box."""
    try:
        data = pytesseract.image_to_data(
            image,
            lang=resolve_languages(languages),
            output_type=pytesseract.Output.DICT,
        )
    except pytesseract.TesseractError as exc:
        raise OCRUnavailableError(f"tesseract failed: {exc}") from exc

    words: list[OCRWord] = []
    for index, raw_text in enumerate(data["text"]):
        text = raw_text.strip()
        if not text:
            continue
        confidence = float(data["conf"][index])
        if confidence < MIN_WORD_CONFIDENCE:
            continue
        left, top = float(data["left"][index]), float(data["top"][index])
        width, height = float(data["width"][index]), float(data["height"][index])
        words.append(
            OCRWord(
                text=text,
                confidence=confidence,
                x0=left,
                y0=top,
                x1=left + width,
                y1=top + height,
                line_id=(
                    int(data["page_num"][index]),
                    int(data["block_num"][index]),
                    int(data["par_num"][index]),
                    int(data["line_num"][index]),
                ),
            )
        )
    return words


def group_lines(words: list[OCRWord]) -> list[OCRLine]:
    """Group words into lines using Tesseract's own block/paragraph/line numbering.

    Word order within a line is Tesseract's reading order, which is already logical
    (right-to-left words come back in logical order for ``ara``), so no reordering is
    applied here — reordering is precisely the bug this codebase refuses to introduce.
    """
    grouped: dict[tuple[int, int, int, int], list[OCRWord]] = {}
    for word in words:
        grouped.setdefault(word.line_id, []).append(word)

    lines: list[OCRLine] = []
    for line_words in grouped.values():
        text = " ".join(word.text for word in line_words)
        if not text.strip():
            continue
        lines.append(
            OCRLine(
                text=text,
                confidence=sum(word.confidence for word in line_words) / len(line_words),
                x0=min(word.x0 for word in line_words),
                y0=min(word.y0 for word in line_words),
                x1=max(word.x1 for word in line_words),
                y1=max(word.y1 for word in line_words),
            )
        )
    lines.sort(key=lambda line: (round(line.y0 / 6), line.x0))
    return lines


def recognise_lines(image: Image.Image, languages: str) -> list[OCRLine]:
    """Full OCR pass over one page image, returned as ordered lines with boxes."""
    return group_lines(recognise_words(image, languages))
