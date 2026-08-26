"""Pydantic v2 domain models shared across ingestion, retrieval, generation and the API.

These types are the contract between phases. In particular, :class:`Locator` and
:class:`Chunk` carry the provenance invariant: a chunk always knows which file it
came from, where inside that file it sits, and which character range of the parsed
page/slide text it covers — which is what makes a citation highlightable.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import IntEnum, StrEnum
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Language(StrEnum):
    """The language of a piece of text, as detected by script heuristics."""

    ARABIC = "ar"
    ENGLISH = "en"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class LocatorKind(StrEnum):
    """What kind of position inside a source document a locator points at."""

    PAGE = "page"
    SLIDE = "slide"
    TIMESTAMP = "timestamp"
    SECTION = "section"


class SourceKind(StrEnum):
    """The family of the original file."""

    PDF = "pdf"
    PPTX = "pptx"
    DOCX = "docx"
    TEXT = "text"
    MARKDOWN = "markdown"
    AUDIO = "audio"


class BoundingBox(BaseModel):
    """A PDF rectangle in PyMuPDF page coordinates (origin top-left, points)."""

    model_config = ConfigDict(frozen=True)

    x0: float
    y0: float
    x1: float
    y1: float
    page_width: float
    page_height: float

    def as_ratios(self) -> tuple[float, float, float, float]:
        """Normalised (x0, y0, x1, y1) in 0..1, for overlaying on a rendered page."""
        width = self.page_width or 1.0
        height = self.page_height or 1.0
        return (self.x0 / width, self.y0 / height, self.x1 / width, self.y1 / height)


class Locator(BaseModel):
    """Where inside a document a piece of text lives.

    Exactly one coordinate family is populated, matching ``kind``:
    ``page``/``slide`` use ``number``; ``timestamp`` uses ``start_seconds`` and
    ``end_seconds``; ``section`` uses ``anchor``.
    """

    model_config = ConfigDict(frozen=True)

    kind: LocatorKind
    number: int | None = Field(default=None, ge=1)
    start_seconds: float | None = Field(default=None, ge=0)
    end_seconds: float | None = Field(default=None, ge=0)
    anchor: str | None = None
    bbox: BoundingBox | None = None

    @model_validator(mode="after")
    def _check_coordinates(self) -> Self:
        if self.kind in (LocatorKind.PAGE, LocatorKind.SLIDE) and self.number is None:
            raise ValueError(f"locator kind {self.kind} requires a 1-based `number`")
        if self.kind is LocatorKind.TIMESTAMP and self.start_seconds is None:
            raise ValueError("locator kind timestamp requires `start_seconds`")
        if (
            self.start_seconds is not None
            and self.end_seconds is not None
            and self.end_seconds < self.start_seconds
        ):
            raise ValueError("end_seconds must not precede start_seconds")
        return self

    @property
    def label(self) -> str:
        """A short human-readable label, e.g. ``p. 12``, ``slide 3``, ``04:07``."""
        match self.kind:
            case LocatorKind.PAGE:
                return f"p. {self.number}"
            case LocatorKind.SLIDE:
                return f"slide {self.number}"
            case LocatorKind.TIMESTAMP:
                return format_timestamp(self.start_seconds or 0.0)
            case LocatorKind.SECTION:
                return self.anchor or "section"

    @property
    def label_ar(self) -> str:
        """The Arabic rendering of :attr:`label`."""
        match self.kind:
            case LocatorKind.PAGE:
                return f"ص {self.number}"
            case LocatorKind.SLIDE:
                return f"شريحة {self.number}"
            case LocatorKind.TIMESTAMP:
                return format_timestamp(self.start_seconds or 0.0)
            case LocatorKind.SECTION:
                return self.anchor or "قسم"

    def sort_key(self) -> tuple[int, float]:
        """A stable ordering key across locator kinds within one document."""
        if self.number is not None:
            return (self.number, 0.0)
        if self.start_seconds is not None:
            return (0, self.start_seconds)
        return (0, 0.0)


def format_timestamp(seconds: float) -> str:
    """Format seconds as ``mm:ss`` (or ``h:mm:ss`` past an hour)."""
    total = round(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class ParsedBlock(BaseModel):
    """One contiguous run of text extracted from a document, with its position."""

    text: str
    locator: Locator
    heading_path: list[str] = Field(default_factory=list)
    block_type: Literal["heading", "body", "list", "table", "caption", "notes"] = "body"
    char_start: int = Field(default=0, ge=0)
    char_end: int = Field(default=0, ge=0)
    ocr: bool = False

    @model_validator(mode="after")
    def _check_span(self) -> Self:
        if self.char_end < self.char_start:
            raise ValueError("char_end must not precede char_start")
        return self


class ParsedUnit(BaseModel):
    """A page, slide or transcript segment: the addressable unit of a document.

    ``text`` is the full text of the unit. Block ``char_start``/``char_end`` are
    offsets into *this* string, which is what the citation viewer highlights.
    """

    locator: Locator
    text: str
    blocks: list[ParsedBlock] = Field(default_factory=list)
    ocr: bool = False


class ParsedDocument(BaseModel):
    """A source file after parsing, before chunking."""

    doc_id: str
    source_path: str
    title: str
    source_kind: SourceKind
    units: list[ParsedUnit] = Field(default_factory=list)
    language: Language = Language.UNKNOWN
    metadata: dict[str, Any] = Field(default_factory=dict)
    parsed_at: datetime = Field(default_factory=_utcnow)

    @property
    def total_chars(self) -> int:
        return sum(len(unit.text) for unit in self.units)

    @property
    def used_ocr(self) -> bool:
        return any(unit.ocr for unit in self.units)


class Chunk(BaseModel):
    """An indexed passage. This is the unit that is embedded, retrieved and cited.

    ``text`` is the display form — original characters, diacritics intact.
    ``normalized_text`` is the Arabic-folded, lowercased form used for BM25.
    Never render ``normalized_text`` to a user.
    """

    chunk_id: str
    doc_id: str
    source_path: str
    title: str
    source_kind: SourceKind
    text: str
    normalized_text: str
    locator: Locator
    heading_path: list[str] = Field(default_factory=list)
    language: Language = Language.UNKNOWN
    ordinal: int = Field(default=0, ge=0)
    char_start: int = Field(default=0, ge=0)
    char_end: int = Field(default=0, ge=0)
    token_count: int = Field(default=0, ge=0)

    @property
    def citation_label(self) -> str:
        return f"{self.title} — {self.locator.label}"

    @property
    def heading_trail(self) -> str:
        return " › ".join(self.heading_path)


class ScoreBreakdown(BaseModel):
    """Per-retriever scores for one candidate, kept for debugging and the eval harness."""

    dense: float | None = None
    lexical: float | None = None
    rrf: float | None = None
    rerank: float | None = None

    @property
    def final(self) -> float:
        for value in (self.rerank, self.rrf, self.dense, self.lexical):
            if value is not None:
                return value
        return 0.0


class RetrievedChunk(BaseModel):
    """A chunk together with why it was retrieved."""

    chunk: Chunk
    rank: int = Field(ge=1)
    scores: ScoreBreakdown = Field(default_factory=ScoreBreakdown)
    dense_rank: int | None = Field(default=None, ge=1)
    lexical_rank: int | None = Field(default=None, ge=1)

    @property
    def score(self) -> float:
        return self.scores.final


class Citation(BaseModel):
    """A resolved inline citation: marker ``[n]`` mapped to an exact source span."""

    marker: int = Field(ge=1)
    chunk_id: str
    doc_id: str
    source_path: str
    title: str
    source_kind: SourceKind
    locator: Locator
    quote: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    score: float = 0.0
    #: True when the marker was recovered by span matching because the model omitted
    #: it, rather than written by the model. Reported separately by the eval harness,
    #: because the two are not equally trustworthy.
    derived: bool = False

    @property
    def label(self) -> str:
        return f"{self.title} — {self.locator.label}"


class AnswerUsage(BaseModel):
    """Token accounting and throughput for one generation."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    generation_ms: float = 0.0

    @property
    def tokens_per_second(self) -> float:
        if self.generation_ms <= 0:
            return 0.0
        return self.completion_tokens / (self.generation_ms / 1000.0)


class Answer(BaseModel):
    """A grounded answer with its citations, or an explicit refusal."""

    question: str
    text: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    language: Language = Language.UNKNOWN
    trace_id: str | None = None
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    usage: AnswerUsage = Field(default_factory=AnswerUsage)


# --------------------------------------------------------------------------- study


class CardState(StrEnum):
    """FSRS card lifecycle state."""

    NEW = "new"
    LEARNING = "learning"
    REVIEW = "review"
    RELEARNING = "relearning"


class Rating(IntEnum):
    """The four FSRS grades a learner can give a card."""

    AGAIN = 1
    HARD = 2
    GOOD = 3
    EASY = 4


class ReviewLog(BaseModel):
    """One recorded review of a card — the audit trail behind the schedule."""

    card_id: str
    rating: Rating
    reviewed_at: datetime = Field(default_factory=_utcnow)
    elapsed_days: float = Field(default=0.0, ge=0.0)
    scheduled_days: float = Field(default=0.0, ge=0.0)
    stability_before: float = Field(default=0.0, ge=0.0)
    stability_after: float = Field(default=0.0, ge=0.0)
    difficulty_after: float = Field(default=0.0, ge=0.0)
    state_before: CardState = CardState.NEW
    state_after: CardState = CardState.NEW


class ScheduledCard(BaseModel):
    """The FSRS memory state of one card."""

    card_id: str
    state: CardState = CardState.NEW
    stability: float = Field(default=0.0, ge=0.0)
    difficulty: float = Field(default=0.0, ge=0.0)
    due: datetime = Field(default_factory=_utcnow)
    last_review: datetime | None = None
    reps: int = Field(default=0, ge=0)
    lapses: int = Field(default=0, ge=0)
    scheduled_days: float = Field(default=0.0, ge=0.0)

    @property
    def retrievability_reference(self) -> float:
        """Target retrievability the scheduler aims for at the due date."""
        return 0.9


class Flashcard(BaseModel):
    """A single question/answer card, always carrying its source."""

    card_id: str
    front: str
    back: str
    language: Language = Language.UNKNOWN
    deck: str = "Mishkat"
    tags: list[str] = Field(default_factory=list)
    source_path: str = ""
    source_title: str = ""
    locator_label: str = ""
    chunk_id: str = ""


class QuizChoice(BaseModel):
    """One option of a multiple-choice question."""

    key: str = Field(pattern=r"^[A-D]$")
    text: str


class QuizQuestion(BaseModel):
    """An MCQ or short-answer question generated from the corpus."""

    question_id: str
    kind: Literal["mcq", "short"]
    prompt: str
    choices: list[QuizChoice] = Field(default_factory=list)
    correct_key: str | None = None
    reference_answer: str = ""
    explanation: str = ""
    language: Language = Language.UNKNOWN
    source_path: str = ""
    source_title: str = ""
    locator_label: str = ""
    chunk_id: str = ""

    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        if self.kind == "mcq":
            if len(self.choices) < 2:
                raise ValueError("an MCQ needs at least two choices")
            keys = {choice.key for choice in self.choices}
            if self.correct_key not in keys:
                raise ValueError(f"correct_key {self.correct_key!r} is not among {sorted(keys)}")
        elif not self.reference_answer.strip():
            raise ValueError("a short-answer question needs a reference_answer")
        return self


class Quiz(BaseModel):
    """A generated quiz."""

    quiz_id: str
    topic: str
    language: Language = Language.UNKNOWN
    questions: list[QuizQuestion] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utcnow)


class GradedResponse(BaseModel):
    """The result of auto-grading one submitted answer."""

    question_id: str
    correct: bool
    score: float = Field(ge=0.0, le=1.0)
    feedback: str
    expected: str
    submitted: str
    matched_keywords: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)


class QuizResult(BaseModel):
    """A whole graded quiz submission."""

    quiz_id: str
    responses: list[GradedResponse] = Field(default_factory=list)
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    correct_count: int = 0
    total_count: int = 0


class MindMap(BaseModel):
    """A Mermaid mind map plus the sources it was derived from."""

    topic: str
    mermaid: str
    language: Language = Language.UNKNOWN
    citations: list[Citation] = Field(default_factory=list)
