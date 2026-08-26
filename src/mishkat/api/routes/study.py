"""Study tools over HTTP: flashcards, Anki export, quizzes, mind maps and review."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from mishkat.api.deps import AppState
from mishkat.observability import bind_trace, get_logger
from mishkat.schemas import (
    CardState,
    Flashcard,
    MindMap,
    Quiz,
    QuizResult,
    Rating,
    ReviewLog,
    ScheduledCard,
)
from mishkat.study.anki import AnkiExportError, export_deck
from mishkat.study.flashcards import FlashcardError, FlashcardGenerator
from mishkat.study.fsrs import FSRS, due_cards, new_card
from mishkat.study.mindmap import MindMapError, MindMapGenerator
from mishkat.study.quiz import QuizError, QuizGenerator, grade_quiz

log = get_logger(__name__)
router = APIRouter(prefix="/api/study", tags=["study"])


class FlashcardRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=200)
    limit: int = Field(default=10, ge=1, le=40)
    language: Literal["ar", "en", ""] = ""
    deck: str = Field(default="Mishkat", max_length=80)


class FlashcardResponse(BaseModel):
    topic: str
    deck: str
    cards: list[Flashcard]
    trace_id: str | None = None


class QuizRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=200)
    mcq_count: int = Field(default=4, ge=0, le=12)
    short_count: int = Field(default=2, ge=0, le=8)
    language: Literal["ar", "en", ""] = ""


class QuizResponse(BaseModel):
    quiz: Quiz
    trace_id: str | None = None


class GradeRequest(BaseModel):
    quiz: Quiz
    answers: dict[str, str] = Field(default_factory=dict)


class MindMapRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=200)
    language: Literal["ar", "en", ""] = ""


class ReviewRequest(BaseModel):
    """One graded review of a card."""

    card: ScheduledCard | None = None
    card_id: str = Field(min_length=1, max_length=120)
    rating: Rating
    request_retention: float = Field(default=0.9, ge=0.7, le=0.99)


class ReviewResponse(BaseModel):
    card: ScheduledCard
    log: ReviewLog
    #: The interval each button would have produced, in days — what the UI labels them with.
    preview: dict[str, float]


class SchedulePreviewRequest(BaseModel):
    cards: list[ScheduledCard] = Field(default_factory=list, max_length=2000)
    limit: int = Field(default=50, ge=1, le=500)


class SchedulePreviewResponse(BaseModel):
    due: list[ScheduledCard]
    due_count: int
    total: int
    by_state: dict[str, int]


def _trace_id(request: Request) -> str | None:
    value = getattr(request.state, "trace_id", None)
    return str(value) if value else None


def _require_index(state: AppState) -> None:
    ready, detail = state.index_status()
    if not ready:
        raise HTTPException(status_code=503, detail=detail)


# ----------------------------------------------------------------------- flashcards


@router.post("/flashcards", response_model=FlashcardResponse)
async def make_flashcards(request: Request, payload: FlashcardRequest) -> FlashcardResponse:
    """Generate source-attributed flashcards for a topic."""
    state: AppState = request.app.state.mishkat
    _require_index(state)

    generator = FlashcardGenerator(state.settings, retriever=state.retriever, llm=state.llm)
    with bind_trace("api.flashcards", trace_id=_trace_id(request), topic=payload.topic) as trace:
        try:
            cards = await generator.generate(
                payload.topic,
                deck=payload.deck,
                limit=payload.limit,
                language=payload.language or None,
            )
        except FlashcardError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return FlashcardResponse(
        topic=payload.topic, deck=payload.deck, cards=cards, trace_id=trace.trace_id
    )


@router.post("/flashcards/export")
async def export_flashcards(
    request: Request,
    cards: Annotated[list[Flashcard], Body(embed=True)],
    deck: Annotated[str, Body(embed=True)] = "Mishkat",
) -> FileResponse:
    """Export cards as an Anki `.apkg` the student can import directly."""
    state: AppState = request.app.state.mishkat
    if not cards:
        raise HTTPException(status_code=422, detail="no cards to export")

    safe_deck = "".join(char for char in deck if char.isalnum() or char in " -_")[:60].strip()
    target = state.settings.exports_dir / f"{safe_deck or 'mishkat'}.apkg"
    state.settings.exports_dir.mkdir(parents=True, exist_ok=True)
    try:
        path = export_deck(cards, target, deck_name=deck)
    except AnkiExportError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return FileResponse(
        path,
        media_type="application/octet-stream",
        filename=Path(path).name,
    )


# ---------------------------------------------------------------------------- quiz


@router.post("/quiz", response_model=QuizResponse)
async def make_quiz(request: Request, payload: QuizRequest) -> QuizResponse:
    """Generate a validated quiz for a topic."""
    state: AppState = request.app.state.mishkat
    _require_index(state)

    generator = QuizGenerator(state.settings, retriever=state.retriever, llm=state.llm)
    with bind_trace("api.quiz", trace_id=_trace_id(request), topic=payload.topic) as trace:
        try:
            quiz = await generator.generate(
                payload.topic,
                mcq_count=payload.mcq_count,
                short_count=payload.short_count,
                language=payload.language or None,
            )
        except QuizError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return QuizResponse(quiz=quiz, trace_id=trace.trace_id)


@router.post("/quiz/grade", response_model=QuizResult)
async def grade(payload: GradeRequest) -> QuizResult:
    """Grade a submission. Deterministic — no model is consulted."""
    return grade_quiz(payload.quiz, payload.answers)


# ------------------------------------------------------------------------ mind map


@router.post("/mindmap", response_model=MindMap)
async def make_mindmap(request: Request, payload: MindMapRequest) -> MindMap:
    """Build a cited Mermaid mind map of a topic."""
    state: AppState = request.app.state.mishkat
    _require_index(state)

    generator = MindMapGenerator(state.settings, retriever=state.retriever, llm=state.llm)
    with bind_trace("api.mindmap", trace_id=_trace_id(request), topic=payload.topic):
        try:
            return await generator.generate(payload.topic, language=payload.language or None)
        except MindMapError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc


# -------------------------------------------------------------------------- review


@router.post("/review", response_model=ReviewResponse)
async def review(payload: ReviewRequest) -> ReviewResponse:
    """Apply one FSRS review.

    The card's memory state lives in the client, not on the server: Mishkat stores no
    user data, and a scheduler is a pure function of (card, grade, elapsed time).
    """
    scheduler = FSRS(request_retention=payload.request_retention)
    card = payload.card or new_card(payload.card_id)
    if card.card_id != payload.card_id:
        card = card.model_copy(update={"card_id": payload.card_id})

    updated, log_entry = scheduler.review(card, payload.rating)
    return ReviewResponse(card=updated, log=log_entry, preview=scheduler.preview(updated))


@router.post("/schedule", response_model=SchedulePreviewResponse)
async def schedule(payload: SchedulePreviewRequest) -> SchedulePreviewResponse:
    """Which cards are due now, most overdue first."""
    ready = due_cards(payload.cards, limit=payload.limit)
    by_state: dict[str, int] = {}
    for card in payload.cards:
        key = card.state.value if isinstance(card.state, CardState) else str(card.state)
        by_state[key] = by_state.get(key, 0) + 1
    return SchedulePreviewResponse(
        due=ready,
        due_count=len(due_cards(payload.cards)),
        total=len(payload.cards),
        by_state=by_state,
    )
