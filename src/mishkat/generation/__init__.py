"""Grounded answer generation: prompts, citation resolution and the answer engine."""

from mishkat.generation.answer import (
    FOREIGN_SCRIPT_TOLERANCE,
    AnswerEngine,
    StreamEvent,
    foreign_script_ratio,
    has_script_contamination,
    looks_like_refusal,
)
from mishkat.generation.citations import (
    ATTRIBUTION_THRESHOLD,
    Marker,
    attribute_uncited,
    build_citations,
    cited_numbers,
    claim_before,
    find_markers,
    renumber_to_used,
    resolve_span,
    strip_markers,
)
from mishkat.generation.prompts import (
    REFUSAL_AR,
    REFUSAL_EN,
    build_messages,
    detect_question_language,
    format_passage,
    refusal_text,
    select_passages,
)

__all__ = [
    "ATTRIBUTION_THRESHOLD",
    "FOREIGN_SCRIPT_TOLERANCE",
    "REFUSAL_AR",
    "REFUSAL_EN",
    "AnswerEngine",
    "Marker",
    "StreamEvent",
    "attribute_uncited",
    "build_citations",
    "build_messages",
    "cited_numbers",
    "claim_before",
    "detect_question_language",
    "find_markers",
    "foreign_script_ratio",
    "format_passage",
    "has_script_contamination",
    "looks_like_refusal",
    "refusal_text",
    "renumber_to_used",
    "resolve_span",
    "select_passages",
    "strip_markers",
]
