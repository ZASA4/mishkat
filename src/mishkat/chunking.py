"""Layout- and heading-aware chunking that never loses provenance.

**The rule that shapes this module: a chunk never spans two units.** A unit is a page,
a slide, a document section or a stretch of transcript, and it is the thing a citation
names. If a chunk straddled two pages, every citation drawn from it would have to say
"pages 4–5", the viewer could not highlight it, and the eval harness could not score
it. Retrieval quality is recovered instead by carrying the document title and heading
trail into the embedded text, and by expanding to neighbouring chunks at answer time.

Within a unit the packer is otherwise conventional: sentence-aligned segments are
greedily packed to ``chunk_target_tokens``, with a 15% tail overlap so a fact split
across a boundary still appears whole in at least one chunk, and undersized tails are
folded back into the previous chunk.
"""

from __future__ import annotations

from dataclasses import dataclass

from mishkat.arabic import arabic_ratio, normalize_for_index
from mishkat.config import Settings, get_settings
from mishkat.observability import get_logger
from mishkat.schemas import Chunk, Language, ParsedDocument, ParsedUnit
from mishkat.tokenization import estimate_tokens, split_sentences_with_spans

log = get_logger(__name__)


@dataclass(slots=True)
class Segment:
    """A sentence-sized piece of a unit, with its exact offsets into the unit text."""

    text: str
    start: int
    end: int
    tokens: int
    heading_path: tuple[str, ...]
    block_type: str

    @property
    def is_heading(self) -> bool:
        return self.block_type == "heading"


def segment_unit(unit: ParsedUnit) -> list[Segment]:
    """Break a unit into sentence-level segments carrying their offsets and headings.

    Headings and short structural blocks (list items, table rows) are kept whole rather
    than being cut mid-sentence, because splitting them destroys the very structure
    that makes them useful context.
    """
    segments: list[Segment] = []
    for block in unit.blocks:
        heading_path = tuple(block.heading_path)
        if block.block_type in {"heading", "list", "table"}:
            segments.append(
                Segment(
                    text=block.text,
                    start=block.char_start,
                    end=block.char_end,
                    tokens=estimate_tokens(block.text),
                    heading_path=heading_path,
                    block_type=block.block_type,
                )
            )
            continue
        for local_start, local_end in split_sentences_with_spans(block.text):
            text = block.text[local_start:local_end].strip()
            if not text:
                continue
            offset = block.text.index(text, local_start)
            segments.append(
                Segment(
                    text=text,
                    start=block.char_start + offset,
                    end=block.char_start + offset + len(text),
                    tokens=estimate_tokens(text),
                    heading_path=heading_path,
                    block_type=block.block_type,
                )
            )
    return segments


def detect_chunk_language(text: str) -> Language:
    """Label a chunk by its Arabic letter ratio."""
    ratio = arabic_ratio(text)
    if ratio >= 0.65:
        return Language.ARABIC
    if ratio == 0.0:
        return Language.ENGLISH
    if ratio <= 0.10:
        return Language.ENGLISH
    return Language.MIXED


def _pack(segments: list[Segment], settings: Settings) -> list[list[Segment]]:
    """Greedily pack segments into token-budgeted groups with a tail overlap."""
    if not segments:
        return []

    target = settings.chunk_target_tokens
    overlap_budget = settings.chunk_overlap_tokens
    groups: list[list[Segment]] = []
    current: list[Segment] = []
    current_tokens = 0

    for segment in segments:
        # A single segment larger than the whole budget still has to go somewhere;
        # it becomes its own group rather than being cut mid-sentence.
        if current and current_tokens + segment.tokens > target:
            groups.append(current)
            current = _overlap_tail(current, overlap_budget)
            current_tokens = sum(item.tokens for item in current)
        current.append(segment)
        current_tokens += segment.tokens

    if current:
        groups.append(current)

    return _merge_undersized(groups, settings)


def _overlap_tail(group: list[Segment], overlap_budget: int) -> list[Segment]:
    """The trailing segments of ``group`` that fit inside the overlap budget.

    A leading heading is dropped from the overlap: repeating it would waste budget and
    it is re-attached as context to every chunk anyway.
    """
    if overlap_budget <= 0:
        return []
    tail: list[Segment] = []
    total = 0
    for segment in reversed(group):
        if segment.is_heading:
            continue
        if total + segment.tokens > overlap_budget:
            break
        tail.insert(0, segment)
        total += segment.tokens
    return tail


def _merge_undersized(groups: list[list[Segment]], settings: Settings) -> list[list[Segment]]:
    """Fold a too-small trailing group back into its predecessor.

    Only the *last* group is merged: an undersized group in the middle means the packer
    hit a segment bigger than the budget, and merging there would blow past the target.
    """
    if len(groups) < 2:
        return groups
    last_tokens = sum(segment.tokens for segment in groups[-1])
    if last_tokens >= settings.chunk_min_tokens:
        return groups
    merged = list(groups[:-1])
    seen = {(segment.start, segment.end) for segment in merged[-1]}
    merged[-1] = merged[-1] + [
        segment for segment in groups[-1] if (segment.start, segment.end) not in seen
    ]
    return merged


def _build_chunk(
    document: ParsedDocument,
    unit: ParsedUnit,
    group: list[Segment],
    ordinal: int,
) -> Chunk:
    """Assemble one chunk from a packed group of segments."""
    char_start = min(segment.start for segment in group)
    char_end = max(segment.end for segment in group)
    text = unit.text[char_start:char_end].strip()

    heading_path: list[str] = []
    for segment in group:
        if segment.heading_path and list(segment.heading_path) != heading_path:
            heading_path = list(segment.heading_path)
            break

    return Chunk(
        chunk_id=f"{document.doc_id}:{ordinal:04d}",
        doc_id=document.doc_id,
        source_path=document.source_path,
        title=document.title,
        source_kind=document.source_kind,
        text=text,
        normalized_text=normalize_for_index(text),
        locator=unit.locator.model_copy(update={"bbox": None}),
        heading_path=heading_path,
        language=detect_chunk_language(text),
        ordinal=ordinal,
        char_start=char_start,
        char_end=char_end,
        token_count=estimate_tokens(text),
    )


def chunk_document(document: ParsedDocument, settings: Settings | None = None) -> list[Chunk]:
    """Split a parsed document into indexable chunks with exact provenance."""
    config = settings or get_settings()
    chunks: list[Chunk] = []

    for unit in document.units:
        segments = segment_unit(unit)
        if not segments:
            continue
        for group in _pack(segments, config):
            if not group:
                continue
            chunk = _build_chunk(document, unit, group, len(chunks))
            if chunk.text:
                chunks.append(chunk)

    log.info(
        "chunk.document",
        doc_id=document.doc_id,
        units=len(document.units),
        chunks=len(chunks),
        mean_tokens=round(sum(c.token_count for c in chunks) / max(len(chunks), 1), 1),
    )
    return chunks


def embedding_text(chunk: Chunk) -> str:
    """The string actually handed to the embedder.

    Prefixing the document title and heading trail is what lets a 60-token slide
    compete with a 700-token page: the chunk is short, but the query "what is dropout
    in the Arabic lecture" still has the lecture title to match against.
    """
    context = " › ".join(filter(None, [chunk.title, *chunk.heading_path]))
    return f"{context}\n{chunk.text}" if context else chunk.text
