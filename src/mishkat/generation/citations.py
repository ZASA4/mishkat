"""Turning ``[n]`` markers into citations that resolve to exact source spans.

A citation chip in the UI has to open the right PDF page with the right sentences
highlighted, so "[2] means the second passage" is only half the job. The other half is
finding *which part* of that passage the model actually used, which is what
:func:`resolve_span` does: it scores each sentence of the cited chunk against the answer
sentence carrying the marker, then returns the best contiguous run of sentences and its
character offsets in the source unit.

Everything here is offset arithmetic on text that already exists. No span is ever
invented, and a marker pointing at a passage that was not supplied is dropped rather
than guessed at.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from mishkat.arabic import analyze
from mishkat.observability import get_logger
from mishkat.schemas import Chunk, Citation, RetrievedChunk
from mishkat.tokenization import split_sentences_with_spans

log = get_logger(__name__)

#: `[3]`, `[3][5]`, `[3, 5]` and `[٣]` all appear in practice from small models.
_MARKER_RE = re.compile(r"\[\s*([0-9٠-٩]+(?:\s*[,،]\s*[0-9٠-٩]+)*)\s*\]")
#: How many sentences of a passage a single citation may highlight.
MAX_SPAN_SENTENCES = 3


@dataclass(slots=True)
class Marker:
    """One ``[n]`` occurrence in the answer text."""

    number: int
    start: int
    end: int


def _fold_digits(value: str) -> str:
    return "".join(str(ord(char) - 0x0660) if "٠" <= char <= "٩" else char for char in value)


def find_markers(text: str) -> list[Marker]:
    """Every citation marker in ``text``, in order of appearance."""
    markers: list[Marker] = []
    for match in _MARKER_RE.finditer(text):
        for part in re.split(r"[,،]", match.group(1)):
            folded = _fold_digits(part.strip())
            if folded.isdigit():
                markers.append(Marker(number=int(folded), start=match.start(), end=match.end()))
    return markers


def cited_numbers(text: str) -> list[int]:
    """The distinct passage numbers cited, in first-appearance order."""
    seen: dict[int, None] = {}
    for marker in find_markers(text):
        seen.setdefault(marker.number, None)
    return list(seen)


def claim_before(text: str, position: int) -> str:
    """The sentence that a marker at ``position`` is attached to.

    Markers come *after* the claim, so the relevant text is what precedes them back to
    the previous sentence boundary.
    """
    prefix = _MARKER_RE.sub(" ", text[:position])
    spans = split_sentences_with_spans(prefix)
    if not spans:
        return prefix.strip()
    start, end = spans[-1]
    return prefix[start:end].strip()


def resolve_span(chunk: Chunk, claim: str) -> tuple[str, int, int]:
    """Find the passage span that best supports ``claim``.

    Returns ``(quote, char_start, char_end)`` with offsets **into the source unit**, so
    the viewer can highlight without re-searching. Falls back to the whole chunk when
    nothing matches, which is honest: the citation is still correct at chunk
    granularity, just less precise.
    """
    sentences = split_sentences_with_spans(chunk.text)
    claim_tokens = set(analyze(claim))
    if not sentences or not claim_tokens:
        return chunk.text, chunk.char_start, chunk.char_end

    scores = [len(claim_tokens & set(analyze(chunk.text[start:end]))) for start, end in sentences]
    best_total = 0.0
    best_range = (0, 1)
    for begin in range(len(sentences)):
        running = 0
        for length in range(1, MAX_SPAN_SENTENCES + 1):
            end_index = begin + length
            if end_index > len(sentences):
                break
            running += scores[end_index - 1]
            # Normalising by length stops a three-sentence span from always winning
            # on raw overlap alone.
            density = running / (length**0.5)
            if density > best_total:
                best_total = density
                best_range = (begin, end_index)

    if best_total <= 0:
        return chunk.text, chunk.char_start, chunk.char_end

    local_start = sentences[best_range[0]][0]
    local_end = sentences[best_range[1] - 1][1]
    quote = chunk.text[local_start:local_end].strip()
    return quote, chunk.char_start + local_start, chunk.char_start + local_end


def build_citations(answer: str, passages: list[RetrievedChunk]) -> list[Citation]:
    """Resolve every marker in ``answer`` against the passages that were supplied.

    ``passages`` must be exactly the list returned by
    :func:`mishkat.generation.prompts.build_messages`, in the same order — the numbers
    in the answer are positions in that list.
    """
    citations: list[Citation] = []
    seen: set[int] = set()

    for marker in find_markers(answer):
        if marker.number in seen:
            continue
        if not 1 <= marker.number <= len(passages):
            log.warning("citation.out_of_range", marker=marker.number, supplied=len(passages))
            continue
        seen.add(marker.number)

        hit = passages[marker.number - 1]
        chunk = hit.chunk
        quote, start, end = resolve_span(chunk, claim_before(answer, marker.start))
        citations.append(
            Citation(
                marker=marker.number,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                source_path=chunk.source_path,
                title=chunk.title,
                source_kind=chunk.source_kind,
                locator=chunk.locator,
                quote=quote,
                char_start=start,
                char_end=end,
                score=hit.score,
            )
        )

    citations.sort(key=lambda citation: citation.marker)
    return citations


def strip_markers(text: str) -> str:
    """The answer with its markers removed — used when scoring answer text."""
    return re.sub(r"\s+", " ", _MARKER_RE.sub("", text)).strip()


def renumber_to_used(answer: str, citations: list[Citation]) -> tuple[str, list[Citation]]:
    """Renumber markers to 1..n over the citations actually present.

    A model that cites passages 2 and 5 leaves the reader wondering about 1, 3 and 4.
    Renumbering keeps the displayed markers contiguous while the citation objects keep
    pointing at the same chunks.
    """
    if not citations:
        return answer, citations

    mapping = {citation.marker: index for index, citation in enumerate(citations, start=1)}

    def replace(match: re.Match[str]) -> str:
        numbers = []
        for part in re.split(r"[,،]", match.group(1)):
            folded = _fold_digits(part.strip())
            if folded.isdigit() and int(folded) in mapping:
                numbers.append(mapping[int(folded)])
        return "".join(f"[{number}]" for number in numbers)

    renumbered = [
        citation.model_copy(update={"marker": mapping[citation.marker]}) for citation in citations
    ]
    return _MARKER_RE.sub(replace, answer), renumbered


#: Minimum share of a sentence's content words that must appear in a passage before the
#: sentence may be attributed to it. Set from measurement, not taste: at 0.30 unrelated
#: sentences start being attributed on shared function-adjacent words; at 0.50 genuine
#: paraphrases are rejected.
ATTRIBUTION_THRESHOLD = 0.40


def _answer_sentences(text: str) -> list[tuple[int, int]]:
    """Sentence spans of an answer, as ``(start, end)`` offsets.

    Shares the tokenizer's splitter, which requires whitespace after a terminator and
    so never cuts a decimal like ``0.001`` in half — a mistake that silently mangles
    every claim about a hyperparameter.
    """
    return split_sentences_with_spans(text) or [(0, len(text))]


def attribute_uncited(answer: str, passages: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
    """Recover citation markers for an answer the model left uncited.

    Small models — qwen2.5:7b measurably so, and more often in Arabic than in English —
    follow the citation format inconsistently. Throwing such an answer away costs both
    a correct answer and a false refusal, so instead each answer sentence is matched
    against the supplied passages and given a marker when the overlap clears
    :data:`ATTRIBUTION_THRESHOLD`.

    This is grounding *verification*, not invention: a marker is only added when the
    passage genuinely contains the sentence's content words, and the resulting
    citations are flagged ``derived=True`` so the evaluation can score them apart from
    markers the model wrote itself. A sentence that matches nothing stays uncited.
    """
    if not passages or not answer.strip():
        return answer, []

    passage_tokens = [set(analyze(hit.chunk.text)) for hit in passages]
    pieces: list[str] = []
    used: dict[int, str] = {}
    cursor = 0

    for start, end in _answer_sentences(answer):
        pieces.append(answer[cursor:start])
        sentence = answer[start:end]
        cursor = end

        tokens = set(analyze(sentence))
        if not tokens:
            pieces.append(sentence)
            continue

        overlaps = [len(tokens & candidate) / len(tokens) for candidate in passage_tokens]
        best = max(range(len(overlaps)), key=lambda index: overlaps[index])
        if overlaps[best] < ATTRIBUTION_THRESHOLD:
            pieces.append(sentence)
            continue

        number = best + 1
        used.setdefault(number, sentence.strip())
        trailing = len(sentence) - len(sentence.rstrip())
        pieces.append(f"{sentence.rstrip()} [{number}]{sentence[len(sentence) - trailing :]}")

    pieces.append(answer[cursor:])
    marked = "".join(pieces)

    citations: list[Citation] = []
    for number in sorted(used):
        hit = passages[number - 1]
        chunk = hit.chunk
        quote, span_start, span_end = resolve_span(chunk, used[number])
        citations.append(
            Citation(
                marker=number,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                source_path=chunk.source_path,
                title=chunk.title,
                source_kind=chunk.source_kind,
                locator=chunk.locator,
                quote=quote,
                char_start=span_start,
                char_end=span_end,
                score=hit.score,
                derived=True,
            )
        )
    return marked, citations
