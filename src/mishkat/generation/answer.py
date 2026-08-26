"""The answer pipeline: retrieve → prompt → generate → resolve citations.

Two entry points, one behaviour: :meth:`AnswerEngine.answer` waits for the whole
completion, :meth:`AnswerEngine.stream` emits it token by token and then the resolved
citations. They share every step, so what the UI streams is exactly what the eval
harness scores.

Refusal is handled in two places on purpose. If retrieval returns nothing above the
score floor, the engine refuses without calling the model at all — no tokens spent, no
opportunity to hallucinate. If it does call the model and the model chooses to refuse,
the refusal is detected by comparing against the exact sentence the prompt supplied.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from mishkat.arabic import normalize_for_index
from mishkat.config import Settings, get_settings
from mishkat.generation.citations import (
    attribute_uncited,
    build_citations,
    renumber_to_used,
    strip_markers,
)
from mishkat.generation.prompts import (
    DEFAULT_CONTEXT_TOKEN_BUDGET,
    build_messages,
    detect_question_language,
    refusal_text,
    retry_script_instruction,
)
from mishkat.llm.base import LLMError, LLMProvider, Message
from mishkat.llm.factory import build_llm
from mishkat.observability import Trace, get_logger, stage
from mishkat.retrieval.hybrid import HybridRetriever, RetrievalMode
from mishkat.schemas import Answer, AnswerUsage, Citation, Language, RetrievedChunk

log = get_logger(__name__)


@dataclass(slots=True)
class StreamEvent:
    """One event on the answer stream.

    ``kind`` is ``"sources"`` (the retrieved passages, sent before generation starts so
    the UI can render citation chips immediately), ``"token"``, ``"citations"``,
    ``"done"`` or ``"error"``.
    """

    kind: str
    text: str = ""
    citations: list[Citation] | None = None
    sources: list[RetrievedChunk] | None = None
    refused: bool = False
    usage: AnswerUsage | None = None
    trace_id: str | None = None
    detail: str = ""


def looks_like_refusal(text: str, language: Language) -> bool:
    """Whether ``text`` is the refusal sentence the prompt asked for.

    Compared after Arabic normalization so a stray diacritic or a smart quote cannot
    turn a refusal into an apparent answer — which would corrupt the refusal-accuracy
    metric in exactly the direction that flatters the system.
    """
    expected = normalize_for_index(refusal_text(language))
    candidate = normalize_for_index(strip_markers(text))
    if not candidate:
        return False
    return expected in candidate or candidate in expected


class AnswerEngine:
    """Produces grounded answers with resolved citations."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        retriever: HybridRetriever | None = None,
        llm: LLMProvider | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._retriever = retriever
        self._llm = llm

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self._retriever = HybridRetriever(self._settings)
        return self._retriever

    @property
    def llm(self) -> LLMProvider:
        if self._llm is None:
            self._llm = build_llm(self._settings)
        return self._llm

    # ------------------------------------------------------------------ retrieval

    def _retrieve(
        self,
        question: str,
        *,
        top_k: int | None,
        mode: RetrievalMode,
        language: str | None,
        doc_ids: list[str] | None,
        trace: Trace | None,
    ) -> list[RetrievedChunk]:
        hits = self.retriever.search(
            question,
            top_k=top_k or self._settings.retrieval_top_k,
            mode=mode,
            language=language,
            doc_ids=doc_ids,
            trace=trace,
        )
        floor = self._settings.min_context_score
        # The floor only applies where the score is a similarity. RRF scores live on a
        # ~1/60 scale and reranker scores are logits, so applying a 0.05 floor to them
        # would silently discard everything.
        if mode is RetrievalMode.DENSE:
            hits = [hit for hit in hits if (hit.scores.dense or 0.0) >= floor]
        return hits

    # -------------------------------------------------------------------- answers

    async def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        language: str | None = None,
        doc_ids: list[str] | None = None,
        trace: Trace | None = None,
    ) -> Answer:
        """Answer ``question``, or refuse."""
        answer_language = detect_question_language(question)
        hits = self._retrieve(
            question, top_k=top_k, mode=mode, language=language, doc_ids=doc_ids, trace=trace
        )

        if not hits:
            return self._refusal(question, answer_language, trace)

        messages, passages = build_messages(
            question, hits, language=answer_language, token_budget=DEFAULT_CONTEXT_TOKEN_BUDGET
        )

        with stage(trace, "generate", model=self.llm.model) as meta:
            try:
                completion = await self.llm.complete(messages)
                if has_script_contamination(completion.text):
                    # One deterministic retry, not a loop: if the corrective
                    # instruction does not work the first time it will not work the
                    # fifth, and a retry loop would turn a cosmetic defect into an
                    # unbounded latency bug.
                    log.warning(
                        "generate.script_contamination_retry",
                        ratio=round(foreign_script_ratio(completion.text), 3),
                    )
                    retry = [
                        *messages[:-1],
                        Message(
                            role="user",
                            content=messages[-1].content
                            + retry_script_instruction(answer_language),
                        ),
                    ]
                    retried = await self.llm.complete(retry)
                    if foreign_script_ratio(retried.text) < foreign_script_ratio(completion.text):
                        completion = retried
                    meta["script_retry"] = True
            except LLMError as exc:
                log.exception("generate.failed", error=str(exc))
                raise
            meta["completion_tokens"] = completion.completion_tokens
            meta["tokens_per_second"] = round(completion.tokens_per_second, 1)

        with stage(trace, "citations") as meta:
            text, citations, refused = self._finalise(completion.text, passages, answer_language)
            meta["citations"] = len(citations)
            meta["refused"] = refused

        return Answer(
            question=question,
            text=text,
            citations=citations,
            refused=refused,
            language=answer_language,
            trace_id=trace.trace_id if trace else None,
            retrieved=hits,
            usage=AnswerUsage(
                prompt_tokens=completion.prompt_tokens,
                completion_tokens=completion.completion_tokens,
                generation_ms=completion.generation_ms,
            ),
        )

    async def stream(
        self,
        question: str,
        *,
        top_k: int | None = None,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        language: str | None = None,
        doc_ids: list[str] | None = None,
        trace: Trace | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Answer ``question`` incrementally."""
        trace_id = trace.trace_id if trace else None
        answer_language = detect_question_language(question)
        hits = self._retrieve(
            question, top_k=top_k, mode=mode, language=language, doc_ids=doc_ids, trace=trace
        )

        if not hits:
            refusal = self._refusal(question, answer_language, trace)
            yield StreamEvent(kind="sources", sources=[], trace_id=trace_id)
            yield StreamEvent(kind="token", text=refusal.text, trace_id=trace_id)
            yield StreamEvent(
                kind="done", refused=True, citations=[], usage=refusal.usage, trace_id=trace_id
            )
            return

        messages, passages = build_messages(
            question, hits, language=answer_language, token_budget=DEFAULT_CONTEXT_TOKEN_BUDGET
        )
        yield StreamEvent(kind="sources", sources=passages, trace_id=trace_id)

        started = time.perf_counter()
        collected: list[str] = []
        try:
            async for piece in self.llm.stream(messages):
                if piece.text:
                    collected.append(piece.text)
                    yield StreamEvent(kind="token", text=piece.text, trace_id=trace_id)
                if piece.done:
                    break
        except LLMError as exc:
            log.exception("stream.failed", error=str(exc))
            yield StreamEvent(kind="error", detail=str(exc), trace_id=trace_id)
            return

        generation_ms = (time.perf_counter() - started) * 1000.0
        raw = "".join(collected)
        text, citations, refused = self._finalise(raw, passages, answer_language)

        # The stream delivered raw text with the model's own numbering; renumbering can
        # change it, so the final text is re-sent for the UI to swap in.
        if text != raw:
            yield StreamEvent(kind="token", text="", trace_id=trace_id)
        yield StreamEvent(kind="citations", citations=citations, text=text, trace_id=trace_id)
        yield StreamEvent(
            kind="done",
            text=text,
            citations=citations,
            refused=refused,
            trace_id=trace_id,
            usage=AnswerUsage(
                completion_tokens=len(raw.split()),
                generation_ms=generation_ms,
            ),
        )

    # ------------------------------------------------------------------ internals

    def _finalise(
        self, raw: str, passages: list[RetrievedChunk], language: Language
    ) -> tuple[str, list[Citation], bool]:
        """Resolve citations, renumber them, and decide whether this was a refusal."""
        cleaned = raw.strip()
        if looks_like_refusal(cleaned, language):
            return refusal_text(language), [], True
        citations = build_citations(cleaned, passages)

        if not citations:
            # The model produced prose but no markers — common for qwen2.5:7b in
            # Arabic. Recover markers by matching each sentence against the supplied
            # passages before considering the answer ungrounded.
            cleaned, citations = attribute_uncited(cleaned, passages)
            log.info("generate.attributed_uncited_answer", recovered=len(citations))

        if not citations:
            # Nothing in the answer is supported by the retrieved context. Presenting
            # it as fact is precisely the failure mode this product exists to avoid.
            log.warning("generate.ungrounded_answer", length=len(cleaned))
            return refusal_text(language), [], True

        text, renumbered = renumber_to_used(cleaned, citations)
        return text, renumbered, False

    def _refusal(self, question: str, language: Language, trace: Trace | None) -> Answer:
        log.info("generate.refused_no_context", question=question[:120])
        return Answer(
            question=question,
            text=refusal_text(language),
            citations=[],
            refused=True,
            language=language,
            trace_id=trace.trace_id if trace else None,
            retrieved=[],
        )

    async def aclose(self) -> None:
        if self._llm is not None:
            await self._llm.aclose()


#: Script blocks that must never appear in a Mishkat answer. A quantised 7B model
#: answering in Arabic occasionally emits a run of CJK or Cyrillic mid-sentence; the
#: content is usually a correct translation of what it meant to say, which makes the
#: failure invisible to any check that only looks at length or citations.
_FOREIGN_SCRIPT_RANGES: tuple[tuple[int, int], ...] = (
    (0x0400, 0x04FF),  # Cyrillic
    (0x0900, 0x097F),  # Devanagari
    (0x3040, 0x30FF),  # Hiragana + Katakana
    (0x3400, 0x4DBF),  # CJK Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xAC00, 0xD7AF),  # Hangul
)

#: Share of characters from a foreign script above which an answer is retried once.
FOREIGN_SCRIPT_TOLERANCE = 0.01


def foreign_script_ratio(text: str) -> float:
    """Fraction of ``text`` written in a script Mishkat never answers in."""
    if not text:
        return 0.0
    foreign = sum(
        1
        for char in text
        if any(start <= ord(char) <= end for start, end in _FOREIGN_SCRIPT_RANGES)
    )
    return foreign / len(text)


def has_script_contamination(text: str) -> bool:
    """Whether an answer needs the corrective retry."""
    return foreign_script_ratio(text) > FOREIGN_SCRIPT_TOLERANCE
