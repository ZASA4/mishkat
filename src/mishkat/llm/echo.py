"""A deterministic, offline provider used by the test suite and CI.

This is the LLM counterpart of the hashing embedder: not a mock of Mishkat's own logic,
but a real — if crude — implementation standing in for an external service. It parses
the numbered passages out of the prompt, picks the one with the highest token overlap
with the question, and answers with that passage's leading sentences plus the matching
``[n]`` citation marker. When no passage overlaps the question it emits the refusal
sentence, in the question's language.

That behaviour is enough to exercise the parts that actually break: citation parsing,
span resolution, refusal detection, SSE framing and the eval harness end to end — all
on a CI runner with no model and no network.
"""

from __future__ import annotations

import re
import time
from collections.abc import AsyncIterator

from mishkat.arabic import analyze, is_rtl
from mishkat.config import Settings, get_settings
from mishkat.llm.base import Completion, CompletionChunk, LLMProvider, Message
from mishkat.tokenization import split_sentences

#: Matches the numbered passage blocks produced by `generation.prompts`. The lookahead
#: must stop at the QUESTION line as well as at the next passage: without that, the last
#: passage swallows the question itself and is then guaranteed to "overlap" it.
_PASSAGE_RE = re.compile(
    r"^\[(\d+)\]\s*(.*?)(?=^\[\d+\]|^QUESTION\s*:|^السؤال\s*:|\Z)",
    re.MULTILINE | re.DOTALL,
)
_QUESTION_RE = re.compile(r"(?:QUESTION|السؤال)\s*:\s*(.+?)\s*$", re.IGNORECASE | re.DOTALL)

REFUSAL_EN = (
    "The provided course material does not contain enough information to answer this question."
)
REFUSAL_AR = "لا تحتوي المواد الدراسية المتاحة على معلومات كافية للإجابة عن هذا السؤال."

#: Minimum token overlap before the stand-in considers a passage responsive.
MIN_OVERLAP = 1


class EchoProvider(LLMProvider):
    """Extractive stand-in for a real LLM. Deterministic, offline, no weights."""

    provider = "echo-test"

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(settings or get_settings())
        self.model = "echo-test"
        self._max_sentences = 2

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _question(messages: list[Message]) -> str:
        for message in reversed(messages):
            if message.role != "user":
                continue
            match = _QUESTION_RE.search(message.content)
            if match:
                return match.group(1).strip()
            return message.content.strip()
        return ""

    @staticmethod
    def _passages(messages: list[Message]) -> list[tuple[int, str]]:
        for message in reversed(messages):
            if message.role != "user":
                continue
            found = [
                (int(number), body.strip())
                for number, body in _PASSAGE_RE.findall(message.content)
                if body.strip()
            ]
            if found:
                return found
        return []

    def _answer(self, messages: list[Message]) -> str:
        question = self._question(messages)
        passages = self._passages(messages)
        refusal = REFUSAL_AR if is_rtl(question) else REFUSAL_EN
        if not passages:
            return refusal

        question_tokens = set(analyze(question))
        scored = [
            (len(question_tokens & set(analyze(body))), number, body) for number, body in passages
        ]
        overlap, number, body = max(scored, key=lambda item: (item[0], -item[1]))
        if overlap < MIN_OVERLAP:
            return refusal

        # Drop the "Source — p. 3" header line the prompt puts above each passage.
        lines = [line for line in body.splitlines() if line.strip()]
        text = " ".join(lines[1:]) if len(lines) > 1 else body
        sentences = split_sentences(text)[: self._max_sentences]
        return f"{' '.join(sentences).strip()} [{number}]"

    # ------------------------------------------------------------------- protocol

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Completion:
        del temperature, max_tokens
        started = time.perf_counter()
        text = self._answer(messages)
        return Completion(
            text=text,
            prompt_tokens=sum(len(message.content.split()) for message in messages),
            completion_tokens=len(text.split()),
            generation_ms=max((time.perf_counter() - started) * 1000.0, 0.001),
            model=self.model,
        )

    async def stream(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[CompletionChunk]:
        del temperature, max_tokens
        text = self._answer(messages)
        for word in text.split(" "):
            yield CompletionChunk(text=word + " ")
        yield CompletionChunk(text="", done=True)

    async def health(self) -> tuple[bool, str]:
        return True, "echo-test provider (deterministic, offline)"
