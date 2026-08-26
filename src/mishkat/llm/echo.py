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

import json
import re
import time
from collections.abc import AsyncIterator
from typing import Any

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
#: The study generators send a single unnumbered passage under a `PASSAGE (...)` header.
_BARE_PASSAGE_RE = re.compile(
    r"^(?:PASSAGE|PASSAGES|المقطع|المقاطع)[^\n]*\n(.+)\Z", re.MULTILINE | re.DOTALL
)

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
    def _passages_from_text(text: str) -> list[tuple[int, str]]:
        """Numbered passages in a single prompt string.

        The study generators send one passage without a numbered header, so an
        unnumbered prompt falls back to treating its ``PASSAGE (...)`` body as passage 1.
        """
        found = [
            (int(number), body.strip())
            for number, body in _PASSAGE_RE.findall(text)
            if body.strip()
        ]
        if found:
            return found
        match = _BARE_PASSAGE_RE.search(text)
        return [(1, match.group(1).strip())] if match else []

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

    # --------------------------------------------------------------- JSON schemas
    #
    # Three call sites ask this provider for JSON rather than prose — flashcards,
    # quizzes and mind maps. Each gets a real extractive response built from the
    # passages in the prompt, so CI exercises the whole generate → validate → render
    # path instead of skipping it.

    @staticmethod
    def _sentences_from(passages: list[tuple[int, str]]) -> list[tuple[int, str]]:
        """Every usable sentence of every passage, paired with its passage number."""
        pairs: list[tuple[int, str]] = []
        for number, body in passages:
            lines = [line for line in body.splitlines() if line.strip()]
            text = " ".join(lines[1:]) if len(lines) > 1 else body
            for sentence in split_sentences(text):
                cleaned = sentence.strip()
                if len(cleaned.split()) >= 4:
                    pairs.append((number, cleaned))
        return pairs

    def _flashcards_json(self, passages: list[tuple[int, str]], count: int) -> str:
        cards = [
            {"front": f"What does the material say about: {sentence.split()[0]}?", "back": sentence}
            for _, sentence in self._sentences_from(passages)[:count]
        ]
        return json.dumps(cards, ensure_ascii=False)

    def _quiz_json(self, passages: list[tuple[int, str]], count: int) -> str:
        sentences = self._sentences_from(passages)
        questions: list[dict[str, Any]] = []
        for index, (_, sentence) in enumerate(sentences[:count]):
            words = [word for word in sentence.split() if len(word) > 3]
            if len(words) < 4:
                continue
            if index % 2 == 0:
                questions.append(
                    {
                        "kind": "mcq",
                        "prompt": f"Which statement appears in the material ({index + 1})?",
                        "options": [
                            sentence,
                            f"{words[0]} is never mentioned in the material.",
                            f"The material contradicts {words[1]}.",
                            f"{words[2]} applies only to unrelated topics.",
                        ],
                        "correct_index": 0,
                        "explanation": "Taken verbatim from the passage.",
                    }
                )
            else:
                questions.append(
                    {
                        "kind": "short",
                        "prompt": f"State what the material says about {words[0]}.",
                        "reference_answer": sentence,
                        "keywords": words[:4],
                        "explanation": "Taken verbatim from the passage.",
                    }
                )
        return json.dumps(questions, ensure_ascii=False)

    def _mindmap_json(self, passages: list[tuple[int, str]]) -> str:
        branches: list[dict[str, Any]] = []
        for number, body in passages[:4]:
            lines = [line for line in body.splitlines() if line.strip()]
            title = lines[0] if lines else f"Passage {number}"
            leaves = [sentence for _, sentence in self._sentences_from([(number, body)])][:3]
            if leaves:
                branches.append({"branch": title[:60], "leaves": leaves})
        return json.dumps(branches, ensure_ascii=False)

    @staticmethod
    def _requested_count(prompt: str, default: int) -> int:
        match = re.search(r"(?:Write|اكتب)\s+(\d+)", prompt)
        return int(match.group(1)) if match else default

    def _structured(self, prompt: str, passages: list[tuple[int, str]]) -> str | None:
        """Answer a JSON-shaped request, or None if this is an ordinary question."""
        if not passages:
            return None
        if '"branch"' in prompt:
            return self._mindmap_json(passages)
        if '"front"' in prompt:
            return self._flashcards_json(passages, self._requested_count(prompt, 3))
        if '"correct_index"' in prompt or '"reference_answer"' in prompt:
            return self._quiz_json(passages, 6)
        return None

    def _answer(self, messages: list[Message]) -> str:
        prompt = messages[-1].content if messages else ""
        structured = self._structured(prompt, self._passages_from_text(prompt))
        if structured is not None:
            return structured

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
