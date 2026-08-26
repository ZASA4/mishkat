"""The LLM provider abstraction.

Mishkat's default is a 7B model running locally under Ollama, and that is the
configuration everything is tuned and evaluated against. The abstraction exists anyway,
for two concrete reasons: someone with a bigger machine should be able to point at a
local vLLM or LM Studio server without touching the prompt layer, and the answer-quality
evaluator should be swappable so its judgements can be sanity-checked against a
different model. It is not speculative generality — every implementation here is used.

Selection is by environment variable alone (``MISHKAT_LLM_PROVIDER``); no call site
ever names a provider.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from mishkat.config import Settings, get_settings


class LLMError(RuntimeError):
    """The provider could not produce a completion."""


class LLMUnavailableError(LLMError):
    """The backend is not reachable — Ollama not running, no API key, wrong URL."""


@dataclass(slots=True)
class Message:
    """One chat message."""

    role: str
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(slots=True)
class CompletionChunk:
    """One streamed fragment of a completion."""

    text: str
    done: bool = False


@dataclass(slots=True)
class Completion:
    """A finished completion and its accounting."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    generation_ms: float = 0.0
    model: str = ""
    finish_reason: str = "stop"
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def tokens_per_second(self) -> float:
        if self.generation_ms <= 0:
            return 0.0
        return self.completion_tokens / (self.generation_ms / 1000.0)


class LLMProvider(ABC):
    """A chat-completion backend."""

    #: Provider identifier, as used by ``MISHKAT_LLM_PROVIDER``.
    provider: str = "abstract"
    #: The concrete model this instance talks to.
    model: str = ""

    def __init__(self, settings: Settings | None = None) -> None:
        """Every provider is constructed from configuration and nothing else."""
        self._settings = settings or get_settings()

    @abstractmethod
    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Completion:
        """Generate a full completion."""

    @abstractmethod
    def stream(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[CompletionChunk]:
        """Generate a completion incrementally."""

    @abstractmethod
    async def health(self) -> tuple[bool, str]:
        """Return ``(reachable, detail)``. Never raises."""

    async def aclose(self) -> None:
        """Release any held resources. Providers without state need not override."""
        return
