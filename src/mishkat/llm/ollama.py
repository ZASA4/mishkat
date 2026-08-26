"""The Ollama provider — Mishkat's default, and the one everything is evaluated on."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from mishkat.config import Settings, get_settings
from mishkat.llm.base import (
    Completion,
    CompletionChunk,
    LLMError,
    LLMProvider,
    LLMUnavailableError,
    Message,
)
from mishkat.observability import get_logger

log = get_logger(__name__)


class OllamaProvider(LLMProvider):
    """Talks to a local Ollama server over its native chat API."""

    provider = "ollama"

    def __init__(self, settings: Settings | None = None) -> None:
        config = settings or get_settings()
        super().__init__(config)
        self.model = config.ollama_model
        self._base_url = config.ollama_base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(config.llm_timeout_seconds, connect=10.0),
        )

    def _payload(
        self,
        messages: list[Message],
        temperature: float | None,
        max_tokens: int | None,
        stream: bool,
    ) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [message.as_dict() for message in messages],
            "stream": stream,
            "options": {
                "temperature": (
                    self._settings.llm_temperature if temperature is None else temperature
                ),
                "num_predict": self._settings.llm_max_tokens if max_tokens is None else max_tokens,
                # Nucleus sampling with a low temperature. Measured on
                # qwen2.5:7b-instruct-q4_K_M, leaving top_p at its 0.9 default while
                # dropping temperature is what keeps the tail of stray CJK and Cyrillic
                # tokens out of Arabic answers.
                "top_p": 0.9,
                "repeat_penalty": 1.05,
            },
        }

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Completion:
        started = time.perf_counter()
        try:
            response = await self._client.post(
                "/api/chat", json=self._payload(messages, temperature, max_tokens, stream=False)
            )
            response.raise_for_status()
            body = response.json()
        except httpx.ConnectError as exc:
            raise LLMUnavailableError(
                f"could not reach Ollama at {self._base_url}. Is it running? "
                f"Try `ollama serve`, then `ollama pull {self.model}`."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"Ollama returned {exc.response.status_code}: {exc.response.text[:300]}"
            ) from exc
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        text = str(body.get("message", {}).get("content", ""))
        completion = Completion(
            text=text,
            prompt_tokens=int(body.get("prompt_eval_count", 0)),
            completion_tokens=int(body.get("eval_count", 0)),
            generation_ms=elapsed_ms,
            model=self.model,
            finish_reason=str(body.get("done_reason", "stop")),
        )
        log.info(
            "llm.complete",
            provider=self.provider,
            model=self.model,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            tokens_per_second=round(completion.tokens_per_second, 1),
            ms=round(elapsed_ms),
        )
        return completion

    async def stream(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[CompletionChunk]:
        payload = self._payload(messages, temperature, max_tokens, stream=True)
        try:
            async with self._client.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        log.warning("llm.stream.bad_json", line=line[:200])
                        continue
                    piece = str(event.get("message", {}).get("content", ""))
                    if piece:
                        yield CompletionChunk(text=piece)
                    if event.get("done"):
                        yield CompletionChunk(text="", done=True)
                        return
        except httpx.ConnectError as exc:
            raise LLMUnavailableError(
                f"could not reach Ollama at {self._base_url}. Is it running?"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"Ollama returned {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama stream failed: {exc}") from exc

    async def health(self) -> tuple[bool, str]:
        try:
            response = await self._client.get("/api/tags", timeout=5.0)
            response.raise_for_status()
            names = {model.get("name", "") for model in response.json().get("models", [])}
        except httpx.HTTPError as exc:
            return False, f"Ollama unreachable at {self._base_url}: {exc}"
        if self.model not in names:
            return (
                False,
                f"Ollama is up but {self.model!r} is not pulled. Run: ollama pull {self.model}",
            )
        return True, f"Ollama at {self._base_url}, model {self.model}"

    async def aclose(self) -> None:
        await self._client.aclose()
