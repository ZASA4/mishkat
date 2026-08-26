"""Anthropic provider.

Included so a user who *does* have a key can point Mishkat at a frontier model — most
usefully as the answer-quality judge in the eval harness, where a stronger grader is
worth having. It is never the default and never required: with no key configured the
factory refuses to build it and says so, rather than failing at the first request.
"""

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

ANTHROPIC_VERSION = "2023-06-01"


class AnthropicProvider(LLMProvider):
    """Anthropic Messages API."""

    provider = "anthropic"

    def __init__(self, settings: Settings | None = None) -> None:
        config = settings or get_settings()
        if not config.anthropic_api_key:
            raise LLMUnavailableError(
                "MISHKAT_ANTHROPIC_API_KEY is not set. Mishkat's default provider is "
                "Ollama and needs no key; set MISHKAT_LLM_PROVIDER=ollama to use it."
            )
        super().__init__(config)
        self.model = config.anthropic_model
        self._client = httpx.AsyncClient(
            base_url=config.anthropic_base_url.rstrip("/"),
            headers={
                "x-api-key": config.anthropic_api_key,
                "anthropic-version": ANTHROPIC_VERSION,
                "content-type": "application/json",
            },
            timeout=httpx.Timeout(config.llm_timeout_seconds, connect=10.0),
        )

    @staticmethod
    def _split_system(messages: list[Message]) -> tuple[str, list[dict[str, str]]]:
        """Anthropic takes the system prompt as a top-level field, not a message."""
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        turns = [m.as_dict() for m in messages if m.role != "system"]
        return system, turns

    def _payload(
        self,
        messages: list[Message],
        temperature: float | None,
        max_tokens: int | None,
        stream: bool,
    ) -> dict[str, Any]:
        system, turns = self._split_system(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": turns,
            "max_tokens": self._settings.llm_max_tokens if max_tokens is None else max_tokens,
            "temperature": (self._settings.llm_temperature if temperature is None else temperature),
            "stream": stream,
        }
        if system:
            payload["system"] = system
        return payload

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
                "/v1/messages", json=self._payload(messages, temperature, max_tokens, stream=False)
            )
            response.raise_for_status()
            body = response.json()
        except httpx.ConnectError as exc:
            raise LLMUnavailableError(f"could not reach the Anthropic API: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"Anthropic returned {exc.response.status_code}: {exc.response.text[:300]}"
            ) from exc
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise LLMError(f"Anthropic request failed: {exc}") from exc

        text = "".join(
            block.get("text", "")
            for block in body.get("content", [])
            if block.get("type") == "text"
        )
        usage = body.get("usage") or {}
        return Completion(
            text=text,
            prompt_tokens=int(usage.get("input_tokens", 0)),
            completion_tokens=int(usage.get("output_tokens", 0)),
            generation_ms=(time.perf_counter() - started) * 1000.0,
            model=str(body.get("model", self.model)),
            finish_reason=str(body.get("stop_reason") or "stop"),
        )

    async def stream(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[CompletionChunk]:
        payload = self._payload(messages, temperature, max_tokens, stream=True)
        try:
            async with self._client.stream("POST", "/v1/messages", json=payload) as response:
                response.raise_for_status()
                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    try:
                        event = json.loads(line.removeprefix("data:").strip())
                    except json.JSONDecodeError:
                        log.warning("llm.stream.bad_json", line=line[:200])
                        continue
                    event_type = event.get("type")
                    if event_type == "content_block_delta":
                        piece = str(event.get("delta", {}).get("text") or "")
                        if piece:
                            yield CompletionChunk(text=piece)
                    elif event_type == "message_stop":
                        yield CompletionChunk(text="", done=True)
                        return
                yield CompletionChunk(text="", done=True)
        except httpx.ConnectError as exc:
            raise LLMUnavailableError(f"could not reach the Anthropic API: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"Anthropic returned {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Anthropic stream failed: {exc}") from exc

    async def health(self) -> tuple[bool, str]:
        try:
            response = await self._client.post(
                "/v1/messages",
                json={
                    "model": self.model,
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                timeout=10.0,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            return False, f"Anthropic API unreachable: {exc}"
        return True, f"Anthropic API, model {self.model}"

    async def aclose(self) -> None:
        await self._client.aclose()
