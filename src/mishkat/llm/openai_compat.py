"""OpenAI-compatible provider — LM Studio, vLLM, llama.cpp server, or OpenAI itself.

The `/v1/chat/completions` shape is the closest thing local inference has to a standard,
so one implementation covers every serious local server as well as the hosted API. It is
selected with ``MISHKAT_LLM_PROVIDER=openai`` and configured entirely by base URL, so
pointing Mishkat at a bigger model on the same machine needs no code change.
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

_STREAM_DONE = "[DONE]"


class OpenAICompatibleProvider(LLMProvider):
    """Any server speaking the OpenAI chat-completions API."""

    provider = "openai"

    def __init__(self, settings: Settings | None = None) -> None:
        config = settings or get_settings()
        super().__init__(config)
        self.model = config.openai_model
        self._base_url = config.openai_base_url.rstrip("/")
        headers = {"Content-Type": "application/json"}
        if config.openai_api_key:
            headers["Authorization"] = f"Bearer {config.openai_api_key}"
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers=headers,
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
            "temperature": (self._settings.llm_temperature if temperature is None else temperature),
            "max_tokens": self._settings.llm_max_tokens if max_tokens is None else max_tokens,
            "stream": stream,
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
                "/chat/completions",
                json=self._payload(messages, temperature, max_tokens, stream=False),
            )
            response.raise_for_status()
            body = response.json()
        except httpx.ConnectError as exc:
            raise LLMUnavailableError(
                f"could not reach an OpenAI-compatible server at {self._base_url}"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"server returned {exc.response.status_code}: {exc.response.text[:300]}"
            ) from exc
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise LLMError(f"request failed: {exc}") from exc

        choices = body.get("choices") or []
        if not choices:
            raise LLMError("the server returned no choices")
        usage = body.get("usage") or {}
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return Completion(
            text=str(choices[0].get("message", {}).get("content", "")),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            generation_ms=elapsed_ms,
            model=str(body.get("model", self.model)),
            finish_reason=str(choices[0].get("finish_reason", "stop")),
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
            async with self._client.stream("POST", "/chat/completions", json=payload) as response:
                response.raise_for_status()
                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line.removeprefix("data:").strip()
                    if data == _STREAM_DONE:
                        yield CompletionChunk(text="", done=True)
                        return
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        log.warning("llm.stream.bad_json", line=data[:200])
                        continue
                    for choice in event.get("choices") or []:
                        piece = str(choice.get("delta", {}).get("content") or "")
                        if piece:
                            yield CompletionChunk(text=piece)
                yield CompletionChunk(text="", done=True)
        except httpx.ConnectError as exc:
            raise LLMUnavailableError(
                f"could not reach an OpenAI-compatible server at {self._base_url}"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"server returned {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"stream failed: {exc}") from exc

    async def health(self) -> tuple[bool, str]:
        try:
            response = await self._client.get("/models", timeout=5.0)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            return False, f"unreachable at {self._base_url}: {exc}"
        return True, f"OpenAI-compatible server at {self._base_url}, model {self.model}"

    async def aclose(self) -> None:
        await self._client.aclose()
