"""LLM providers: wire formats, streaming, error mapping and selection.

The HTTP providers are tested against `httpx.MockTransport` rather than a live server,
so the tests cover the parts that actually differ between backends — payload shape,
delta parsing, how a connection error is reported — without needing any of them running.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from mishkat.config import Settings
from mishkat.llm.anthropic import AnthropicProvider
from mishkat.llm.base import Completion, LLMError, LLMUnavailableError, Message
from mishkat.llm.echo import REFUSAL_AR, REFUSAL_EN, EchoProvider
from mishkat.llm.factory import available_providers, build_llm
from mishkat.llm.ollama import OllamaProvider
from mishkat.llm.openai_compat import OpenAICompatibleProvider


def mock_client(handler: Any, base_url: str = "http://mock") -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=base_url)


def sse_stream(lines: list[str]) -> bytes:
    return "".join(f"{line}\n" for line in lines).encode()


# ------------------------------------------------------------------------ Ollama


async def test_ollama_complete_parses_the_native_shape() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "message": {"content": "Adam defaults to 0.001. [1]"},
                "prompt_eval_count": 120,
                "eval_count": 8,
                "done_reason": "stop",
            },
        )

    provider = OllamaProvider(Settings(_env_file=None))
    provider._client = mock_client(handler)
    result = await provider.complete([Message("user", "learning rate?")])

    assert result.text == "Adam defaults to 0.001. [1]"
    assert result.prompt_tokens == 120
    assert result.completion_tokens == 8
    assert result.tokens_per_second > 0
    assert captured["stream"] is False
    assert captured["options"]["temperature"] == pytest.approx(0.1)
    await provider.aclose()


async def test_ollama_streams_ndjson_deltas() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = sse_stream(
            [
                json.dumps({"message": {"content": "Adam "}}),
                json.dumps({"message": {"content": "defaults "}}),
                json.dumps({"message": {"content": "to 0.001."}}),
                json.dumps({"message": {"content": ""}, "done": True}),
            ]
        )
        return httpx.Response(200, content=body)

    provider = OllamaProvider(Settings(_env_file=None))
    provider._client = mock_client(handler)
    pieces = [chunk.text async for chunk in provider.stream([Message("user", "q")])]
    assert "".join(pieces) == "Adam defaults to 0.001."
    await provider.aclose()


async def test_ollama_skips_malformed_stream_lines() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = sse_stream(
            [
                json.dumps({"message": {"content": "good "}}),
                "{not json at all",
                json.dumps({"message": {"content": "again"}, "done": True}),
            ]
        )
        return httpx.Response(200, content=body)

    provider = OllamaProvider(Settings(_env_file=None))
    provider._client = mock_client(handler)
    assert "".join([c.text async for c in provider.stream([Message("user", "q")])]) == "good again"
    await provider.aclose()


async def test_ollama_connect_error_explains_how_to_fix_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    provider = OllamaProvider(Settings(_env_file=None))
    provider._client = mock_client(handler)
    with pytest.raises(LLMUnavailableError, match="ollama serve"):
        await provider.complete([Message("user", "q")])
    await provider.aclose()


async def test_ollama_http_error_surfaces_the_status() -> None:
    provider = OllamaProvider(Settings(_env_file=None))
    provider._client = mock_client(lambda request: httpx.Response(500, text="boom"))
    with pytest.raises(LLMError, match="500"):
        await provider.complete([Message("user", "q")])
    await provider.aclose()


async def test_ollama_health_detects_a_missing_model() -> None:
    provider = OllamaProvider(Settings(_env_file=None, ollama_model="not-pulled:7b"))
    provider._client = mock_client(
        lambda request: httpx.Response(200, json={"models": [{"name": "other:7b"}]})
    )
    ready, detail = await provider.health()
    assert ready is False
    assert "ollama pull not-pulled:7b" in detail
    await provider.aclose()


async def test_ollama_health_ok() -> None:
    provider = OllamaProvider(Settings(_env_file=None, ollama_model="m:7b"))
    provider._client = mock_client(
        lambda request: httpx.Response(200, json={"models": [{"name": "m:7b"}]})
    )
    ready, _ = await provider.health()
    assert ready is True
    await provider.aclose()


# --------------------------------------------------------------- OpenAI-compatible


async def test_openai_compatible_complete() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "local-model",
                "choices": [
                    {"message": {"content": "grounded answer [2]"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 5},
            },
        )

    provider = OpenAICompatibleProvider(Settings(_env_file=None))
    provider._client = mock_client(handler)
    result = await provider.complete([Message("user", "q")])
    assert result.text == "grounded answer [2]"
    assert result.model == "local-model"
    assert result.prompt_tokens == 40
    await provider.aclose()


async def test_openai_compatible_streams_sse_deltas() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = sse_stream(
            [
                'data: {"choices":[{"delta":{"content":"Hello "}}]}',
                "",
                'data: {"choices":[{"delta":{"content":"world"}}]}',
                "",
                "data: [DONE]",
                "",
            ]
        )
        return httpx.Response(200, content=body)

    provider = OpenAICompatibleProvider(Settings(_env_file=None))
    provider._client = mock_client(handler)
    assert "".join([c.text async for c in provider.stream([Message("user", "q")])]) == "Hello world"
    await provider.aclose()


async def test_openai_compatible_rejects_an_empty_choice_list() -> None:
    provider = OpenAICompatibleProvider(Settings(_env_file=None))
    provider._client = mock_client(lambda request: httpx.Response(200, json={"choices": []}))
    with pytest.raises(LLMError, match="no choices"):
        await provider.complete([Message("user", "q")])
    await provider.aclose()


async def test_openai_compatible_sends_the_api_key_when_configured() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})

    provider = OpenAICompatibleProvider(Settings(_env_file=None, openai_api_key="sk-test"))
    provider._client = mock_client(handler)
    provider._client.headers["Authorization"] = "Bearer sk-test"
    await provider.complete([Message("user", "q")])
    assert seen.get("authorization") == "Bearer sk-test"
    await provider.aclose()


# --------------------------------------------------------------------- Anthropic


def test_anthropic_refuses_to_build_without_a_key() -> None:
    with pytest.raises(LLMUnavailableError, match="ANTHROPIC_API_KEY"):
        AnthropicProvider(Settings(_env_file=None, anthropic_api_key=""))


async def test_anthropic_lifts_system_out_of_the_message_list() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "answer [1]"}],
                "usage": {"input_tokens": 10, "output_tokens": 3},
                "stop_reason": "end_turn",
                "model": "claude-test",
            },
        )

    provider = AnthropicProvider(Settings(_env_file=None, anthropic_api_key="sk-ant-test"))
    provider._client = mock_client(handler)
    result = await provider.complete([Message("system", "be grounded"), Message("user", "q")])

    assert captured["system"] == "be grounded"
    assert [m["role"] for m in captured["messages"]] == ["user"]
    assert result.text == "answer [1]"
    assert result.completion_tokens == 3
    await provider.aclose()


async def test_anthropic_streams_content_block_deltas() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = sse_stream(
            [
                'data: {"type":"content_block_delta","delta":{"text":"Hi "}}',
                "",
                'data: {"type":"content_block_delta","delta":{"text":"there"}}',
                "",
                'data: {"type":"message_stop"}',
                "",
            ]
        )
        return httpx.Response(200, content=body)

    provider = AnthropicProvider(Settings(_env_file=None, anthropic_api_key="sk-ant-test"))
    provider._client = mock_client(handler)
    assert "".join([c.text async for c in provider.stream([Message("user", "q")])]) == "Hi there"
    await provider.aclose()


# -------------------------------------------------------------------- echo-test


def build_prompt(question: str, passages: list[str]) -> list[Message]:
    body = "\n\n".join(
        f"[{index}] Source — p. {index}\n{text}" for index, text in enumerate(passages, start=1)
    )
    return [
        Message("system", "grounded"),
        Message("user", f"CONTEXT PASSAGES\n{body}\n\nQUESTION: {question}"),
    ]


async def test_echo_answers_from_the_best_matching_passage() -> None:
    provider = EchoProvider(Settings(_env_file=None))
    result = await provider.complete(
        build_prompt(
            "what is the learning rate in Adam",
            ["Attention uses softmax scaling.", "Adam uses a default learning rate of 0.001."],
        )
    )
    assert "0.001" in result.text
    assert result.text.rstrip().endswith("[2]")


async def test_echo_refuses_in_the_question_language() -> None:
    provider = EchoProvider(Settings(_env_file=None))
    english = await provider.complete(build_prompt("what is the boiling point of xenon", []))
    arabic = await provider.complete(build_prompt("ما درجة غليان الزينون؟", []))
    assert english.text == REFUSAL_EN
    assert arabic.text == REFUSAL_AR


async def test_echo_refuses_when_no_passage_overlaps() -> None:
    provider = EchoProvider(Settings(_env_file=None))
    result = await provider.complete(
        build_prompt("photosynthesis chloroplast", ["Adam uses momentum estimates."])
    )
    assert result.text == REFUSAL_EN


async def test_echo_handles_arabic_passages() -> None:
    provider = EchoProvider(Settings(_env_file=None))
    result = await provider.complete(
        build_prompt(
            "ما هي خوارزمية المتوسطات-ك؟",
            ["الانتباه الذاتي يربط الرموز.", "تقسم خوارزمية المتوسطات-ك البيانات إلى عناقيد."],
        )
    )
    assert "المتوسطات" in result.text
    assert result.text.rstrip().endswith("[2]")


async def test_echo_streams_the_same_text_it_completes() -> None:
    provider = EchoProvider(Settings(_env_file=None))
    messages = build_prompt("learning rate Adam", ["Adam uses a learning rate of 0.001."])
    whole = (await provider.complete(messages)).text
    streamed = "".join([chunk.text async for chunk in provider.stream(messages)])
    assert streamed.strip() == whole.strip()


async def test_echo_is_always_healthy() -> None:
    ready, detail = await EchoProvider(Settings(_env_file=None)).health()
    assert ready is True
    assert "deterministic" in detail


# ----------------------------------------------------------------------- factory


def test_available_providers() -> None:
    assert available_providers() == ["anthropic", "echo-test", "ollama", "openai"]


@pytest.mark.parametrize(
    ("name", "expected"),
    [("ollama", OllamaProvider), ("openai", OpenAICompatibleProvider), ("echo-test", EchoProvider)],
)
def test_build_llm_selects_by_configuration(name: str, expected: type) -> None:
    provider = build_llm(Settings(_env_file=None, llm_provider=name))  # type: ignore[arg-type]
    assert isinstance(provider, expected)


def test_build_llm_rejects_an_unknown_provider() -> None:
    settings = Settings(_env_file=None)
    object.__setattr__(settings, "__dict__", {**settings.__dict__, "llm_provider": "telepathy"})
    with pytest.raises(LLMUnavailableError, match="unknown LLM provider"):
        build_llm(settings)


def test_completion_tokens_per_second() -> None:
    assert Completion(text="x", completion_tokens=10, generation_ms=1000).tokens_per_second == 10.0
    assert Completion(text="x", completion_tokens=10, generation_ms=0).tokens_per_second == 0.0


def test_message_as_dict() -> None:
    assert Message("user", "hi").as_dict() == {"role": "user", "content": "hi"}
