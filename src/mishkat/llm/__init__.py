"""LLM providers. Ollama is the default and the configuration everything is tuned on."""

from mishkat.llm.anthropic import AnthropicProvider
from mishkat.llm.base import (
    Completion,
    CompletionChunk,
    LLMError,
    LLMProvider,
    LLMUnavailableError,
    Message,
)
from mishkat.llm.echo import REFUSAL_AR, REFUSAL_EN, EchoProvider
from mishkat.llm.factory import available_providers, build_llm
from mishkat.llm.ollama import OllamaProvider
from mishkat.llm.openai_compat import OpenAICompatibleProvider

__all__ = [
    "REFUSAL_AR",
    "REFUSAL_EN",
    "AnthropicProvider",
    "Completion",
    "CompletionChunk",
    "EchoProvider",
    "LLMError",
    "LLMProvider",
    "LLMUnavailableError",
    "Message",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "available_providers",
    "build_llm",
]
