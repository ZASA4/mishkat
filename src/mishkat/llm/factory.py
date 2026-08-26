"""Provider selection, driven purely by configuration."""

from __future__ import annotations

from mishkat.config import Settings, get_settings
from mishkat.llm.anthropic import AnthropicProvider
from mishkat.llm.base import LLMProvider, LLMUnavailableError
from mishkat.llm.echo import EchoProvider
from mishkat.llm.ollama import OllamaProvider
from mishkat.llm.openai_compat import OpenAICompatibleProvider
from mishkat.observability import get_logger

log = get_logger(__name__)

_PROVIDERS: dict[str, type[LLMProvider]] = {
    "ollama": OllamaProvider,
    "openai": OpenAICompatibleProvider,
    "anthropic": AnthropicProvider,
    "echo-test": EchoProvider,
}


def build_llm(settings: Settings | None = None) -> LLMProvider:
    """Construct the provider named by ``MISHKAT_LLM_PROVIDER``.

    Raises:
        LLMUnavailableError: if the name is unknown, or the provider cannot be
            configured (an Anthropic key that is not set, say). Failing here, at
            startup, is far better than failing on the user's first question.
    """
    config = settings or get_settings()
    provider_class = _PROVIDERS.get(config.llm_provider)
    if provider_class is None:
        raise LLMUnavailableError(
            f"unknown LLM provider {config.llm_provider!r}; expected one of {sorted(_PROVIDERS)}"
        )
    provider = provider_class(config)
    log.info("llm.selected", provider=provider.provider, model=provider.model)
    return provider


def available_providers() -> list[str]:
    """Every provider name accepted by ``MISHKAT_LLM_PROVIDER``."""
    return sorted(_PROVIDERS)
