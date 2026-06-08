"""Tests proving the provider-swap mechanism: factories pick adapters by config alone.

These tests construct real `Settings` objects (with placeholder API keys —
no network calls are made, since adapter `__init__` only builds clients)
and assert that changing a single field changes which concrete adapter
class is returned. This is the executable specification of "swapping
providers requires only configuration changes".
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.domain.exceptions import ProviderConfigurationError
from app.infrastructure.embeddings import OpenAIEmbeddingAdapter, VoyageEmbeddingAdapter
from app.infrastructure.factories import create_embedding_provider, create_llm_provider
from app.infrastructure.llm import AnthropicLLMAdapter, GrokLLMAdapter, OpenAILLMAdapter


def _settings(**overrides) -> Settings:
    """Build a `Settings` instance with placeholder keys for every provider.

    `_env_file=None` ensures no real `.env` on disk influences the test.
    """
    base = {
        "openai_api_key": "sk-test-openai",
        "anthropic_api_key": "sk-ant-test",
        "xai_api_key": "xai-test-grok",
        "voyage_api_key": "pa-test-voyage",
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[arg-type]


def test_llm_factory_returns_openai_adapter_when_configured() -> None:
    settings = _settings(llm_provider="openai")

    provider = create_llm_provider(settings)

    assert isinstance(provider, OpenAILLMAdapter)


def test_llm_factory_returns_anthropic_adapter_when_configured() -> None:
    settings = _settings(llm_provider="anthropic")

    provider = create_llm_provider(settings)

    assert isinstance(provider, AnthropicLLMAdapter)


def test_llm_factory_returns_grok_adapter_when_configured() -> None:
    settings = _settings(llm_provider="grok")

    provider = create_llm_provider(settings)

    assert isinstance(provider, GrokLLMAdapter)


@pytest.mark.parametrize("provider_name", ["openai", "anthropic", "grok"])
def test_llm_factory_wires_the_configured_system_prompt_into_every_adapter(provider_name: str) -> None:
    """The grounding/"don't know" behavior is defined once, in `Settings.rag_system_prompt`.

    Proves the factory threads it through to whichever adapter it builds —
    so retuning that single setting changes every provider's behavior
    consistently, with no adapter-specific prompt to keep in sync.
    """
    custom_prompt = "You are a custom test persona. If unsure, say so plainly."
    settings = _settings(llm_provider=provider_name, rag_system_prompt=custom_prompt)

    provider = create_llm_provider(settings)

    assert provider._system_prompt == custom_prompt  # noqa: SLF001 - verifying constructor wiring


def test_embedding_factory_returns_openai_adapter_when_configured() -> None:
    settings = _settings(embedding_provider="openai")

    provider = create_embedding_provider(settings)

    assert isinstance(provider, OpenAIEmbeddingAdapter)


def test_embedding_factory_returns_voyage_adapter_when_configured() -> None:
    settings = _settings(embedding_provider="voyage")

    provider = create_embedding_provider(settings)

    assert isinstance(provider, VoyageEmbeddingAdapter)


def test_llm_factory_raises_clear_error_when_api_key_missing() -> None:
    settings = _settings(llm_provider="openai", openai_api_key=None)

    with pytest.raises(ProviderConfigurationError):
        create_llm_provider(settings)


def test_embedding_factory_raises_clear_error_when_api_key_missing() -> None:
    settings = _settings(embedding_provider="voyage", voyage_api_key=None)

    with pytest.raises(ProviderConfigurationError):
        create_embedding_provider(settings)
