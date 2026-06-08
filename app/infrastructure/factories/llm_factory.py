"""Factory that resolves the configured `LLMProviderPort` implementation.

This is THE switchboard for text generation: it reads exactly one field
(`Settings.llm_provider`) and returns the matching adapter, fully
configured from `Settings`. Nothing else in the system decides which LLM
vendor is active.

To add a third provider (e.g. a local Ollama model):
    1. Write `OllamaLLMAdapter` in `app.infrastructure.llm`, implementing
       `LLMProviderPort` (i.e. an async `generate_answer` method).
    2. Add one line to `_FACTORIES` below: `"ollama": _build_ollama`.
    3. Add `"ollama"` to the `Literal[...]` in `Settings.llm_provider`.
That's it — `AnswerQuestionUseCase` and every router/use case above this
factory remain untouched.
"""

from __future__ import annotations

from collections.abc import Callable

from app.config import Settings
from app.domain.exceptions import ProviderConfigurationError
from app.domain.ports import LLMProviderPort
from app.infrastructure.llm import AnthropicLLMAdapter, GrokLLMAdapter, OpenAILLMAdapter


def _build_openai(settings: Settings) -> LLMProviderPort:
    if settings.openai_api_key is None:
        raise ProviderConfigurationError(
            role="llm", provider_name="openai (missing OPENAI_API_KEY)", available=list(_FACTORIES)
        )
    return OpenAILLMAdapter(
        api_key=settings.openai_api_key.get_secret_value(),
        model=settings.openai_llm_model,
        system_prompt=settings.rag_system_prompt,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_output_tokens,
    )


def _build_anthropic(settings: Settings) -> LLMProviderPort:
    if settings.anthropic_api_key is None:
        raise ProviderConfigurationError(
            role="llm",
            provider_name="anthropic (missing ANTHROPIC_API_KEY)",
            available=list(_FACTORIES),
        )
    return AnthropicLLMAdapter(
        api_key=settings.anthropic_api_key.get_secret_value(),
        model=settings.anthropic_llm_model,
        system_prompt=settings.rag_system_prompt,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_output_tokens,
    )


def _build_grok(settings: Settings) -> LLMProviderPort:
    if settings.xai_api_key is None:
        raise ProviderConfigurationError(
            role="llm", provider_name="grok (missing XAI_API_KEY)", available=list(_FACTORIES)
        )
    return GrokLLMAdapter(
        api_key=settings.xai_api_key.get_secret_value(),
        model=settings.xai_llm_model,
        system_prompt=settings.rag_system_prompt,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_output_tokens,
    )


# Registry mapping a provider name (as configured via `LLM_PROVIDER` in
# `.env`) to a builder function. This dict IS the factory: resolving a
# provider is a single dictionary lookup plus a call.
_FACTORIES: dict[str, Callable[[Settings], LLMProviderPort]] = {
    "openai": _build_openai,
    "anthropic": _build_anthropic,
    "grok": _build_grok,
}


def create_llm_provider(settings: Settings) -> LLMProviderPort:
    """Build the `LLMProviderPort` adapter selected by `settings.llm_provider`.

    Args:
        settings: The validated application settings.

    Returns:
        A fully configured adapter satisfying `LLMProviderPort`.

    Raises:
        app.domain.exceptions.ProviderConfigurationError: If the
            configured provider name has no registered builder, or its
            required API key is missing.
    """
    builder = _FACTORIES.get(settings.llm_provider)
    if builder is None:
        raise ProviderConfigurationError(
            role="llm", provider_name=settings.llm_provider, available=list(_FACTORIES)
        )
    return builder(settings)
