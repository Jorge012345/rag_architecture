"""Factory that resolves the configured `EmbeddingProviderPort` implementation.

This is THE switchboard for embeddings: it reads exactly one field
(`Settings.embedding_provider`) and returns the matching adapter. The
mechanism is intentionally identical in shape to `llm_factory` — a
registry dict plus a lookup — so the pattern for adding a third provider
is the same:
    1. Write `<Vendor>EmbeddingAdapter` implementing `EmbeddingProviderPort`.
    2. Register it in `_FACTORIES` below.
    3. Extend the `Literal[...]` in `Settings.embedding_provider`.

Note: Anthropic does not provide an embeddings API, which is precisely
why this factory's registry is independent from the LLM factory's —
a user can run `LLM_PROVIDER=anthropic` with `EMBEDDING_PROVIDER=voyage`
(Anthropic's recommended embeddings partner) or `=openai`, freely mixing
and matching across the two axes.
"""

from __future__ import annotations

from collections.abc import Callable

from app.config import Settings
from app.domain.exceptions import ProviderConfigurationError
from app.domain.ports import EmbeddingProviderPort
from app.infrastructure.embeddings import OpenAIEmbeddingAdapter, VoyageEmbeddingAdapter


def _build_openai(settings: Settings) -> EmbeddingProviderPort:
    if settings.openai_api_key is None:
        raise ProviderConfigurationError(
            role="embedding",
            provider_name="openai (missing OPENAI_API_KEY)",
            available=list(_FACTORIES),
        )
    return OpenAIEmbeddingAdapter(
        api_key=settings.openai_api_key.get_secret_value(),
        model=settings.openai_embedding_model,
    )


def _build_voyage(settings: Settings) -> EmbeddingProviderPort:
    if settings.voyage_api_key is None:
        raise ProviderConfigurationError(
            role="embedding",
            provider_name="voyage (missing VOYAGE_API_KEY)",
            available=list(_FACTORIES),
        )
    return VoyageEmbeddingAdapter(
        api_key=settings.voyage_api_key.get_secret_value(),
        model=settings.voyage_embedding_model,
    )


# Registry mapping a provider name (as configured via `EMBEDDING_PROVIDER`
# in `.env`) to a builder function.
_FACTORIES: dict[str, Callable[[Settings], EmbeddingProviderPort]] = {
    "openai": _build_openai,
    "voyage": _build_voyage,
}


def create_embedding_provider(settings: Settings) -> EmbeddingProviderPort:
    """Build the `EmbeddingProviderPort` adapter selected by `settings.embedding_provider`.

    Args:
        settings: The validated application settings.

    Returns:
        A fully configured adapter satisfying `EmbeddingProviderPort`.

    Raises:
        app.domain.exceptions.ProviderConfigurationError: If the
            configured provider name has no registered builder, or its
            required API key is missing.
    """
    builder = _FACTORIES.get(settings.embedding_provider)
    if builder is None:
        raise ProviderConfigurationError(
            role="embedding", provider_name=settings.embedding_provider, available=list(_FACTORIES)
        )
    return builder(settings)
