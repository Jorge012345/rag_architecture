"""Voyage AI implementation of `EmbeddingProviderPort`.

Voyage AI is Anthropic's recommended embeddings partner — Anthropic does
not provide its own embeddings API, so when `LLM_PROVIDER=anthropic` a
user will typically also set `EMBEDDING_PROVIDER=voyage`. This module is
the ONLY place allowed to import `langchain_voyageai` for embeddings,
and is a parallel twin of `OpenAIEmbeddingAdapter`: same domain contract,
different vendor SDK underneath.

This adapter's existence is the proof of the provider-agnostic claim on
the embeddings side: the application's `IngestDocumentUseCase` and
`AnswerQuestionUseCase` are completely unaware that this class — or
OpenAI's — exists. Only `app.infrastructure.factories.embedding_factory`
knows both, and chooses based solely on `Settings.embedding_provider`.
"""

from __future__ import annotations

import logging

from langchain_voyageai import VoyageAIEmbeddings

from app.domain.entities import EmbeddingVector
from app.domain.exceptions import EmbeddingGenerationError

logger = logging.getLogger(__name__)

# Known output dimensionality for supported Voyage embedding models.
_KNOWN_DIMENSIONS: dict[str, int] = {
    "voyage-3": 1024,
    "voyage-3-lite": 512,
    "voyage-large-2": 1536,
}
_DEFAULT_DIMENSIONS = 1024


class VoyageEmbeddingAdapter:
    """Adapts Voyage AI embedding models (via `langchain_voyageai`) to `EmbeddingProviderPort`."""

    def __init__(self, api_key: str, model: str) -> None:
        self._model = model
        self._client = VoyageAIEmbeddings(voyage_api_key=api_key, model=model)
        self._dimensions = _KNOWN_DIMENSIONS.get(model, _DEFAULT_DIMENSIONS)

    @property
    def dimensions(self) -> int:
        """See `EmbeddingProviderPort.dimensions`."""
        return self._dimensions

    async def embed_documents(self, texts: list[str]) -> list[EmbeddingVector]:
        """See `EmbeddingProviderPort.embed_documents`."""
        if not texts:
            return []

        try:
            vectors = await self._client.aembed_documents(texts)
        except Exception as exc:  # noqa: BLE001 - intentionally broad: SDK exceptions vary
            logger.exception("Voyage embedding request failed for %d documents", len(texts))
            raise EmbeddingGenerationError(str(exc)) from exc

        return [
            EmbeddingVector(values=tuple(vector), source_text=text)
            for vector, text in zip(vectors, texts, strict=True)
        ]

    async def embed_query(self, text: str) -> EmbeddingVector:
        """See `EmbeddingProviderPort.embed_query`."""
        try:
            vector = await self._client.aembed_query(text)
        except Exception as exc:  # noqa: BLE001 - intentionally broad: SDK exceptions vary
            logger.exception("Voyage embedding request failed for query")
            raise EmbeddingGenerationError(str(exc)) from exc

        return EmbeddingVector(values=tuple(vector), source_text=text)
