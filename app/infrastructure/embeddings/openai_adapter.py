"""OpenAI implementation of `EmbeddingProviderPort`.

This module is the ONLY place (besides its Voyage counterpart) allowed
to import `langchain_openai` for embeddings. It translates between the
neutral domain contract (`embed_documents` / `embed_query` returning
`EmbeddingVector`) and OpenAI's embeddings API via LangChain's
`OpenAIEmbeddings` wrapper.
"""

from __future__ import annotations

import logging

from langchain_openai import OpenAIEmbeddings

from app.domain.entities import EmbeddingVector
from app.domain.exceptions import EmbeddingGenerationError

logger = logging.getLogger(__name__)

# Known output dimensionality for supported OpenAI embedding models.
# Used to expose `.dimensions` without making a network call.
_KNOWN_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}
_DEFAULT_DIMENSIONS = 1536


class OpenAIEmbeddingAdapter:
    """Adapts OpenAI embedding models (via LangChain's `OpenAIEmbeddings`) to `EmbeddingProviderPort`."""

    def __init__(self, api_key: str, model: str) -> None:
        self._model = model
        self._client = OpenAIEmbeddings(api_key=api_key, model=model)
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
            logger.exception("OpenAI embedding request failed for %d documents", len(texts))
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
            logger.exception("OpenAI embedding request failed for query")
            raise EmbeddingGenerationError(str(exc)) from exc

        return EmbeddingVector(values=tuple(vector), source_text=text)
