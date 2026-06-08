"""Port (abstract interface) for text-embedding AI providers.

This is THE seam that makes the system provider-agnostic on the
embedding side — e.g. swapping OpenAI's `text-embedding-3-small` for
Voyage AI's `voyage-3` (Anthropic's recommended embeddings partner,
since Anthropic itself does not offer an embeddings API) requires only
a new adapter class plus a one-line factory registration. Nothing in
`application` or `domain` changes.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.domain.entities import EmbeddingVector


@runtime_checkable
class EmbeddingProviderPort(Protocol):
    """What the application needs from a text-embedding provider."""

    async def embed_documents(self, texts: list[str]) -> list[EmbeddingVector]:
        """Embed a batch of texts for storage in the vector store.

        Args:
            texts: The raw text chunks to embed.

        Returns:
            One `EmbeddingVector` per input text, in the same order.

        Raises:
            app.domain.exceptions.EmbeddingGenerationError: If the
                underlying provider fails to produce embeddings.
        """
        ...

    async def embed_query(self, text: str) -> EmbeddingVector:
        """Embed a single query string for similarity search.

        Some providers use distinct models/modes for queries vs.
        documents (e.g. asymmetric embedding models), so this is kept
        as a separate operation rather than reusing `embed_documents`.

        Args:
            text: The user's query text.

        Returns:
            The query's embedding vector.

        Raises:
            app.domain.exceptions.EmbeddingGenerationError: If the
                underlying provider fails to produce an embedding.
        """
        ...

    @property
    def dimensions(self) -> int:
        """The dimensionality of vectors produced by this provider's model.

        Exposed so the vector store adapter can validate compatibility
        (e.g. a Chroma collection created for a 1536-dim model cannot
        transparently accept 1024-dim vectors from a different model).
        """
        ...
