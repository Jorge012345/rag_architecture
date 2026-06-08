"""Port (abstract interface) for vector store persistence and retrieval.

Concrete implementations (e.g. `ChromaVectorStoreAdapter`) wrap a specific
vector database client. The application layer never touches a Chroma
`Collection`, a LangChain `VectorStore`, or any other concrete type —
only domain entities cross this boundary.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.domain.entities import DocumentChunk, EmbeddingVector, RetrievedChunk


@runtime_checkable
class VectorStorePort(Protocol):
    """What the application needs from a vector store."""

    async def add_chunks(
        self, chunks: list[DocumentChunk], embeddings: list[EmbeddingVector]
    ) -> None:
        """Persist chunks alongside their embeddings.

        Args:
            chunks: The document chunks to store (provides text + metadata).
            embeddings: The corresponding embedding vectors, same order
                and length as `chunks`.

        Raises:
            app.domain.exceptions.VectorStoreError: If persistence fails.
        """
        ...

    async def similarity_search(
        self, query_embedding: EmbeddingVector, top_k: int
    ) -> list[RetrievedChunk]:
        """Retrieve the `top_k` chunks most similar to `query_embedding`.

        Args:
            query_embedding: The embedded user query.
            top_k: Maximum number of results to return.

        Returns:
            Retrieved chunks ordered from most to least relevant, with
            `relevance_score` normalized so that higher is always better
            (adapters must translate native distance metrics accordingly).

        Raises:
            app.domain.exceptions.VectorStoreError: If retrieval fails.
        """
        ...
