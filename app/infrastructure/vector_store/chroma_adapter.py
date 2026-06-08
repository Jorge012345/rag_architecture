"""ChromaDB implementation of `VectorStorePort`.

This module is the ONLY place in the codebase allowed to import
`chromadb`. It owns all Chroma-specific concerns: client/collection
creation, persistence directory configuration, native filter/query
syntax, and — critically — translation of Chroma's distance metric into
the domain's normalized "higher is more relevant" `relevance_score`
convention.

Because everything above this adapter speaks only in `DocumentChunk`,
`EmbeddingVector`, and `RetrievedChunk`, replacing Chroma with another
vector database (pgvector, Qdrant, Pinecone, ...) means writing one new
class here and registering it in the factory — `IngestDocumentUseCase`
and `AnswerQuestionUseCase` would not change a single line.
"""

from __future__ import annotations

import logging
from pathlib import Path

import chromadb

from app.domain.entities import DocumentChunk, EmbeddingVector, RetrievedChunk
from app.domain.exceptions import VectorStoreError

logger = logging.getLogger(__name__)


class ChromaVectorStoreAdapter:
    """Adapts a persistent ChromaDB collection to `VectorStorePort`.

    Chroma returns *distances* (lower = more similar) for cosine space
    in the range [0, 2]. We convert to a normalized similarity score in
    roughly [0, 1] (higher = more relevant) so the domain never has to
    know which metric — or which vector database — produced the number.
    """

    def __init__(self, persist_directory: Path, collection_name: str) -> None:
        self._client = chromadb.PersistentClient(path=str(persist_directory))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    async def add_chunks(
        self, chunks: list[DocumentChunk], embeddings: list[EmbeddingVector]
    ) -> None:
        """See `VectorStorePort.add_chunks`."""
        if not chunks:
            return

        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Mismatched chunk/embedding counts: {len(chunks)} vs {len(embeddings)}"
            )

        try:
            self._collection.add(
                ids=[chunk.chunk_id for chunk in chunks],
                embeddings=[list(embedding.values) for embedding in embeddings],
                documents=[chunk.content for chunk in chunks],
                metadatas=[
                    {
                        "source_name": chunk.metadata.source_name,
                        "document_type": chunk.metadata.document_type.value,
                        "chunk_index": chunk.chunk_index,
                    }
                    for chunk in chunks
                ],
            )
        except Exception as exc:  # noqa: BLE001 - intentionally broad: client exceptions vary
            logger.exception("Chroma add operation failed for %d chunks", len(chunks))
            raise VectorStoreError(str(exc)) from exc

    async def similarity_search(
        self, query_embedding: EmbeddingVector, top_k: int
    ) -> list[RetrievedChunk]:
        """See `VectorStorePort.similarity_search`."""
        try:
            results = self._collection.query(
                query_embeddings=[list(query_embedding.values)],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:  # noqa: BLE001 - intentionally broad: client exceptions vary
            logger.exception("Chroma similarity search failed")
            raise VectorStoreError(str(exc)) from exc

        return self._to_retrieved_chunks(results)

    @staticmethod
    def _to_retrieved_chunks(results: dict) -> list[RetrievedChunk]:
        """Translate Chroma's raw query response into domain `RetrievedChunk`s.

        This staticmethod is where Chroma's response shape (lists nested
        one level for batch queries) and its cosine *distance* metric get
        converted into the domain's flat, normalized representation.
        """
        ids = (results.get("ids") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        chunks: list[RetrievedChunk] = []
        for chunk_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances, strict=True
        ):
            source_name = (metadata or {}).get("source_name", "unknown")
            # Cosine distance is in [0, 2]; convert to a normalized similarity
            # in [0, 1] where 1.0 means identical. This is the domain-neutral
            # "relevance_score" convention every VectorStorePort must honor.
            relevance_score = max(0.0, 1.0 - (distance / 2.0))

            chunks.append(
                RetrievedChunk(
                    content=document or "",
                    source_name=source_name,
                    relevance_score=relevance_score,
                    chunk_id=chunk_id,
                )
            )

        return chunks
