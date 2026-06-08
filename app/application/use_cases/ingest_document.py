"""Use case: ingest a source document into the knowledge base.

Orchestrates loading/splitting -> embedding -> persistence, depending
only on ports (`DocumentLoaderPort`, `EmbeddingProviderPort`,
`VectorStorePort`). No provider SDK, no LangChain type, and no ChromaDB
client ever appears in this file — that is the entire point of Clean
Architecture's dependency rule: this orchestration logic is stable and
testable in complete isolation from *which* AI vendor is plugged in.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.domain.entities import DocumentType, IngestedDocument
from app.domain.ports import DocumentLoaderPort, EmbeddingProviderPort, VectorStorePort


@dataclass(frozen=True)
class IngestDocumentResult:
    """Outcome of an ingestion run, expressed in domain-neutral terms."""

    source_name: str
    chunk_count: int


class IngestDocumentUseCase:
    """Coordinates the document ingestion pipeline.

    Swapping the embedding provider from OpenAI to Voyage (or the vector
    store from Chroma to anything else implementing `VectorStorePort`)
    requires zero changes here — only different objects are injected by
    the composition root (see `app.infrastructure.factories`).
    """

    def __init__(
        self,
        document_loader: DocumentLoaderPort,
        embedding_provider: EmbeddingProviderPort,
        vector_store: VectorStorePort,
    ) -> None:
        self._document_loader = document_loader
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store

    async def execute(self, file_path: Path, document_type: DocumentType) -> IngestDocumentResult:
        """Load, chunk, embed, and persist a source document.

        Args:
            file_path: Filesystem location of the uploaded source file.
            document_type: The declared/detected type of the document.

        Returns:
            A summary of how many chunks were ingested.
        """
        ingested: IngestedDocument = await self._document_loader.load_and_split(
            file_path, document_type
        )

        chunk_texts = [chunk.content for chunk in ingested.chunks]
        embeddings = await self._embedding_provider.embed_documents(chunk_texts)

        await self._vector_store.add_chunks(ingested.chunks, embeddings)

        return IngestDocumentResult(
            source_name=ingested.metadata.source_name,
            chunk_count=ingested.chunk_count,
        )
