"""Unit tests for `IngestDocumentUseCase`, exercised entirely against fake ports.

No provider SDK, LangChain, or ChromaDB is involved — this test proves
the use case's orchestration logic is correct in complete isolation from
any concrete adapter, which is exactly what Clean Architecture promises.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.application.use_cases import IngestDocumentUseCase
from app.domain.entities import (
    DocumentChunk,
    DocumentMetadata,
    DocumentType,
    EmbeddingVector,
    IngestedDocument,
)


class FakeDocumentLoader:
    """Minimal stand-in for `DocumentLoaderPort`."""

    def __init__(self, ingested: IngestedDocument) -> None:
        self._ingested = ingested
        self.received_paths: list[Path] = []

    def supports(self, document_type: DocumentType) -> bool:
        return True

    async def load_and_split(self, file_path: Path, document_type: DocumentType) -> IngestedDocument:
        self.received_paths.append(file_path)
        return self._ingested


class FakeEmbeddingProvider:
    """Minimal stand-in for `EmbeddingProviderPort`."""

    def __init__(self) -> None:
        self.embedded_batches: list[list[str]] = []

    @property
    def dimensions(self) -> int:
        return 3

    async def embed_documents(self, texts: list[str]) -> list[EmbeddingVector]:
        self.embedded_batches.append(texts)
        return [EmbeddingVector(values=(0.1, 0.2, 0.3), source_text=text) for text in texts]

    async def embed_query(self, text: str) -> EmbeddingVector:
        return EmbeddingVector(values=(0.1, 0.2, 0.3), source_text=text)


class FakeVectorStore:
    """Minimal stand-in for `VectorStorePort`."""

    def __init__(self) -> None:
        self.stored_chunks: list[DocumentChunk] = []
        self.stored_embeddings: list[EmbeddingVector] = []

    async def add_chunks(self, chunks, embeddings) -> None:
        self.stored_chunks.extend(chunks)
        self.stored_embeddings.extend(embeddings)

    async def similarity_search(self, query_embedding, top_k):
        return []


def _build_ingested_document() -> IngestedDocument:
    metadata = DocumentMetadata(source_name="report.pdf", document_type=DocumentType.PDF)
    chunks = [
        DocumentChunk(content="First chunk.", metadata=metadata, chunk_index=0),
        DocumentChunk(content="Second chunk.", metadata=metadata, chunk_index=1),
    ]
    return IngestedDocument(metadata=metadata, chunks=chunks)


@pytest.mark.asyncio
async def test_execute_orchestrates_load_embed_and_persist() -> None:
    ingested = _build_ingested_document()
    loader = FakeDocumentLoader(ingested)
    embedder = FakeEmbeddingProvider()
    vector_store = FakeVectorStore()

    use_case = IngestDocumentUseCase(
        document_loader=loader, embedding_provider=embedder, vector_store=vector_store
    )

    result = await use_case.execute(Path("/tmp/report.pdf"), DocumentType.PDF)

    assert result.source_name == "report.pdf"
    assert result.chunk_count == 2

    # Loader was invoked with the given path.
    assert loader.received_paths == [Path("/tmp/report.pdf")]

    # Embedding provider received exactly the chunk texts, in order.
    assert embedder.embedded_batches == [["First chunk.", "Second chunk."]]

    # Vector store received the same chunks and a matching number of embeddings.
    assert vector_store.stored_chunks == ingested.chunks
    assert len(vector_store.stored_embeddings) == 2


@pytest.mark.asyncio
async def test_execute_handles_empty_document_gracefully() -> None:
    metadata = DocumentMetadata(source_name="empty.txt", document_type=DocumentType.TXT)
    empty_document = IngestedDocument(metadata=metadata, chunks=[])

    loader = FakeDocumentLoader(empty_document)
    embedder = FakeEmbeddingProvider()
    vector_store = FakeVectorStore()

    use_case = IngestDocumentUseCase(
        document_loader=loader, embedding_provider=embedder, vector_store=vector_store
    )

    result = await use_case.execute(Path("/tmp/empty.txt"), DocumentType.TXT)

    assert result.chunk_count == 0
    assert embedder.embedded_batches == [[]]
    assert vector_store.stored_chunks == []
