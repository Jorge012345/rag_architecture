"""Composition root helpers: build vector store, document loader, and use cases.

While `llm_factory` and `embedding_factory` are the *provider* switchboards,
this module assembles the remaining infrastructure components (which are
not subject to provider-swap configuration in this project, but are still
built from `Settings` rather than hardcoded) and wires everything into
ready-to-use application use cases.

FastAPI's dependency-injection layer (`app.presentation.api.dependencies`)
calls into this module so that route handlers never construct
infrastructure objects themselves.
"""

from __future__ import annotations

from app.application.use_cases import AnswerQuestionUseCase, IngestDocumentUseCase
from app.config import Settings
from app.domain.ports import EmbeddingProviderPort, LLMProviderPort, VectorStorePort
from app.infrastructure.document_loaders import LangChainDocumentLoader
from app.infrastructure.factories.embedding_factory import create_embedding_provider
from app.infrastructure.factories.llm_factory import create_llm_provider
from app.infrastructure.vector_store import ChromaVectorStoreAdapter


def create_vector_store(settings: Settings) -> VectorStorePort:
    """Build the configured vector store adapter.

    Persistence directory and collection name come from `Settings`,
    keeping "where data lives" a configuration concern rather than a
    hardcoded path buried in adapter code.
    """
    return ChromaVectorStoreAdapter(
        persist_directory=settings.chroma_persist_directory,
        collection_name=settings.chroma_collection_name,
    )


def create_document_loader(settings: Settings) -> LangChainDocumentLoader:
    """Build the document loader adapter with configured chunking parameters."""
    return LangChainDocumentLoader(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )


def build_ingest_use_case(
    settings: Settings,
    embedding_provider: EmbeddingProviderPort,
    vector_store: VectorStorePort,
) -> IngestDocumentUseCase:
    """Assemble the document-ingestion use case from its required ports."""
    return IngestDocumentUseCase(
        document_loader=create_document_loader(settings),
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )


def build_answer_use_case(
    embedding_provider: EmbeddingProviderPort,
    vector_store: VectorStorePort,
    llm_provider: LLMProviderPort,
) -> AnswerQuestionUseCase:
    """Assemble the question-answering (RAG) use case from its required ports."""
    return AnswerQuestionUseCase(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        llm_provider=llm_provider,
    )


__all__ = [
    "build_answer_use_case",
    "build_ingest_use_case",
    "create_document_loader",
    "create_embedding_provider",
    "create_llm_provider",
    "create_vector_store",
]
