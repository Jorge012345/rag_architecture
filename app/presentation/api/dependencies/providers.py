"""FastAPI dependency-injection wiring: the composition root for HTTP routes.

This module is where `Settings` gets turned into concrete adapters (via
the factories) and then into ready-to-use use cases, all exposed as
`Depends`-able callables. Route handlers ask for a use case by type —
they never construct an `OpenAILLMAdapter`, a `ChromaVectorStoreAdapter`,
or read `Settings` directly.

Caching strategy
----------------
Provider adapters wrap network clients (`ChatOpenAI`, `OpenAIEmbeddings`,
a persistent Chroma client, ...) that are safe and efficient to reuse
across requests. We build them once per process via `lru_cache` rather
than per-request, which avoids reconnecting/re-authenticating on every
HTTP call. Because each adapter only depends on `Settings` (itself
cached), this is equivalent to building them at startup but lazier and
simpler to wire through FastAPI's `Depends` graph.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from app.application.use_cases import AnswerQuestionUseCase, IngestDocumentUseCase
from app.config import Settings, get_settings
from app.domain.ports import EmbeddingProviderPort, LLMProviderPort, VectorStorePort
from app.infrastructure.factories import (
    build_answer_use_case,
    build_ingest_use_case,
    create_embedding_provider,
    create_llm_provider,
    create_vector_store,
)

SettingsDep = Annotated[Settings, Depends(get_settings)]


# NOTE: `Settings` (a Pydantic `BaseSettings`) is not hashable, so we
# cannot `lru_cache` a function that takes it as an argument. Instead we
# rely on `get_settings()` already being a process-wide cached singleton
# (see `app.config.get_settings`) and cache these *argument-less* builders
# directly — together they form a simple, explicit singleton container for
# the adapters that wrap long-lived network clients.
@lru_cache
def _cached_llm_provider() -> LLMProviderPort:
    """Build (once) the LLM adapter selected by `settings.llm_provider`."""
    return create_llm_provider(get_settings())


@lru_cache
def _cached_embedding_provider() -> EmbeddingProviderPort:
    """Build (once) the embedding adapter selected by `settings.embedding_provider`."""
    return create_embedding_provider(get_settings())


@lru_cache
def _cached_vector_store() -> VectorStorePort:
    """Build (once) the configured vector store adapter."""
    return create_vector_store(get_settings())


def get_llm_provider() -> LLMProviderPort:
    """FastAPI dependency yielding the active `LLMProviderPort`."""
    return _cached_llm_provider()


def get_embedding_provider() -> EmbeddingProviderPort:
    """FastAPI dependency yielding the active `EmbeddingProviderPort`."""
    return _cached_embedding_provider()


def get_vector_store() -> VectorStorePort:
    """FastAPI dependency yielding the configured `VectorStorePort`."""
    return _cached_vector_store()


LLMProviderDep = Annotated[LLMProviderPort, Depends(get_llm_provider)]
EmbeddingProviderDep = Annotated[EmbeddingProviderPort, Depends(get_embedding_provider)]
VectorStoreDep = Annotated[VectorStorePort, Depends(get_vector_store)]


def get_ingest_use_case(
    settings: SettingsDep,
    embedding_provider: EmbeddingProviderDep,
    vector_store: VectorStoreDep,
) -> IngestDocumentUseCase:
    """FastAPI dependency yielding a fully wired `IngestDocumentUseCase`."""
    return build_ingest_use_case(settings, embedding_provider, vector_store)


def get_answer_use_case(
    embedding_provider: EmbeddingProviderDep,
    vector_store: VectorStoreDep,
    llm_provider: LLMProviderDep,
) -> AnswerQuestionUseCase:
    """FastAPI dependency yielding a fully wired `AnswerQuestionUseCase`."""
    return build_answer_use_case(embedding_provider, vector_store, llm_provider)


IngestUseCaseDep = Annotated[IngestDocumentUseCase, Depends(get_ingest_use_case)]
AnswerUseCaseDep = Annotated[AnswerQuestionUseCase, Depends(get_answer_use_case)]
