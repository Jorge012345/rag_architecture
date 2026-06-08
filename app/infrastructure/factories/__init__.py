"""Factories — the provider-swap switchboards and composition helpers.

`llm_factory` and `embedding_factory` are the two places that read
`Settings.llm_provider` / `Settings.embedding_provider` and translate a
plain string into a concrete adapter instance. `component_factory`
assembles the remaining infrastructure (vector store, document loader)
and wires use cases together for dependency injection.
"""

from app.infrastructure.factories.component_factory import (
    build_answer_use_case,
    build_ingest_use_case,
    create_document_loader,
    create_vector_store,
)
from app.infrastructure.factories.embedding_factory import create_embedding_provider
from app.infrastructure.factories.llm_factory import create_llm_provider

__all__ = [
    "build_answer_use_case",
    "build_ingest_use_case",
    "create_document_loader",
    "create_embedding_provider",
    "create_llm_provider",
    "create_vector_store",
]
