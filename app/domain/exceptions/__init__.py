"""Domain exceptions — provider-neutral, business-meaningful error types."""

from app.domain.exceptions.errors import (
    AnswerGenerationError,
    DomainError,
    EmbeddingGenerationError,
    EmptyDocumentError,
    ProviderConfigurationError,
    UnsupportedDocumentTypeError,
    VectorStoreError,
)

__all__ = [
    "AnswerGenerationError",
    "DomainError",
    "EmbeddingGenerationError",
    "EmptyDocumentError",
    "ProviderConfigurationError",
    "UnsupportedDocumentTypeError",
    "VectorStoreError",
]
