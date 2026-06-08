"""Domain-level exceptions.

These represent business-meaningful failure modes. Infrastructure adapters
must catch provider-specific exceptions (e.g. `openai.APIError`,
`anthropic.APIStatusError`) and re-raise as one of these so that upper
layers (use cases, FastAPI exception handlers) never need to know which
provider SDK is in play.
"""

from __future__ import annotations


class DomainError(Exception):
    """Base class for all business-meaningful errors in the system."""


class UnsupportedDocumentTypeError(DomainError):
    """Raised when an ingestion source has a format the system cannot parse."""

    def __init__(self, suffix: str) -> None:
        super().__init__(f"Unsupported document type: '{suffix}'")
        self.suffix = suffix


class EmptyDocumentError(DomainError):
    """Raised when a source document yields no usable text content."""

    def __init__(self, source_name: str) -> None:
        super().__init__(f"Document '{source_name}' contains no extractable text")
        self.source_name = source_name


class EmbeddingGenerationError(DomainError):
    """Raised when an embedding provider fails to produce vectors."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Embedding generation failed: {message}")


class AnswerGenerationError(DomainError):
    """Raised when an LLM provider fails to produce a completion."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Answer generation failed: {message}")


class VectorStoreError(DomainError):
    """Raised when the vector store fails to persist or retrieve data."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Vector store operation failed: {message}")


class ProviderConfigurationError(DomainError):
    """Raised when a configured provider name has no registered implementation."""

    def __init__(self, role: str, provider_name: str, available: list[str]) -> None:
        super().__init__(
            f"No '{role}' provider registered for '{provider_name}'. "
            f"Available: {', '.join(available) or '(none)'}"
        )
        self.role = role
        self.provider_name = provider_name
        self.available = available
