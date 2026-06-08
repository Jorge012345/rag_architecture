"""Domain ports — abstract interfaces (Protocols) that the application layer
depends on and that infrastructure adapters implement.

This package is the cornerstone of provider-agnosticism: it defines
*what* the system needs from external AI/storage capabilities without
saying *how* any particular provider delivers it.
"""

from app.domain.ports.document_loader import DocumentLoaderPort
from app.domain.ports.embedding_provider import EmbeddingProviderPort
from app.domain.ports.llm_provider import LLMProviderPort
from app.domain.ports.vector_store import VectorStorePort

__all__ = [
    "DocumentLoaderPort",
    "EmbeddingProviderPort",
    "LLMProviderPort",
    "VectorStorePort",
]
