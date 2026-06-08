"""Embedding provider adapters — concrete implementations of `EmbeddingProviderPort`.

This is the ONLY package allowed to import `langchain_openai` /
`langchain_voyageai` for embeddings.
"""

from app.infrastructure.embeddings.openai_adapter import OpenAIEmbeddingAdapter
from app.infrastructure.embeddings.voyage_adapter import VoyageEmbeddingAdapter

__all__ = ["OpenAIEmbeddingAdapter", "VoyageEmbeddingAdapter"]
