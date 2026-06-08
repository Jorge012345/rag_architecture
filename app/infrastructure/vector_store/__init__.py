"""Vector store adapters — concrete implementations of `VectorStorePort`.

This is the ONLY package allowed to import `chromadb` (or any future
vector database client).
"""

from app.infrastructure.vector_store.chroma_adapter import ChromaVectorStoreAdapter

__all__ = ["ChromaVectorStoreAdapter"]
