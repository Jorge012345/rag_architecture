"""Document loader adapters — concrete implementations of `DocumentLoaderPort`.

This is the ONLY package allowed to import LangChain document loaders
and text splitters.
"""

from app.infrastructure.document_loaders.langchain_loader import LangChainDocumentLoader
from app.infrastructure.document_loaders.type_detection import detect_document_type

__all__ = ["LangChainDocumentLoader", "detect_document_type"]
