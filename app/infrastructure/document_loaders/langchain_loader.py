"""LangChain-backed implementation of `DocumentLoaderPort`.

This module is the ONLY place allowed to import LangChain's document
loaders (`PyPDFLoader`, `TextLoader`, `UnstructuredMarkdownLoader`) and
text splitters (`RecursiveCharacterTextSplitter`). It converts LangChain
`Document` objects into domain `IngestedDocument`/`DocumentChunk`
entities — LangChain's `Document` type never crosses the port boundary.

Chunking parameters (`chunk_size`, `chunk_overlap`) are injected by the
factory from `Settings`, keeping "magic numbers" out of this class and
in one configurable place.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.domain.entities import (
    DocumentChunk,
    DocumentMetadata,
    DocumentType,
    IngestedDocument,
)
from app.domain.exceptions import EmptyDocumentError, UnsupportedDocumentTypeError

logger = logging.getLogger(__name__)

# Maps each supported domain `DocumentType` to the LangChain loader class
# capable of reading it. Adding a new format means adding one entry here
# (and to `DocumentType`) — no other file needs to change.
_LOADER_BY_TYPE: dict[DocumentType, type] = {
    DocumentType.PDF: PyPDFLoader,
    DocumentType.TXT: TextLoader,
    DocumentType.MARKDOWN: UnstructuredMarkdownLoader,
}


class LangChainDocumentLoader:
    """Adapts LangChain document loaders + splitters to `DocumentLoaderPort`."""

    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def supports(self, document_type: DocumentType) -> bool:
        """See `DocumentLoaderPort.supports`."""
        return document_type in _LOADER_BY_TYPE

    async def load_and_split(self, file_path: Path, document_type: DocumentType) -> IngestedDocument:
        """See `DocumentLoaderPort.load_and_split`."""
        loader_cls = _LOADER_BY_TYPE.get(document_type)
        if loader_cls is None:
            raise UnsupportedDocumentTypeError(document_type.value)

        loader = loader_cls(str(file_path))
        # LangChain loaders are sync; running ingestion in a thread keeps
        # the async use case from blocking the event loop on file I/O.
        raw_documents = await asyncio.to_thread(loader.load)

        if not raw_documents or not any(doc.page_content.strip() for doc in raw_documents):
            raise EmptyDocumentError(file_path.name)

        split_documents = self._splitter.split_documents(raw_documents)

        metadata = DocumentMetadata(
            source_name=file_path.name,
            document_type=document_type,
        )

        chunks = [
            DocumentChunk(
                content=split_doc.page_content,
                metadata=metadata,
                chunk_index=index,
            )
            for index, split_doc in enumerate(split_documents)
            if split_doc.page_content.strip()
        ]

        if not chunks:
            raise EmptyDocumentError(file_path.name)

        return IngestedDocument(metadata=metadata, chunks=chunks)
