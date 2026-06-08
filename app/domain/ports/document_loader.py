"""Port (abstract interface) for loading and chunking source documents.

Wrapping LangChain's document loaders and text splitters behind this
port means LangChain types never leak into the application layer — the
use case asks for an `IngestedDocument` and gets one, regardless of
whether the implementation behind the scenes uses `PyPDFLoader`,
`UnstructuredMarkdownLoader`, a hand-rolled parser, or something else
entirely in the future.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from app.domain.entities import DocumentType, IngestedDocument


@runtime_checkable
class DocumentLoaderPort(Protocol):
    """What the application needs to turn a source file into chunks."""

    def supports(self, document_type: DocumentType) -> bool:
        """Whether this loader can handle the given document type."""
        ...

    async def load_and_split(self, file_path: Path, document_type: DocumentType) -> IngestedDocument:
        """Load a source file and split it into chunks ready for embedding.

        Args:
            file_path: Filesystem path to the source document.
            document_type: The detected/declared type of the document.

        Returns:
            An `IngestedDocument` containing the chunked content.

        Raises:
            app.domain.exceptions.UnsupportedDocumentTypeError: If
                `document_type` is not supported by this loader.
            app.domain.exceptions.EmptyDocumentError: If the document
                yields no usable text.
        """
        ...
