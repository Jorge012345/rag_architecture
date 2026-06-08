"""Domain entities representing source documents and their chunks.

These are plain dataclasses with zero dependency on any framework, SDK,
or persistence technology. They express *what a document is* to the
business, not how it is loaded, embedded, or stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from uuid import uuid4


class DocumentType(str, Enum):
    """Supported source document formats for ingestion."""

    PDF = "pdf"
    TXT = "txt"
    MARKDOWN = "markdown"


@dataclass(frozen=True)
class DocumentMetadata:
    """Descriptive, provider-neutral information about a source document."""

    source_name: str
    document_type: DocumentType
    extra: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DocumentChunk:
    """A single chunk of text produced by splitting a source document.

    `chunk_id` is generated in the domain so the rest of the system can
    refer to a chunk before it is ever embedded or persisted anywhere.
    """

    content: str
    metadata: DocumentMetadata
    chunk_index: int
    chunk_id: str = field(default_factory=lambda: str(uuid4()))


@dataclass(frozen=True)
class IngestedDocument:
    """The result of ingesting a source document: its chunks, ready for embedding."""

    metadata: DocumentMetadata
    chunks: list[DocumentChunk]

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)
