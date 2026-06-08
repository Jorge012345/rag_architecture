"""Helper to map an uploaded file's extension to a domain `DocumentType`.

This is a small infrastructure-level concern (file extensions are a
filesystem/transport detail) that keeps `DocumentType` resolution out of
both the API layer (which only knows about uploaded filenames) and the
domain (which should not need to know about ".pdf" strings).
"""

from __future__ import annotations

from pathlib import Path

from app.domain.entities import DocumentType
from app.domain.exceptions import UnsupportedDocumentTypeError

_EXTENSION_MAP: dict[str, DocumentType] = {
    ".pdf": DocumentType.PDF,
    ".txt": DocumentType.TXT,
    ".md": DocumentType.MARKDOWN,
    ".markdown": DocumentType.MARKDOWN,
}


def detect_document_type(filename: str) -> DocumentType:
    """Resolve a `DocumentType` from a filename's extension.

    Args:
        filename: The original uploaded filename (e.g. "report.pdf").

    Returns:
        The matching `DocumentType`.

    Raises:
        app.domain.exceptions.UnsupportedDocumentTypeError: If the
            extension has no known mapping.
    """
    suffix = Path(filename).suffix.lower()
    document_type = _EXTENSION_MAP.get(suffix)
    if document_type is None:
        raise UnsupportedDocumentTypeError(suffix or filename)
    return document_type
