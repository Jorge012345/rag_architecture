"""Request/response DTOs for the document ingestion endpoints.

These Pydantic models are intentionally distinct from domain entities
(`IngestedDocument`, `DocumentChunk`, ...). DTOs describe the wire
format of the HTTP API; domain entities describe business concepts.
Keeping them separate means the API's JSON shape can evolve (versioning,
renaming fields for clients, etc.) without forcing changes onto the
domain, and vice versa.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.application.use_cases import IngestDocumentResult


class IngestResponse(BaseModel):
    """Response returned after a document has been ingested."""

    source_name: str = Field(..., description="The original filename of the ingested document.")
    chunk_count: int = Field(..., description="Number of chunks the document was split into.")

    @classmethod
    def from_result(cls, result: IngestDocumentResult) -> "IngestResponse":
        """Map the use case's result entity to this API response DTO."""
        return cls(source_name=result.source_name, chunk_count=result.chunk_count)
