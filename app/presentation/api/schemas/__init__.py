"""Pydantic request/response DTOs for the HTTP API.

These are deliberately separate from domain entities — they describe
the wire format of the API, not business concepts. Mapping between the
two happens via `from_*` classmethods on the response models.
"""

from app.presentation.api.schemas.chat import AskRequest, AskResponse, SourceChunk
from app.presentation.api.schemas.documents import IngestResponse
from app.presentation.api.schemas.health import HealthResponse

__all__ = [
    "AskRequest",
    "AskResponse",
    "HealthResponse",
    "IngestResponse",
    "SourceChunk",
]
