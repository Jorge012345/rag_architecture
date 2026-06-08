"""Router for document ingestion endpoints.

Handlers here are intentionally thin: validate the upload, persist it to
disk, detect its type, and delegate everything else to
`IngestDocumentUseCase` via dependency injection. No business logic, no
provider SDK, no LangChain/Chroma type appears in this file.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, status

from app.domain.exceptions import DomainError, UnsupportedDocumentTypeError
from app.infrastructure.document_loaders import detect_document_type
from app.presentation.api.dependencies import IngestUseCaseDep, SettingsDep
from app.presentation.api.schemas import IngestResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

_SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md", ".markdown")


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest a document into the knowledge base",
)
async def ingest_document(
    file: UploadFile,
    settings: SettingsDep,
    use_case: IngestUseCaseDep,
) -> IngestResponse:
    """Accept an uploaded file, persist it, and run it through the RAG ingestion pipeline.

    Supported formats: PDF (`.pdf`), plain text (`.txt`), and Markdown
    (`.md`/`.markdown`). The file is chunked, embedded via the
    configured embedding provider, and stored in the vector store.
    """
    if not file.filename:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Uploaded file has no filename")

    try:
        document_type = detect_document_type(file.filename)
    except UnsupportedDocumentTypeError as exc:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"{exc} — supported extensions are: {', '.join(_SUPPORTED_EXTENSIONS)}"
            ),
        ) from exc

    destination = await _persist_upload(file, settings.upload_directory)

    try:
        result = await use_case.execute(destination, document_type)
    except DomainError as exc:
        logger.warning("Ingestion failed for '%s': %s", file.filename, exc)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    return IngestResponse.from_result(result)


async def _persist_upload(file: UploadFile, upload_directory: Path) -> Path:
    """Stream the uploaded file to disk under a collision-safe name.

    A random prefix avoids overwriting same-named uploads while
    preserving the original filename (and therefore extension and
    display name) for downstream type detection and source attribution.
    """
    safe_name = f"{uuid.uuid4().hex}_{Path(file.filename).name}"
    destination = upload_directory / safe_name

    try:
        contents = await file.read()
        destination.write_bytes(contents)
    finally:
        await file.close()

    return destination
