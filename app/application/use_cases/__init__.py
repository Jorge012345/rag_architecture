"""Application use cases — orchestrate domain ports to fulfill business goals.

Every use case in this package depends exclusively on the abstract ports
defined in `app.domain.ports`. They must never import a provider SDK,
LangChain, ChromaDB, or FastAPI.
"""

from app.application.use_cases.answer_question import AnswerQuestionUseCase
from app.application.use_cases.ingest_document import (
    IngestDocumentResult,
    IngestDocumentUseCase,
)

__all__ = [
    "AnswerQuestionUseCase",
    "IngestDocumentResult",
    "IngestDocumentUseCase",
]
