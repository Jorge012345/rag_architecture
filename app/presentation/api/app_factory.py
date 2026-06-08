"""FastAPI application factory.

Assembling the app in a factory function (rather than module-level
globals in `main.py`) keeps startup concerns — settings loading,
directory creation, router registration, exception handler registration —
explicit, testable, and in one place.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI

from app.config import get_settings
from app.presentation.api.exception_handlers import register_exception_handlers
from app.presentation.api.routers import chat_router, documents_router, health_router

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Build and configure the FastAPI application instance."""
    settings = get_settings()
    settings.ensure_runtime_directories()

    app = FastAPI(
        title="RAG Backend Service",
        description=(
            "A provider-agnostic Retrieval-Augmented Generation backend. "
            "The active LLM and embedding providers are determined entirely "
            "by server-side configuration (.env) — see GET /health."
        ),
        version="0.1.0",
    )

    register_exception_handlers(app)

    app.include_router(health_router)
    app.include_router(documents_router)
    app.include_router(chat_router)

    logger.info(
        "RAG service starting | llm_provider=%s embedding_provider=%s",
        settings.llm_provider,
        settings.embedding_provider,
    )

    return app
