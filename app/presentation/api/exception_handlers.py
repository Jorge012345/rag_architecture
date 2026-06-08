"""Centralized mapping of domain/application exceptions to HTTP responses.

Route handlers may still catch specific `DomainError` subtypes when they
want fine-grained status codes (see `routers/documents.py` and
`routers/chat.py`). This module is the safety net for anything that
escapes a handler unhandled — e.g. a `ProviderConfigurationError` raised
during dependency resolution, before a route's own try/except can run.

Mapping exceptions here (rather than letting framework defaults leak
provider-specific stack traces to clients) keeps the HTTP boundary clean
and provider-agnostic from the client's point of view.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.domain.exceptions import DomainError, ProviderConfigurationError

logger = logging.getLogger(__name__)


async def _provider_configuration_error_handler(
    request: Request, exc: ProviderConfigurationError
) -> JSONResponse:
    logger.error("Provider configuration error: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "AI provider is misconfigured. Check server-side .env settings."},
    )


async def _domain_error_handler(request: Request, exc: DomainError) -> JSONResponse:
    logger.warning("Unhandled domain error: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc)},
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach domain-exception handlers to the FastAPI app.

    Order matters: more specific exception types must be registered
    so FastAPI can match them before the generic `DomainError` fallback.
    """
    app.add_exception_handler(ProviderConfigurationError, _provider_configuration_error_handler)
    app.add_exception_handler(DomainError, _domain_error_handler)
