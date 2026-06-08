"""Router for the health-check endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.presentation.api.dependencies import SettingsDep
from app.presentation.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health and active providers")
async def health_check(settings: SettingsDep) -> HealthResponse:
    """Report service status and which AI providers are currently configured.

    Useful for confirming — without leaking secrets — that a provider
    swap performed via `.env` took effect after a restart.
    """
    return HealthResponse(
        status="ok",
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
    )
