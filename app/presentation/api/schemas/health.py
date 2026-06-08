"""Response DTO for the health-check endpoint."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Reports service status and which AI providers are currently active.

    Surfacing the active provider names (never the API keys themselves)
    is a small but concrete demonstration of the provider-agnostic
    design: the running configuration is introspectable at runtime.
    """

    status: str = Field(default="ok", description="Overall service status.")
    llm_provider: str = Field(..., description="The currently configured LLM provider.")
    embedding_provider: str = Field(..., description="The currently configured embedding provider.")
