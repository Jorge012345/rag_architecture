"""FastAPI dependency-injection wiring — the HTTP composition root.

Route handlers depend on the `*Dep` type aliases exported here; they
never construct infrastructure objects or read `Settings` directly.
"""

from app.presentation.api.dependencies.providers import (
    AnswerUseCaseDep,
    EmbeddingProviderDep,
    IngestUseCaseDep,
    LLMProviderDep,
    SettingsDep,
    VectorStoreDep,
)

__all__ = [
    "AnswerUseCaseDep",
    "EmbeddingProviderDep",
    "IngestUseCaseDep",
    "LLMProviderDep",
    "SettingsDep",
    "VectorStoreDep",
]
