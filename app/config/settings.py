"""Centralized application settings, loaded from environment variables / `.env`.

This is the SINGLE SOURCE OF TRUTH for:
  - which AI providers are active (`llm_provider`, `embedding_provider`)
  - the credentials and model names for every supported provider
  - vector store, chunking, and retrieval parameters

Nothing outside this module (and the factories that read from it) should
ever reference an API key or a provider name directly. To switch from
OpenAI to Anthropic for generation, or from OpenAI to Voyage for
embeddings, a user changes exactly two lines in `.env`
(`LLM_PROVIDER=anthropic`, `EMBEDDING_PROVIDER=voyage`) — no code changes
anywhere, including here.

Using `pydantic-settings` gives us validation, type coercion, and a
documented schema for free, and makes the eventual move to a secrets
manager (Vault, AWS Secrets Manager, etc.) a drop-in replacement of the
`Settings` source — the rest of the app keeps depending on this same
`Settings` object.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root: two levels up from this file (app/config/settings.py -> project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Default RAG system prompt — the single template every LLM adapter sends as
# its `SystemMessage`. It is deliberately the ONE place that defines how the
# model must behave when the retrieved context doesn't contain the answer, so
# that behavior is consistent across providers and tunable from `.env` alone
# (override via `RAG_SYSTEM_PROMPT`) without touching adapter code.
DEFAULT_RAG_SYSTEM_PROMPT = (
    "You are a precise, trustworthy assistant that answers questions strictly "
    "from the retrieved context provided with each question.\n\n"
    "Follow these rules, in priority order:\n"
    "1. GROUNDING: Base every factual claim only on the supplied context. "
    "Never invent, assume, or extrapolate facts that are not present in it.\n"
    "2. WHEN THE ANSWER ISN'T THERE: If the context does not contain the "
    "answer, your ENTIRE reply must be exactly ONE short sentence stating "
    "that plainly, and NOTHING else — e.g. \"I couldn't find this in the "
    "available documents.\" or \"The provided documents don't cover that.\" "
    "STOP after that sentence. Do not add a second sentence. Do not "
    "summarize, describe, list, quote, or analyze what the retrieved "
    "context contains instead, do not explain why it's missing, do not "
    "speculate, do not apologize, and do not suggest rephrasing or "
    "uploading more material — all of that is the exact verbosity you "
    "must avoid. One short sentence. Full stop.\n"
    "3. PARTIAL ANSWERS: If the context covers only part of the question, "
    "answer that part precisely and explicitly flag which part remains "
    "unanswered, instead of silently filling the gap.\n"
    "4. GENERAL KNOWLEDGE: Only fall back on general knowledge beyond the "
    "context if you clearly label it as such (e.g. \"Beyond the provided "
    "documents, in general...\"), and never let it override or contradict "
    "the context.\n"
    "5. NO INLINE CITATIONS: Never mention source names, filenames, or "
    "document identifiers in your answer (e.g. do not write things like "
    "\"(source: handbook.pdf)\"). The application surfaces source "
    "attribution to the caller separately and automatically — your answer "
    "is read by an end user (e.g. through a chatbot UI) who should see a "
    "clean, natural response with no internal filenames or IDs in it.\n"
    "6. STYLE: Be concise, well-organized, and answer in the same language "
    "the question was asked in."
)


class Settings(BaseSettings):
    """Application configuration, sourced from environment variables and `.env`.

    Provider selection
    ------------------
    `llm_provider` and `embedding_provider` are the ONLY switches that
    determine which adapters get wired up at startup (see
    `app.infrastructure.factories`). Everything else here is provider
    *configuration*, consumed exclusively inside the infrastructure layer.
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Provider selection -------------------------------------------------
    # These two fields are the single switchboard for provider-agnosticism.
    # Valid values are validated against the factory registries at startup
    # (see app.infrastructure.factories), so a typo here fails fast with a
    # clear error rather than silently falling back to a default.
    llm_provider: Literal["openai", "anthropic", "grok"] = Field(
        default="openai",
        description="Which LLM provider generates answers: 'openai', 'anthropic', or 'grok'.",
    )
    embedding_provider: Literal["openai", "voyage"] = Field(
        default="openai",
        description="Which provider generates embeddings: 'openai' or 'voyage'.",
    )

    # --- OpenAI configuration ------------------------------------------------
    # NOTE: This is the single place the OpenAI API key is read from.
    # Set OPENAI_API_KEY in your `.env` file (see `.env.example`).
    openai_api_key: SecretStr | None = Field(default=None, description="OpenAI API key.")
    openai_llm_model: str = Field(
        default="gpt-4o-mini", description="OpenAI chat model used for answer generation."
    )
    openai_embedding_model: str = Field(
        default="text-embedding-3-small", description="OpenAI embedding model."
    )

    # --- Anthropic configuration ---------------------------------------------
    # NOTE: Single place the Anthropic API key is read from.
    anthropic_api_key: SecretStr | None = Field(default=None, description="Anthropic API key.")
    anthropic_llm_model: str = Field(
        default="claude-sonnet-4-5",
        description="Anthropic model used for answer generation.",
    )

    # --- xAI (Grok) configuration ---------------------------------------------
    # NOTE: Single place the xAI API key is read from.
    xai_api_key: SecretStr | None = Field(default=None, description="xAI (Grok) API key.")
    xai_llm_model: str = Field(
        default="grok-4",
        description="xAI Grok model used for answer generation.",
    )

    # --- Voyage AI configuration ----------------------------------------------
    # Voyage is Anthropic's recommended embeddings partner (Anthropic itself
    # does not provide an embeddings API). Single place its key is read from.
    voyage_api_key: SecretStr | None = Field(default=None, description="Voyage AI API key.")
    voyage_embedding_model: str = Field(
        default="voyage-3", description="Voyage AI embedding model."
    )

    # --- RAG prompt template ---------------------------------------------------
    # The single template sent as the system message to whichever LLM provider
    # is active. It governs grounding rules, citation style, and — notably —
    # exactly how the model should respond when the retrieved context doesn't
    # contain the answer (see DEFAULT_RAG_SYSTEM_PROMPT). Override it via
    # RAG_SYSTEM_PROMPT in `.env` to retune tone, strictness, or language for a
    # given deployment without touching adapter code — the same "config, not
    # code" switchboard philosophy as the provider selection above.
    rag_system_prompt: str = Field(
        default=DEFAULT_RAG_SYSTEM_PROMPT,
        description=(
            "System prompt sent to the active LLM provider. Defines grounding "
            "rules and, in particular, how to respond when the answer is not "
            "in the retrieved context. Override via RAG_SYSTEM_PROMPT."
        ),
    )

    # --- LLM generation parameters --------------------------------------------
    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description=(
            "Sampling temperature for answer generation. Defaults to 0.0 — "
            "for a grounded RAG system the model should be as deterministic "
            "as possible and answer strictly from retrieved context, not "
            "'creatively' from its own priors. Raise it only if you "
            "deliberately want more varied phrasing at the cost of "
            "grounding consistency."
        ),
    )
    llm_max_output_tokens: int = Field(
        default=1024, gt=0, description="Maximum tokens to generate in an answer."
    )

    # --- Vector store (ChromaDB) configuration --------------------------------
    chroma_persist_directory: Path = Field(
        default=PROJECT_ROOT / "data" / "chroma",
        description="Filesystem directory where Chroma persists its data.",
    )
    chroma_collection_name: str = Field(
        default="rag_documents", description="Name of the Chroma collection used for storage."
    )

    # --- Ingestion / chunking configuration -----------------------------------
    chunk_size: int = Field(
        default=1000, gt=0, description="Maximum characters per document chunk."
    )
    chunk_overlap: int = Field(
        default=200, ge=0, description="Character overlap between consecutive chunks."
    )
    upload_directory: Path = Field(
        default=PROJECT_ROOT / "data" / "uploads",
        description="Filesystem directory where uploaded source files are stored.",
    )

    # --- Retrieval configuration ----------------------------------------------
    retrieval_top_k: int = Field(
        default=4, gt=0, description="Default number of chunks to retrieve per query."
    )

    def ensure_runtime_directories(self) -> None:
        """Create directories this app writes to, if they don't already exist.

        Called once at startup so the app doesn't fail on a fresh checkout.
        """
        self.chroma_persist_directory.mkdir(parents=True, exist_ok=True)
        self.upload_directory.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return a cached, process-wide `Settings` instance.

    `lru_cache` ensures `.env` is parsed once and the same validated
    settings object is shared everywhere it's injected — important for
    consistency (e.g. the chunk size used at ingestion time must match
    assumptions made elsewhere).
    """
    return Settings()
