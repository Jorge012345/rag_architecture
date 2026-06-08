"""Domain entities for the question-answering (retrieval + generation) flow."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Query:
    """A natural-language question posed by a user."""

    text: str
    top_k: int = 4


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk of content retrieved from the vector store for a query.

    `relevance_score` is a normalized, provider-neutral similarity
    measure (higher means more relevant). Concrete vector store adapters
    are responsible for translating their native distance/score metrics
    into this convention before returning results across the port
    boundary.
    """

    content: str
    source_name: str
    relevance_score: float
    chunk_id: str | None = None


@dataclass(frozen=True)
class Answer:
    """A generated answer along with the evidence that grounded it."""

    text: str
    sources: list[RetrievedChunk] = field(default_factory=list)
