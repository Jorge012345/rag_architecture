"""Domain entities for vector embeddings.

`EmbeddingVector` is a provider-neutral wrapper around a numeric vector.
No OpenAI/Voyage/Cohere-specific shapes or types leak in here — just the
concept of "a piece of text and the numbers that represent its meaning".
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingVector:
    """A single embedding vector and the text it was derived from.

    Keeping the source text alongside the vector makes the entity
    self-describing and simplifies persistence/debugging without
    requiring a round-trip to the originating provider.
    """

    values: tuple[float, ...]
    source_text: str

    @property
    def dimensions(self) -> int:
        return len(self.values)
