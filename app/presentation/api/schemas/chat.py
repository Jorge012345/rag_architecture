"""Request/response DTOs for the question-answering (RAG) endpoint."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.domain.entities import Answer


class AskRequest(BaseModel):
    """A user's natural-language question, with optional retrieval tuning."""

    question: str = Field(..., min_length=1, description="The natural-language question to ask.")
    top_k: int | None = Field(
        default=None,
        gt=0,
        description=(
            "How many chunks to retrieve as context. "
            "Defaults to the server-configured `RETRIEVAL_TOP_K` if omitted."
        ),
    )


class SourceChunk(BaseModel):
    """A single piece of evidence that grounded the generated answer."""

    source_name: str = Field(..., description="Name of the originating document.")
    content: str = Field(..., description="The retrieved passage's text.")
    relevance_score: float = Field(..., description="Normalized similarity score (higher = more relevant).")


class AskResponse(BaseModel):
    """The generated answer, together with the sources that grounded it."""

    answer: str = Field(..., description="The generated natural-language answer.")
    sources: list[SourceChunk] = Field(
        default_factory=list, description="Retrieved passages used to ground the answer."
    )

    @classmethod
    def from_answer(cls, answer: Answer) -> "AskResponse":
        """Map the domain `Answer` entity to this API response DTO."""
        return cls(
            answer=answer.text,
            sources=[
                SourceChunk(
                    source_name=chunk.source_name,
                    content=chunk.content,
                    relevance_score=chunk.relevance_score,
                )
                for chunk in answer.sources
            ],
        )
