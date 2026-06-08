"""Use case: answer a natural-language question using retrieval-augmented generation.

Orchestrates embedding the query -> retrieving relevant context from the
vector store -> generating a grounded answer, depending only on ports
(`EmbeddingProviderPort`, `VectorStorePort`, `LLMProviderPort`).

This is the canonical "RAG pipeline" expressed at the application layer:
notice it reads like a description of the business process, not like
code wired to any particular vendor's API.
"""

from __future__ import annotations

from app.domain.entities import Answer, Query
from app.domain.ports import EmbeddingProviderPort, LLMProviderPort, VectorStorePort


class AnswerQuestionUseCase:
    """Coordinates the retrieve-then-generate RAG flow.

    To switch from OpenAI to Anthropic for generation (or from OpenAI to
    Voyage for embeddings), only the adapters injected at construction
    time change — this orchestration is identical either way.
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProviderPort,
        vector_store: VectorStorePort,
        llm_provider: LLMProviderPort,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._llm_provider = llm_provider

    async def execute(self, query: Query) -> Answer:
        """Retrieve grounding context for `query` and generate an answer.

        Args:
            query: The user's natural-language question and retrieval
                parameters (e.g. how many chunks to retrieve).

        Returns:
            An `Answer` containing the generated text and the chunks
            that were used to ground it (for citation/transparency).
        """
        query_embedding = await self._embedding_provider.embed_query(query.text)

        retrieved_chunks = await self._vector_store.similarity_search(
            query_embedding, top_k=query.top_k
        )

        answer_text = await self._llm_provider.generate_answer(query.text, retrieved_chunks)

        return Answer(text=answer_text, sources=retrieved_chunks)
