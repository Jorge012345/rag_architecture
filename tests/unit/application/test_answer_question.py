"""Unit tests for `AnswerQuestionUseCase`, exercised entirely against fake ports.

These tests demonstrate the central architectural promise: the RAG
orchestration logic (embed -> retrieve -> generate) can be fully tested
without OpenAI, Anthropic, Voyage, or Chroma ever entering the picture.
Swap any fake for a real adapter in production and the use case behaves
identically, because it only ever spoke to the port's contract.
"""

from __future__ import annotations

import pytest

from app.application.use_cases import AnswerQuestionUseCase
from app.domain.entities import EmbeddingVector, Query, RetrievedChunk


class FakeEmbeddingProvider:
    def __init__(self) -> None:
        self.embedded_queries: list[str] = []

    @property
    def dimensions(self) -> int:
        return 3

    async def embed_documents(self, texts):
        return [EmbeddingVector(values=(0.0, 0.0, 0.0), source_text=t) for t in texts]

    async def embed_query(self, text: str) -> EmbeddingVector:
        self.embedded_queries.append(text)
        return EmbeddingVector(values=(0.5, 0.5, 0.5), source_text=text)


class FakeVectorStore:
    def __init__(self, results: list[RetrievedChunk]) -> None:
        self._results = results
        self.search_calls: list[tuple[EmbeddingVector, int]] = []

    async def add_chunks(self, chunks, embeddings) -> None:
        raise AssertionError("add_chunks should not be called during answering")

    async def similarity_search(self, query_embedding, top_k):
        self.search_calls.append((query_embedding, top_k))
        return self._results


class FakeLLMProvider:
    def __init__(self, answer_text: str) -> None:
        self._answer_text = answer_text
        self.received_questions: list[str] = []
        self.received_context: list[list[RetrievedChunk]] = []

    async def generate_answer(self, question: str, context_chunks: list[RetrievedChunk]) -> str:
        self.received_questions.append(question)
        self.received_context.append(context_chunks)
        return self._answer_text


@pytest.mark.asyncio
async def test_execute_retrieves_context_and_grounds_answer() -> None:
    retrieved = [
        RetrievedChunk(content="Paris is the capital of France.", source_name="geo.txt", relevance_score=0.9),
        RetrievedChunk(content="France is in Western Europe.", source_name="geo.txt", relevance_score=0.7),
    ]
    embedder = FakeEmbeddingProvider()
    vector_store = FakeVectorStore(retrieved)
    llm = FakeLLMProvider(answer_text="Paris is the capital of France.")

    use_case = AnswerQuestionUseCase(
        embedding_provider=embedder, vector_store=vector_store, llm_provider=llm
    )

    answer = await use_case.execute(Query(text="What is the capital of France?", top_k=2))

    # The query was embedded exactly once, with the original question text.
    assert embedder.embedded_queries == ["What is the capital of France?"]

    # The vector store was searched with that embedding and the requested top_k.
    assert len(vector_store.search_calls) == 1
    _, top_k = vector_store.search_calls[0]
    assert top_k == 2

    # The LLM received the original question and exactly the retrieved chunks.
    assert llm.received_questions == ["What is the capital of France?"]
    assert llm.received_context == [retrieved]

    # The resulting Answer carries both the generated text and its sources.
    assert answer.text == "Paris is the capital of France."
    assert answer.sources == retrieved


@pytest.mark.asyncio
async def test_execute_still_generates_answer_when_no_context_found() -> None:
    embedder = FakeEmbeddingProvider()
    vector_store = FakeVectorStore(results=[])
    llm = FakeLLMProvider(answer_text="I don't have information about that.")

    use_case = AnswerQuestionUseCase(
        embedding_provider=embedder, vector_store=vector_store, llm_provider=llm
    )

    answer = await use_case.execute(Query(text="What is the airspeed of a swallow?", top_k=4))

    assert answer.sources == []
    assert llm.received_context == [[]]
    assert answer.text == "I don't have information about that."
