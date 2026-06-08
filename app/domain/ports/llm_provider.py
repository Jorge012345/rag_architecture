"""Port (abstract interface) for text-generation AI providers.

This is THE seam that makes the system provider-agnostic on the
generation side. The application layer depends only on this `Protocol`
— never on `openai`, `anthropic`, or any other SDK. Concrete adapters
(e.g. `OpenAILLMAdapter`, `AnthropicLLMAdapter`) live in
`app.infrastructure.llm` and implement this contract by translating
to/from their respective SDKs.

Why a `Protocol` instead of an `ABC`?
Protocols give us structural typing — an adapter is considered a valid
`LLMProviderPort` simply by having a matching `async def generate_answer`
method, with no need to inherit from a base class. This keeps adapters
free to also inherit from LangChain base classes, SDK clients, etc.,
without diamond-inheritance concerns.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.domain.entities import RetrievedChunk


@runtime_checkable
class LLMProviderPort(Protocol):
    """What the application needs from a text-generation provider.

    Note the method is expressed entirely in domain vocabulary:
    a question, some grounding context, and the resulting answer text.
    There is no mention of "chat completions", "messages", "system
    prompts", or any other provider-specific concept — adapters are
    responsible for translating this neutral contract into whatever
    shape their SDK requires.
    """

    async def generate_answer(self, question: str, context_chunks: list[RetrievedChunk]) -> str:
        """Generate a natural-language answer to `question` grounded in `context_chunks`.

        Args:
            question: The user's natural-language question.
            context_chunks: Retrieved passages that should ground the answer.
                May be empty, in which case the provider should answer from
                its own knowledge (or state that it cannot answer, depending
                on the adapter's prompting strategy).

        Returns:
            The generated answer as plain text.

        Raises:
            app.domain.exceptions.AnswerGenerationError: If the underlying
                provider fails to produce a completion. Adapters must catch
                SDK-specific exceptions and re-raise as this domain error.
        """
        ...
