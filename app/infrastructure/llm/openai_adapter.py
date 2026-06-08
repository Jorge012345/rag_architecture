"""OpenAI implementation of `LLMProviderPort`.

This module is the ONLY place in the codebase (besides its Anthropic
counterpart) allowed to import `langchain_openai` / `openai` for text
generation. It translates between the neutral domain contract
(`generate_answer(question, context_chunks) -> str`) and OpenAI's
chat-completions shape via LangChain's `ChatOpenAI` wrapper.

To swap providers, nothing here needs to change in the application —
only the factory registration (see `app.infrastructure.factories.llm_factory`)
decides whether this adapter or `AnthropicLLMAdapter` gets instantiated,
based purely on `Settings.llm_provider`.
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.domain.entities import RetrievedChunk
from app.domain.exceptions import AnswerGenerationError
from app.infrastructure.llm.prompt import build_user_prompt

logger = logging.getLogger(__name__)


class OpenAILLMAdapter:
    """Adapts OpenAI chat models (via LangChain's `ChatOpenAI`) to `LLMProviderPort`."""

    def __init__(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> None:
        """Construct the adapter with explicit, provider-specific configuration.

        All provider-specific values (key, model, sampling parameters,
        and the system prompt) are passed in by the factory, which is the
        only code that reads `Settings`. This keeps the adapter trivially
        testable by constructing it with fake values, and keeps the
        grounding/"don't know" behavior defined once in
        `Settings.rag_system_prompt` rather than hardcoded per adapter.
        """
        self._system_prompt = system_prompt
        self._client = ChatOpenAI(
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_output_tokens,
        )

    async def generate_answer(self, question: str, context_chunks: list[RetrievedChunk]) -> str:
        """See `LLMProviderPort.generate_answer`."""
        messages = [
            SystemMessage(content=self._system_prompt),
            HumanMessage(content=build_user_prompt(question, context_chunks)),
        ]

        try:
            response = await self._client.ainvoke(messages)
        except Exception as exc:  # noqa: BLE001 - intentionally broad: SDK exceptions vary
            logger.exception("OpenAI completion request failed")
            raise AnswerGenerationError(str(exc)) from exc

        content = response.content
        if isinstance(content, list):
            # ChatOpenAI may return content as a list of parts; join text parts.
            content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)

        if not content or not content.strip():
            raise AnswerGenerationError("OpenAI returned an empty completion")

        return content.strip()
