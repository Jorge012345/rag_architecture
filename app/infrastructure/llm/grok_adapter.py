"""xAI (Grok) implementation of `LLMProviderPort`.

This module is the ONLY place in the codebase allowed to import
`langchain_xai` / `xai_sdk`. It is a deliberate, parallel twin of
`OpenAILLMAdapter` and `AnthropicLLMAdapter` — same domain contract,
same shared prompt builder, different SDK underneath. Comparing the
three side by side is the clearest proof that the domain/application
layers are provider-agnostic: none of these files is referenced
anywhere outside `app.infrastructure`.
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_xai import ChatXAI

from app.domain.entities import RetrievedChunk
from app.domain.exceptions import AnswerGenerationError
from app.infrastructure.llm.prompt import build_user_prompt

logger = logging.getLogger(__name__)


class GrokLLMAdapter:
    """Adapts xAI's Grok models (via LangChain's `ChatXAI`) to `LLMProviderPort`."""

    def __init__(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> None:
        """Construct the adapter with explicit, provider-specific configuration.

        Mirrors `OpenAILLMAdapter.__init__` / `AnthropicLLMAdapter.__init__`
        intentionally: the factory treats all three adapters identically,
        passing in plain values read from `Settings` — including the
        system prompt, so the grounding/"don't know" behavior is defined
        once (`Settings.rag_system_prompt`) and shared by every provider.
        """
        self._system_prompt = system_prompt
        self._client = ChatXAI(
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
            logger.exception("Grok completion request failed")
            raise AnswerGenerationError(str(exc)) from exc

        content = response.content
        if isinstance(content, list):
            content = "".join(
                block.get("text", "") if isinstance(block, dict) else str(block) for block in content
            )

        if not content or not content.strip():
            raise AnswerGenerationError("Grok returned an empty completion")

        return content.strip()
