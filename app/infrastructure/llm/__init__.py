"""LLM provider adapters — concrete implementations of `LLMProviderPort`.

Each adapter wraps a specific vendor SDK (via LangChain chat model
wrappers) and translates to/from the neutral domain contract. This is
the ONLY package allowed to import `langchain_openai` / `langchain_anthropic`
/ `langchain_xai` for text generation.
"""

from app.infrastructure.llm.anthropic_adapter import AnthropicLLMAdapter
from app.infrastructure.llm.grok_adapter import GrokLLMAdapter
from app.infrastructure.llm.openai_adapter import OpenAILLMAdapter

__all__ = ["AnthropicLLMAdapter", "GrokLLMAdapter", "OpenAILLMAdapter"]
