"""Shared RAG user-prompt construction, reused by every LLM adapter.

Centralizing this here means every provider assembles the "context +
question" turn identically. Behavioral instructions — grounding rules,
citation style, and crucially how to respond when the answer isn't in the
retrieved context — deliberately do NOT live here: they live in the
configurable `Settings.rag_system_prompt` (see `app.config.settings`,
`DEFAULT_RAG_SYSTEM_PROMPT`), sent as the `SystemMessage`. Keeping that
behavioral contract in exactly one, `.env`-overridable place avoids two
templates silently drifting apart or giving the model conflicting rules.

This function only formats *what was retrieved* — the structural part —
and is intentionally free of instructive language.
"""

from __future__ import annotations

from app.domain.entities import RetrievedChunk


def build_user_prompt(question: str, context_chunks: list[RetrievedChunk]) -> str:
    """Build the user-facing prompt combining retrieved context and the question.

    Args:
        question: The user's natural-language question.
        context_chunks: Retrieved passages to ground the answer in. May
            be empty — the model is told plainly that nothing was
            retrieved and relies on `Settings.rag_system_prompt` (rule 2,
            in the default template) to respond appropriately.

    Returns:
        A single string suitable for use as the "user" turn for any
        chat-based LLM provider.
    """
    if not context_chunks:
        return (
            "No passages were retrieved from the knowledge base for this "
            f"question.\n\nQuestion: {question}"
        )

    formatted_context = "\n\n".join(
        f"[Source: {chunk.source_name}]\n{chunk.content}" for chunk in context_chunks
    )

    return (
        f"--- Retrieved context ---\n{formatted_context}\n--- End of context ---\n\n"
        f"Question: {question}"
    )
