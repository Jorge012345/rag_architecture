"""Tests for the shared, structural RAG user-prompt builder.

`build_user_prompt` is intentionally free of behavioral instructions —
those live in the configurable `Settings.rag_system_prompt` (see
`test_provider_factories.py` for proof that it's wired into every
adapter). These tests pin down the structural contract: what the model
is told was retrieved (or wasn't), so the system prompt's "say so
plainly when the answer isn't there" rule has something concrete to
react to.
"""

from __future__ import annotations

from app.domain.entities import RetrievedChunk
from app.infrastructure.llm.prompt import build_user_prompt


def test_build_user_prompt_tells_the_model_nothing_was_retrieved_when_context_is_empty() -> None:
    prompt = build_user_prompt("What is the refund policy?", [])

    assert "No passages were retrieved from the knowledge base" in prompt
    assert "Question: What is the refund policy?" in prompt
    # Must not fabricate a context section when there is none to show.
    assert "Retrieved context" not in prompt


def test_build_user_prompt_includes_sources_and_content_when_context_is_present() -> None:
    chunks = [
        RetrievedChunk(content="Refunds are issued within 30 days.", source_name="policy.pdf", relevance_score=0.92),
        RetrievedChunk(content="Store credit is offered after 30 days.", source_name="faq.md", relevance_score=0.81),
    ]

    prompt = build_user_prompt("What is the refund policy?", chunks)

    assert "--- Retrieved context ---" in prompt
    assert "--- End of context ---" in prompt
    assert "[Source: policy.pdf]" in prompt
    assert "Refunds are issued within 30 days." in prompt
    assert "[Source: faq.md]" in prompt
    assert "Store credit is offered after 30 days." in prompt
    assert "Question: What is the refund policy?" in prompt
