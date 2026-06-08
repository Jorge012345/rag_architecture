---
name: project-001-rag-architecture
description: Layout, ports, factories, and provider-swap mechanism for the project_001 RAG backend (FastAPI + LangChain + ChromaDB)
metadata:
  type: project
---

project_001 is a green-field RAG backend scaffolded 2026-06-07: FastAPI +
LangChain + ChromaDB, Clean Architecture, with a hard non-negotiable
requirement that the AI provider be swappable via `.env` alone (user
restated this emphatically — prioritize this abstraction over features).

**Why:** The user's explicit goal is "ready to change AI provider at any
moment" — e.g. OpenAI <-> Anthropic for LLM, OpenAI <-> Voyage for embeddings.
This shaped every layering decision below.

**How to apply:** When extending this project, preserve these exact seams —
do not let any provider SDK or LangChain type leak past `app/infrastructure/`.

## Layout (under `app/`)
- `domain/entities/` — `Document`, `DocumentChunk`, `DocumentMetadata`,
  `DocumentType`, `IngestedDocument`, `EmbeddingVector`, `Query`,
  `RetrievedChunk`, `Answer` (frozen dataclasses, zero deps)
- `domain/ports/` — `LLMProviderPort`, `EmbeddingProviderPort`,
  `VectorStorePort`, `DocumentLoaderPort` (all `Protocol`, `runtime_checkable`)
- `domain/exceptions/` — `DomainError` + subtypes incl.
  `ProviderConfigurationError`, `AnswerGenerationError`,
  `EmbeddingGenerationError`, `VectorStoreError`, `UnsupportedDocumentTypeError`
- `application/use_cases/` — `IngestDocumentUseCase`, `AnswerQuestionUseCase`
  (constructor-injected with ports only)
- `infrastructure/llm/` — `OpenAILLMAdapter`, `AnthropicLLMAdapter` (wrap
  LangChain `ChatOpenAI`/`ChatAnthropic`), shared `prompt.py` builder
- `infrastructure/embeddings/` — `OpenAIEmbeddingAdapter`,
  `VoyageEmbeddingAdapter` (Voyage chosen as 2nd embeddings provider because
  Anthropic has no embeddings API — this was specified by the user)
- `infrastructure/vector_store/` — `ChromaVectorStoreAdapter` (persistent
  Chroma client; normalizes cosine distance -> `relevance_score` in [0,1],
  higher = better, BEFORE crossing the port boundary)
- `infrastructure/document_loaders/` — `LangChainDocumentLoader` (PyPDFLoader/
  TextLoader/UnstructuredMarkdownLoader + RecursiveCharacterTextSplitter) and
  `detect_document_type()` (extension -> `DocumentType` mapping)
- `infrastructure/factories/` — THE provider switchboards:
  `llm_factory.create_llm_provider()`, `embedding_factory.create_embedding_provider()`
  (each a `dict[str, Callable[[Settings], Port]]` registry keyed by the
  provider name string from `.env`), plus `component_factory` for vector
  store / document loader / use-case assembly
- `presentation/api/` — `routers/{documents,chat,health}.py`,
  `schemas/{documents,chat,health}.py` (DTOs separate from entities, mapped
  via `from_*` classmethods), `dependencies/providers.py` (FastAPI `Depends`
  wiring — the HTTP composition root; uses module-level `lru_cache` on
  zero-arg builder functions since `Settings`/`BaseSettings` is unhashable),
  `app_factory.create_app()`, `exception_handlers.py`
- `config/settings.py` — `Settings(BaseSettings)` + cached `get_settings()`;
  SINGLE source of truth for `llm_provider`/`embedding_provider`
  (`Literal["openai","anthropic"]` / `Literal["openai","voyage"]`), all API
  keys (`SecretStr`), model names, chunk_size/overlap, retrieval_top_k, Chroma
  persist dir/collection name
- `app/main.py` — trivial ASGI entrypoint, all assembly in `app_factory`

## Provider-swap mechanism (end to end)
1. User edits `.env`: `LLM_PROVIDER=anthropic` / `EMBEDDING_PROVIDER=voyage`
   (plus corresponding API keys)
2. Restart `uvicorn` — `Settings` re-reads `.env`
3. Factory registry dict lookup returns the matching `_build_*` function
4. FastAPI DI (`get_llm_provider`/`get_embedding_provider`, cached via
   `lru_cache` on zero-arg wrappers) serves the new adapter everywhere
5. `GET /health` reflects `llm_provider`/`embedding_provider` immediately —
   useful smoke test after a swap

This was verified live: booted with openai/openai, edited `.env` to
anthropic/voyage, rebooted, `/health` returned
`{"llm_provider":"anthropic","embedding_provider":"voyage"}` — zero code
changes.

## Conventions / decisions worth knowing
- Ports are `Protocol` (structural typing), not `ABC` — adapters don't need
  to inherit from a base, can also extend LangChain wrapper classes freely
- `relevance_score` convention: always normalized, higher = more relevant,
  regardless of the underlying vector DB's native metric (translation happens
  inside the vector store adapter, never upstream)
- Chunking defaults: chunk_size=1000, chunk_overlap=200 chars
  (RecursiveCharacterTextSplitter), configurable via `.env`
- Default models: `gpt-4o-mini` (OpenAI LLM), `text-embedding-3-small`
  (OpenAI embeddings), `claude-sonnet-4-5` (Anthropic), `voyage-3` (Voyage)
- Supported ingestion formats: PDF, TXT, Markdown (`.md`/`.markdown`)
- Tests: `tests/unit/application/` (use cases against hand-written fakes,
  not mocks), `tests/unit/domain/test_provider_factories.py` (proves factory
  registry swap behavior using real `Settings(_env_file=None, ...)` with
  placeholder keys — no network calls since adapter `__init__` only builds
  SDK client objects, doesn't call them)
- `pytest.ini` sets `asyncio_mode = auto` for pytest-asyncio
- venv at `.venv/`, deps in `requirements.txt`, run via
  `uvicorn app.main:app --reload`

See [[rag-provider-agnostic-requirement]] for the broader requirement context.
