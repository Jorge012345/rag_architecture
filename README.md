# RAG Backend Service

A provider-agnostic Retrieval-Augmented Generation (RAG) backend built with
**FastAPI**, **LangChain**, and **ChromaDB**, structured according to **Clean
Architecture**.

The defining property of this codebase: **the AI provider is a configuration
choice, not an architectural commitment.** Switching from OpenAI to Anthropic
or Grok (for generation) or from OpenAI to Voyage AI (for embeddings) requires editing
two lines in `.env` — zero code changes anywhere, including the business logic.

---

## Architecture at a glance

```
app/
├── domain/            # Pure business entities + abstract ports (zero external deps)
│   ├── entities/      # Document, DocumentChunk, EmbeddingVector, Query, Answer, ...
│   ├── ports/         # LLMProviderPort, EmbeddingProviderPort, VectorStorePort, DocumentLoaderPort
│   └── exceptions/    # DomainError and subtypes (provider-neutral failure modes)
│
├── application/       # Use cases — orchestrate ports, depend only on `domain`
│   └── use_cases/     # IngestDocumentUseCase, AnswerQuestionUseCase
│
├── infrastructure/    # Concrete adapters — the ONLY layer allowed to import
│   │                  # provider SDKs (openai, anthropic, langchain_*, chromadb)
│   ├── llm/           # OpenAILLMAdapter, AnthropicLLMAdapter, GrokLLMAdapter
│   ├── embeddings/    # OpenAIEmbeddingAdapter, VoyageEmbeddingAdapter
│   ├── vector_store/  # ChromaVectorStoreAdapter
│   ├── document_loaders/  # LangChainDocumentLoader (PDF/TXT/Markdown)
│   └── factories/     # llm_factory, embedding_factory — THE provider switchboards
│
├── presentation/      # FastAPI routers, Pydantic DTOs, dependency-injection wiring
│   └── api/
│       ├── routers/       # documents.py, chat.py, health.py
│       ├── schemas/       # Request/response DTOs (separate from domain entities)
│       ├── dependencies/  # `Depends`-able providers — the HTTP composition root
│       └── app_factory.py # Builds and configures the FastAPI app
│
├── config/            # `Settings` (pydantic-settings) — the single source of truth
│                      # for provider selection, API keys, model names, chunking, etc.
└── main.py            # ASGI entrypoint: `uvicorn app.main:app`
```

**Dependency rule**: arrows point inward only.
`presentation → infrastructure → application → domain`. Domain has zero
external dependencies; application depends only on domain (via ports);
infrastructure implements those ports using provider SDKs; presentation wires
infrastructure into application through dependency injection.

---

## How the provider-swap mechanism works

This is the architectural heart of the project, so it's worth walking through
end to end.

### 1. Ports define *what*, never *how*

`app/domain/ports/llm_provider.py` declares:

```python
class LLMProviderPort(Protocol):
    async def generate_answer(self, question: str, context_chunks: list[RetrievedChunk]) -> str: ...
```

No mention of "chat completions", "messages", "system prompts" — just the
business capability the application needs. `EmbeddingProviderPort`,
`VectorStorePort`, and `DocumentLoaderPort` follow the same philosophy.

### 2. Adapters implement *how*, per vendor

- `app/infrastructure/llm/openai_adapter.py` → `OpenAILLMAdapter` wraps LangChain's `ChatOpenAI`
- `app/infrastructure/llm/anthropic_adapter.py` → `AnthropicLLMAdapter` wraps LangChain's `ChatAnthropic`
- `app/infrastructure/llm/grok_adapter.py` → `GrokLLMAdapter` wraps LangChain's `ChatXAI`
- `app/infrastructure/embeddings/openai_adapter.py` → `OpenAIEmbeddingAdapter` wraps `OpenAIEmbeddings`
- `app/infrastructure/embeddings/voyage_adapter.py` → `VoyageEmbeddingAdapter` wraps `VoyageAIEmbeddings`

Each translates the neutral port contract into its SDK's shape and translates
results/errors back into domain types (`EmbeddingVector`, `RetrievedChunk`,
`AnswerGenerationError`, ...). **These adapter modules are the only files in
the entire codebase allowed to import `langchain_openai`, `langchain_anthropic`,
`langchain_xai`, `langchain_voyageai`, or `chromadb`.**

### 3. Factories are the switchboards

`app/infrastructure/factories/llm_factory.py` and `embedding_factory.py` each
hold a small registry:

```python
_FACTORIES = {
    "openai": _build_openai,
    "anthropic": _build_anthropic,
    "grok": _build_grok,
}

def create_llm_provider(settings: Settings) -> LLMProviderPort:
    builder = _FACTORIES[settings.llm_provider]   # <-- the ENTIRE switch
    return builder(settings)
```

`settings.llm_provider` is a single string read from `.env`
(`LLM_PROVIDER=openai`, `LLM_PROVIDER=anthropic`, or `LLM_PROVIDER=grok`). The factory looks it up
in the registry and returns the matching adapter — fully constructed and
configured from `Settings` (API key, model name, temperature, ...).

### 4. Settings is the single source of truth

`app/config/settings.py` defines a `pydantic-settings` `Settings` class that
loads everything from `.env`:

```python
llm_provider: Literal["openai", "anthropic", "grok"] = "openai"
embedding_provider: Literal["openai", "voyage"] = "openai"
openai_api_key: SecretStr | None = None
anthropic_api_key: SecretStr | None = None
xai_api_key: SecretStr | None = None
voyage_api_key: SecretStr | None = None
# ... model names, temperature, chunking, retrieval params, etc.
```

This is the **one and only place** API keys are read from. To use a different
key, vendor, or model, you edit `.env` — never source code.

### 5. FastAPI wires it all together via dependency injection

`app/presentation/api/dependencies/providers.py` exposes `Depends`-able
factories:

```python
def get_llm_provider() -> LLMProviderPort:
    return _cached_llm_provider()   # -> create_llm_provider(get_settings())

LLMProviderDep = Annotated[LLMProviderPort, Depends(get_llm_provider)]
```

Route handlers (`app/presentation/api/routers/*.py`) never instantiate
`OpenAILLMAdapter` or `ChromaVectorStoreAdapter` directly — they declare a
dependency on the *port type* and let FastAPI's DI resolve the configured
concrete instance. The use cases (`IngestDocumentUseCase`,
`AnswerQuestionUseCase`) are constructed with whatever adapters the factories
produced, entirely unaware of which vendor is behind them.

### End-to-end: how a swap actually happens

1. Edit `.env`:
   ```diff
   - LLM_PROVIDER=openai
   + LLM_PROVIDER=anthropic
   - EMBEDDING_PROVIDER=openai
   + EMBEDDING_PROVIDER=voyage
   ```
   (and ensure `ANTHROPIC_API_KEY` / `VOYAGE_API_KEY` are set)
2. Restart the server (`uvicorn app.main:app --reload`).
3. `Settings.llm_provider` now resolves to `"anthropic"`; the factory registry
   look-up returns `_build_anthropic` instead of `_build_openai`; FastAPI's DI
   serves `AnthropicLLMAdapter` everywhere an `LLMProviderPort` is requested.
4. `GET /health` reflects the change immediately:
   ```json
   {"status": "ok", "llm_provider": "anthropic", "embedding_provider": "voyage"}
   ```

This was verified live during development: the server was started with
`openai`/`openai`, then `.env` was edited to `anthropic`/`voyage`, and a fresh
restart produced the new `/health` response above — with no code edits.

### Adding a third provider (e.g. a local Ollama model)

1. Write `OllamaLLMAdapter` in `app/infrastructure/llm/`, implementing
   `LLMProviderPort` (an async `generate_answer` method).
2. Add one line to the registry: `"ollama": _build_ollama`.
3. Add `"ollama"` to the `Literal[...]` in `Settings.llm_provider`.

Nothing in `domain`, `application`, or `presentation` changes.

---

## Tuning the RAG prompt (including when the answer isn't in the documents)

The same "configuration, not code" philosophy that governs *which* AI vendor
runs also governs *how* it behaves once it's running — most importantly, how
it responds when the retrieved context doesn't actually answer the question.

### One template, every provider, defined once

`app/infrastructure/llm/prompt.py` builds the structural "context + question"
turn (purely mechanical: which passages were retrieved, from which sources,
or a plain statement that nothing was retrieved). It deliberately carries
**no behavioral instructions** — those live in exactly one place:
`Settings.rag_system_prompt`, sent as the `SystemMessage` to whichever
provider is active (`app/config/settings.py`, `DEFAULT_RAG_SYSTEM_PROMPT`).

The factory threads it into every adapter identically:

```python
return OpenAILLMAdapter(
    api_key=...,
    model=...,
    system_prompt=settings.rag_system_prompt,   # <-- same value for every provider
    temperature=...,
    max_output_tokens=...,
)
```

Keeping the behavioral contract in one `.env`-overridable string — rather
than duplicating "be honest when you don't know" across three adapters —
means it can never silently drift between providers, and retuning it changes
every provider's behavior consistently.

### The default prompt's approach to "I don't know"

The shipped default (`DEFAULT_RAG_SYSTEM_PROMPT`) gives the model explicit,
prioritized rules. The one most relevant to grounding quality:

> **WHEN THE ANSWER ISN'T THERE**: If the context does not contain enough
> information to answer — fully or in part — say so plainly and up front,
> e.g. "I couldn't find this in the available documents." Then, when it
> helps, briefly mention what related information the context *does* cover,
> or suggest the user rephrase the question or provide/upload more relevant
> material. Never pad a missing answer with speculation.

It also covers partial answers (answer what's grounded, flag what isn't),
general-knowledge fallback (only if explicitly labeled as such), citation
style, and response language — see the full text in `app/config/settings.py`.

### Overriding it per deployment

Set `RAG_SYSTEM_PROMPT` in `.env` to replace the default outright — e.g. to
adopt a different persona, stricter/looser grounding, a fixed answer
language, or a custom "contact support@..." fallback message. Multi-line
values must be wrapped in double quotes:

```bash
RAG_SYSTEM_PROMPT="You are a support assistant for Acme Inc. Answer only
from the provided context. If it's not there, say so plainly and suggest
the user contact support@acme.example — never guess."
```

Leave it unset to use the default. Either way, **no adapter code changes** —
the same mechanism, and the same `.env`, that swaps providers also tunes how
they behave.

---

## API endpoints

| Method | Path                | Purpose                                                            |
|--------|---------------------|--------------------------------------------------------------------|
| GET    | `/health`           | Service status + currently active LLM/embedding provider names    |
| POST   | `/documents/ingest` | Upload a document (`.pdf`, `.txt`, `.md`/`.markdown`) for ingestion |
| POST   | `/chat/ask`         | Ask a question; returns a generated answer + grounding sources    |

Interactive API docs are available at `/docs` (Swagger UI) and `/redoc` once
the server is running.

### Example requests

```bash
# Ingest a document
curl -F "file=@/path/to/handbook.pdf" http://127.0.0.1:8000/documents/ingest

# Ask a question
curl -X POST http://127.0.0.1:8000/chat/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the vacation policy?", "top_k": 4}'
```

---

## Setup & running

You can run the service either directly on your machine (a Python virtualenv)
or in a container via Docker Compose. Both paths read configuration from the
same `.env` file — pick whichever fits your workflow; nothing about the
application or its provider-agnostic design changes between them.

### Prerequisites

- Python 3.13 (also works with 3.10+) — for running locally
- Docker and Docker Compose — for running in a container (recommended for a
  quick start or production-like environment)
- API key(s) for whichever provider(s) you intend to use (OpenAI, Anthropic,
  and/or Voyage AI)

### Option A — Run locally with a virtualenv

#### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

#### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set, at minimum:
- `LLM_PROVIDER` and `EMBEDDING_PROVIDER` (defaults: `openai` / `openai`)
- The API key(s) for your chosen provider(s) — e.g. `OPENAI_API_KEY`

`.env` is gitignored; never commit real API keys.

#### 3. Run the server

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://127.0.0.1:8000`, with interactive docs at
`http://127.0.0.1:8000/docs`.

#### 4. Run the tests

```bash
pytest
```

Unit tests exercise the use cases and provider factories against fakes/real
`Settings` objects with placeholder keys — no network calls are made and no
provider SDK needs valid credentials to run them.

### Option B — Run with Docker Compose (recommended quick start)

The project ships with a `Dockerfile` and `docker-compose.yml` at the repo
root. A **single container** is all that's needed: `ChromaVectorStoreAdapter`
wraps Chroma's embedded `PersistentClient` (file-backed, not a remote
server — see `app/infrastructure/vector_store/chroma_adapter.py`), so there is
no separate Chroma service to run. Persistence is achieved purely through
host bind mounts.

#### 1. Configure environment variables

Same as the local path — copy and edit `.env` at the project root:

```bash
cp .env.example .env
```

`docker-compose.yml` passes this file straight into the container via
`env_file`, so the **exact same** `Settings` switchboard
(`LLM_PROVIDER` / `EMBEDDING_PROVIDER` / API keys / model names / chunking /
retrieval parameters) governs the containerized app. Swapping providers is
still just an `.env` edit — but **don't** use `docker compose restart api`
(or `make restart`) to pick it up.

> **Why `restart` doesn't work here**: Docker injects `env_file` values into a
> container only at *creation* time. `restart` just stops and starts the
> existing container's process — the environment it was created with stays
> frozen, so your `.env` edits are silently ignored and the old provider/keys
> keep being used.
>
> To apply `.env` changes, **recreate** the container instead:
>
> ```bash
> docker compose up -d        # or: make reload-env
> ```
>
> `up -d` detects that the configuration changed and recreates the container
> with the fresh environment — no image rebuild needed, since only `.env`
> values changed, not application code or dependencies. Reserve
> `docker compose up -d --build` (or `make up`) for when you've also changed
> code, `requirements.txt`, or the `Dockerfile` itself.

> Note: inside the container, `CHROMA_PERSIST_DIRECTORY` and
> `UPLOAD_DIRECTORY` are overridden (via `docker-compose.yml`'s
> `environment:` block) to point at `/app/data/chroma` and
> `/app/data/uploads` respectively — the mount targets of the volumes below.
> You don't need to edit these in `.env`; the compose file handles the
> container-side paths for you.

#### 2. Build and start the stack

```bash
docker compose up --build
```

This builds the `rag-backend:latest` image (multi-stage: dependencies are
compiled in a `builder` stage, then only the resulting virtualenv + `app/`
source are copied into a lean `python:3.13-slim` runtime image — no
compilers, caches, or test/dev dependencies ship in the final image) and
starts the `api` service.

The API will be available at `http://127.0.0.1:8000`, with interactive docs
at `http://127.0.0.1:8000/docs` — identical to the local run.

To run it in the background:

```bash
docker compose up --build -d
docker compose logs -f api      # tail logs
docker compose down             # stop and remove the container
```

#### 3. Where persisted data lands

`docker-compose.yml` bind-mounts two host directories into the container:

| Host path        | Container path      | Purpose                                            |
|------------------|---------------------|----------------------------------------------------|
| `./data/chroma`  | `/app/data/chroma`  | Chroma's persistent vector index/database files    |
| `./data/uploads` | `/app/data/uploads` | Source documents persisted by the ingestion endpoint before chunking/embedding |

Both directories already exist in the repo (with `.gitkeep` placeholders;
their contents are gitignored). Your knowledge base and uploaded documents
survive `docker compose down` / image rebuilds / `docker compose up` cycles
because they live on the host, not inside the container's writable layer.

To wipe the knowledge base and start fresh, stop the stack and clear the
host directories:

```bash
docker compose down
rm -rf data/chroma/* data/uploads/*
docker compose up --build
```

#### 4. Health check

The image defines a `HEALTHCHECK` against `GET /health` (the same endpoint
used to confirm provider configuration after a swap — see
[Provider-swap mechanism](#how-the-provider-swap-mechanism-works)). Check
container health with:

```bash
docker compose ps
```

---

## Configuration reference

All settings are documented with defaults in `.env.example`. Key groups:

- **Provider selection**: `LLM_PROVIDER`, `EMBEDDING_PROVIDER`
- **OpenAI**: `OPENAI_API_KEY`, `OPENAI_LLM_MODEL`, `OPENAI_EMBEDDING_MODEL`
- **Anthropic**: `ANTHROPIC_API_KEY`, `ANTHROPIC_LLM_MODEL`
- **xAI (Grok)**: `XAI_API_KEY`, `XAI_LLM_MODEL`
- **Voyage AI** (Anthropic's recommended embeddings partner — Anthropic itself
  has no embeddings API): `VOYAGE_API_KEY`, `VOYAGE_EMBEDDING_MODEL`
- **RAG prompt template**: `RAG_SYSTEM_PROMPT` — see
  [Tuning the RAG prompt](#tuning-the-rag-prompt-including-when-the-answer-isnt-in-the-documents)
- **Generation parameters**: `LLM_TEMPERATURE`, `LLM_MAX_OUTPUT_TOKENS`
- **Vector store**: `CHROMA_PERSIST_DIRECTORY`, `CHROMA_COLLECTION_NAME`
- **Chunking**: `CHUNK_SIZE`, `CHUNK_OVERLAP`
- **Retrieval**: `RETRIEVAL_TOP_K`

## Notes on design choices

- **Chunking** uses LangChain's `RecursiveCharacterTextSplitter` with
  configurable `chunk_size`/`chunk_overlap` (defaults: 1000 / 200 characters).
- **Retrieval** uses cosine similarity in ChromaDB; the adapter normalizes
  Chroma's native distance metric into a `relevance_score` in `[0, 1]` (higher
  = more relevant) before it crosses the port boundary, so the domain layer
  never needs to know which distance metric — or which vector database — is
  in use.
- **Persistence**: ChromaDB runs in persistent local mode, storing data under
  `./data/chroma` by default (configurable via `CHROMA_PERSIST_DIRECTORY`).
- **Supported document types**: PDF, plain text, and Markdown. Adding a new
  type means adding an entry to `DocumentType`, the loader registry in
  `LangChainDocumentLoader`, and the extension map in
  `infrastructure/document_loaders/type_detection.py`.
