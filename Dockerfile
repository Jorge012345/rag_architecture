# =============================================================================
# Dockerfile — RAG Backend Service (FastAPI + LangChain + ChromaDB)
#
# Multi-stage build:
#   1. "builder" — installs build tooling and Python dependencies into an
#      isolated virtualenv. Nothing from this stage ships in the final image
#      except the resulting `/opt/venv` (no compilers, no pip cache, no
#      test/dev dependencies).
#   2. final stage — a lean `python:3.13-slim` runtime image that copies only
#      the virtualenv and the application source (`app/`).
#
# This keeps the production image small and free of build-time-only tooling,
# while still allowing packages with native extensions (e.g. chromadb,
# unstructured) to compile cleanly during the build stage.
#
# NOTE on architecture: this Dockerfile is purely a packaging/runtime concern
# (Frameworks & Drivers). It does not encode any provider choice — the AI
# provider remains a runtime configuration value supplied via `.env`
# (see docker-compose.yml `env_file`). Swapping providers never requires
# rebuilding or changing this image.
# =============================================================================

# ---------------------------------------------------------------------------
# Stage 1: builder — compile/install dependencies into a virtualenv
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS builder

# System packages required to build/install some Python deps with native
# extensions (e.g. chromadb's hnswlib, unstructured's parsing libs) and to
# fetch wheels over HTTPS.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        g++ \
        libmagic1 \
        libxml2-dev \
        libxslt1-dev \
    && rm -rf /var/lib/apt/lists/*

# Build everything inside an isolated virtualenv so the final stage can copy
# it verbatim without dragging along pip's cache, build tools, or system
# headers.
ENV VIRTUAL_ENV=/opt/venv
RUN python -m venv "$VIRTUAL_ENV"
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

WORKDIR /build

# Copy only the dependency manifest first so Docker can cache this layer
# across rebuilds that don't touch dependencies.
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2: runtime — lean image with only the venv + application source
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS runtime

# Runtime-only system libraries (no compilers, no headers — keeps the image lean).
# `libmagic1` is required by `unstructured` for MIME-type detection of uploaded
# documents (Markdown/PDF ingestion).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libmagic1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app \
    && useradd --system --gid app --home-dir /app --shell /usr/sbin/nologin app

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Bring in the pre-built virtualenv from the builder stage — no compilers or
# package manager caches end up in the final image.
COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

# Application source only. Tests, docs, local env files, and runtime data
# directories are excluded via `.dockerignore` and/or mounted as volumes
# at run time (see docker-compose.yml).
COPY app ./app

# Runtime data directories (Chroma persistence + uploads). These are normally
# overlaid by bind-mounted volumes in docker-compose.yml, but creating them
# here ensures the app also works standalone (`docker run`) on a fresh
# container without the mounts, and that the non-root user can write to them.
RUN mkdir -p /app/data/chroma /app/data/uploads \
    && chown -R app:app /app

USER app

EXPOSE 8000

# Basic liveness check against the health endpoint exposed by
# `app.presentation.api.routers.health` — lets `docker compose ps` /
# orchestrators detect a wedged process.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

# Run via uvicorn against the ASGI app exposed by `app.main`. No reload in
# production images — `--reload` is strictly a local-dev convenience.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
