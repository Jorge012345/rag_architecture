"""Application layer — use cases that orchestrate domain ports.

Depends only on `app.domain`. Must remain free of FastAPI, LangChain,
provider SDKs, and ChromaDB imports.
"""
