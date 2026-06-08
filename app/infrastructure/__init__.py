"""Infrastructure layer — concrete adapters for ports defined in `app.domain.ports`.

This is the ONLY layer allowed to import provider SDKs (`openai`,
`anthropic`, `langchain_openai`, `langchain_anthropic`, `langchain_voyageai`,
`chromadb`, LangChain document loaders/splitters, etc.).
"""
