"""Centralized embedding - swap provider here, nowhere else.

Usage:
    from shared.core.embedding import embed_query, embed_documents
"""
from langchain_ollama import OllamaEmbeddings

from shared.core.setting_common import QDRANT_EMBED_MODEL, QDRANT_OLLAMA_URL

_embeddings = OllamaEmbeddings(model=QDRANT_EMBED_MODEL, base_url=QDRANT_OLLAMA_URL)


def embed_query(text: str) -> list[float]:
    """Embed single text - use for search queries."""
    return _embeddings.embed_query(text)


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts - use for indexing."""
    return _embeddings.embed_documents(texts)
