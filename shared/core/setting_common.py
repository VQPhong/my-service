"""Shared Qdrant + Ollama settings - used by multiple modules (survey_proposal, qdrant_ingestor).

Centralised here so that shared/services can import without depending on any
specific app_module's setting file.
"""
import os

# Qdrant connection
QDRANT_URL     = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

# Collections
QDRANT_PROPOSAL_COLLECTION = os.getenv("QDRANT_PROPOSAL_COLLECTION", "sp_software_proposal")
QDRANT_SKILLS_COLLECTION   = os.getenv("QDRANT_SKILLS_COLLECTION", "qi_skills")

# Embedding
QDRANT_VECTOR_SIZE = int(os.getenv("QDRANT_VECTOR_SIZE", "2560"))
QDRANT_EMBED_MODEL = os.getenv("QDRANT_EMBED_MODEL", "qwen3-embedding:4b")
QDRANT_OLLAMA_URL  = os.getenv("QDRANT_OLLAMA_URL")
