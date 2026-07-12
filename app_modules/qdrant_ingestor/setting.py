"""Module-level settings for qdrant_ingestor.

Shared Qdrant/Ollama vars are sourced from shared.core.setting_common.
Module-specific collection names (qi_docs, qi_skills) are declared here.
"""
import os

from shared.core.setting_common import (  # noqa: F401 - re-exported for backward compat
    QDRANT_API_KEY,
    QDRANT_EMBED_MODEL,
    QDRANT_OLLAMA_URL,
    QDRANT_PROPOSAL_COLLECTION,
    QDRANT_URL,
    QDRANT_VECTOR_SIZE,
)

# Collections specific to this module
QDRANT_COLLECTION        = os.getenv("QDRANT_COLLECTION", "qi_docs")
QDRANT_SKILLS_COLLECTION = os.getenv("QDRANT_SKILLS_COLLECTION", "qi_skills")
