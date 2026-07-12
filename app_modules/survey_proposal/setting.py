"""Module-level settings for survey_proposal.

Postgres + FalkorDB connection settings are sourced from shared.core.setting.
Shared Qdrant/Ollama settings are sourced from shared.core.setting_common.
"""
import os

from shared.core.setting import (  # noqa: F401 - re-exported for convenience
    FALKOR_GRAPH_NAME,
    FALKOR_HOST,
    FALKOR_PASSWORD,
    FALKOR_PORT,
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_PORT,
    POSTGRES_USER,
)
from shared.core.setting_common import (  # noqa: F401
    QDRANT_API_KEY,
    QDRANT_EMBED_MODEL,
    QDRANT_OLLAMA_URL,
    QDRANT_PROPOSAL_COLLECTION,
    QDRANT_URL,
    QDRANT_VECTOR_SIZE,
)

# LLM used for conversation turns
SURVEY_LLM_MODEL = os.getenv("SURVEY_LLM_MODEL", "qwen2.5:7b-instruct")

# Loop detection threshold - number of stalled turns before flagging
STALL_THRESHOLD = int(os.getenv("SURVEY_STALL_THRESHOLD", "3"))
