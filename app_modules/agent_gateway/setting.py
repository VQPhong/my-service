import os

from shared.core.setting import (  # noqa: F401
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
    QDRANT_URL,
    QDRANT_VECTOR_SIZE,
)

AGENT_LLM_MODEL    = os.getenv("AGENT_LLM_MODEL", "qwen2.5:7b-instruct")
WORKER_POLL_INTERVAL = int(os.getenv("AGENT_WORKER_POLL_INTERVAL", "3"))
NUM_WORKERS = int(os.getenv("AGENT_WORKERS", "2"))
