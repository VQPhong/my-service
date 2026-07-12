"""Module-level settings for chatbot_agent.

Shared Qdrant/Ollama settings are sourced from shared.core.setting_common.
All CA_* vars are chatbot-agent-specific and configurable via environment.
"""
import os

from shared.core.setting import (  # noqa: F401 - re-exported for convenience
    POSTGRES_HOST,
    POSTGRES_PORT,
    POSTGRES_USER,
    POSTGRES_PASSWORD,
    POSTGRES_DB,
)
from shared.core.setting_common import (  # noqa: F401 - re-exported for convenience
    QDRANT_API_KEY,
    QDRANT_OLLAMA_URL,
    QDRANT_URL,
)

# Qdrant search
COLLECTION        = os.getenv("CA_QDRANT_COLLECTION", "qi_docs")
TOP_K             = int(os.getenv("CA_TOP_K", "5"))
SCORE_THRESHOLD   = float(os.getenv("CA_SCORE_THRESHOLD", "0.5"))
MAX_CONTEXT_CHARS = int(os.getenv("CA_MAX_CONTEXT_CHARS", "6000"))

# Session
HISTORY_TURNS   = int(os.getenv("CA_HISTORY_TURNS",   "10"))  # số turn = cặp user+assistant
NEIGHBOR_WINDOW = int(os.getenv("CA_NEIGHBOR_WINDOW",  "1"))   # chunks to fetch each side of a semantic hit

# Retrieval
HYBRID_SEARCH   = os.getenv("CA_HYBRID_SEARCH",   "true") == "true"  # dense + BM25 fusion
MIN_CONFIDENCE  = float(os.getenv("CA_MIN_CONFIDENCE", "0.4"))        # early-exit threshold below this score
QUERY_REWRITE   = os.getenv("CA_QUERY_REWRITE",   "true") == "true"  # rewrite ambiguous query using history

# Reranking
RERANK_MODE       = os.getenv("CA_RERANK_MODE",       "mmr")  # "mmr" | "llm" | "none"
RERANK_OVERSAMPLE = int(os.getenv("CA_RERANK_OVERSAMPLE", "2"))  # fetch TOP_K * N before reranking
MMR_LAMBDA        = float(os.getenv("CA_MMR_LAMBDA",   "0.5"))  # 1.0 = pure relevance, 0.0 = pure diversity

# Timeouts (seconds)
GATEWAY_TIMEOUT = int(os.getenv("CA_GATEWAY_TIMEOUT", "30"))
QDRANT_TIMEOUT  = float(os.getenv("CA_QDRANT_TIMEOUT", "5.0"))
LLM_TIMEOUT     = int(os.getenv("CA_LLM_TIMEOUT", "60"))

# Agent gateway
GATEWAY_URL = os.getenv("CA_GATEWAY_URL", "http://localhost:8005")

# LLM model
CHATBOT_LLM_MODEL = os.getenv("CA_LLM_MODEL", "qwen2.5:7b-instruct")

# Permission whitelist
ALLOWED_PERMISSIONS: frozenset[str] = frozenset(
    os.getenv("CA_ALLOWED_PERMISSIONS", "assembly,ism,internal").split(",")
)
