from shared.utils.common.poppler_utils import find_parent

# Ollama
OLLAMA_BASE_URL  = "http://localhost:11434"
EMBEDDING_MODEL  = "qwen3-embedding:4b"
LLM_MODEL        = "qwen2.5:7b-instruct"
LLM_TEMPERATURE  = 0.1

# FAISS
# FAISS_INDEX_PATH = "faiss_index_multi_docs_MD"
BASE_DIR = find_parent("shared")
FAISS_INDEX_PATH = BASE_DIR / "db" / "faiss_index_multi_docs_MD"

# Memory
MEMORY_WINDOW_K  = 6   # Số lượt hội thoại giữ lại
