from shared.utils.common.poppler_utils import find_parent
from pathlib import Path

OLLAMA_BASE_URL  = "http://172.xxx.51.5:11434"
EMBEDDING_MODEL  = "qwen3-embedding:4b"
LLM_MODEL        = "qwen2.5:14b-instruct"
LLM_TEMPERATURE  = 0.1
BASE_DIR = find_parent("shared")
FAISS_INDEX_PATH = BASE_DIR / "db" / "faiss_index_my-servicee_v9"
MEMORY_WINDOW_K  = 6   # Số lượt hội thoại giữ lại
# SUMMARY_CACHE = os.path.
SUMMARY_CACHE = Path(__file__).resolve().parent / "summary_cache.json"
MAX_QA_CACHE = 50
QA_CACHE_FILE = Path(__file__).resolve().parent / "qa_cache.json"
QA_EMBED_FILE = Path(__file__).resolve().parent / "qa_cache_embeddings.npy"
CHUNK_SIZE    = 700
CHUNK_OVERLAP = 120
CONFIG_DIR = Path(__file__).resolve().parent
# Từ CONFIG_DIR đi lên 1 cấp rồi xuống shared/models/docling
DOCLING_MODELS = r"D:\Cam\shared\models\docling"
