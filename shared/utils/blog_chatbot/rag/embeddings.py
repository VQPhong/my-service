import os
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from shared.core.Config import FAISS_INDEX_PATH, EMBEDDING_MODEL, OLLAMA_BASE_URL


# ======================================================
# EMBEDDINGS
# ======================================================
embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url=OLLAMA_BASE_URL
)

# ======================================================
# LOAD FAISS - chỉ load 1 lần khi import
# ======================================================
if not os.path.exists(FAISS_INDEX_PATH):
    raise FileNotFoundError(f"❌ Không tồn tại thư mục FAISS: '{FAISS_INDEX_PATH}'")

db = FAISS.load_local(
    FAISS_INDEX_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

# ======================================================
# AVAILABLE SOURCES
# ======================================================
def get_all_sources(faiss_db: FAISS) -> set[str]:
    return {
        doc.metadata.get("source")
        for doc in faiss_db.docstore._dict.values()
        if doc.metadata.get("source")
    }

AVAILABLE_SOURCES = get_all_sources(db)