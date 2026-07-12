from shared.core.internal_chatbot.config import *
from langchain_ollama import OllamaEmbeddings, ChatOllama
import os
from langchain_community.vectorstores import FAISS


embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL,  # ⚠️ có thể đổi sau
    base_url=OLLAMA_BASE_URL
)
def get_db():
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL
    )

    return FAISS.load_local(
    FAISS_INDEX_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

if not os.path.exists(FAISS_INDEX_PATH):
    raise FileNotFoundError(f"❌ Không tồn tại thư mục FAISS: '{FAISS_INDEX_PATH}'")

db = get_db()
llm = ChatOllama(
    model=LLM_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0.1,
)
def get_all_sources(faiss_db: FAISS) -> set[str]:
    return {
        doc.metadata.get("source")
        for doc in faiss_db.docstore._dict.values()
        if doc.metadata.get("source")
    }



