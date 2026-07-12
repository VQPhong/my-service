import unicodedata
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from shared.core.prompt import RAG_PROMPT, CONTEXTUALIZE_PROMPT, SUMMARY_PROMPT
# from MemoryAi.rag.retriever import retrieve_context
from shared.utils.blog_chatbot.memory.conversation import get_history, save_to_memory, format_history_str
from shared.core.Config import LLM_MODEL, OLLAMA_BASE_URL, LLM_TEMPERATURE
from langchain_community.vectorstores import FAISS
from shared.utils.blog_chatbot.rag.embeddings import db




# ======================================================
# LLM - khởi tạo 1 lần
# ======================================================
llm = ChatOllama(
    model=LLM_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=LLM_TEMPERATURE
)

# ======================================================
# HELPER: DETECT CÂU HỎI MƠ HỒ
# ======================================================
def normalize_text(s: str) -> str:
    return unicodedata.normalize("NFC", s)

def needs_contextualize(question: str) -> bool:
    q = normalize_text(question.lower())
    ambiguous_keywords = [
        "nó", "họ", "người đó", "ông ấy", "bà ấy", "anh ấy", "cô ấy", "người này",
        "cái trên", "ở trên", "bên trên", "phần trên", "đoạn trên", "vừa rồi",
        "sau đó", "tiếp theo", "kế tiếp", "được nhắc đến", "lúc nãy"
    ]
    for kw in ambiguous_keywords:
        if kw in q:
            return True
    return False
# ======================================================
# SUMMARIZE CHAT CONTEXT
# ======================================================
def summarize_chat_context(chat_history_obj: list) -> str:
    chat_history_str = format_history_str(chat_history_obj)
    return (
        SUMMARY_PROMPT
        | llm
        | StrOutputParser()
    ).invoke({"chat_history": chat_history_str}).strip()
# ======================================================
# CONTEXTUALIZE QUESTION
# Giai đoạn 1: lấy history từ in-memory
# Giai đoạn 2 (web): nhận history: list từ ngoài vào
# ======================================================
def contextualize_question(question: str) -> str:
    if not needs_contextualize(question):
        return question

    chat_history_obj = get_history()
    if not chat_history_obj:
        return question

    context_summary = summarize_chat_context(chat_history_obj)

    try:
        standalone = (
            CONTEXTUALIZE_PROMPT
            | llm
            | StrOutputParser()
        ).invoke({
            "chat_history": context_summary,
            "question": question
        }).strip()
        return standalone
    except Exception as e:
        print(f"⚠️ Lỗi contextualize: {e}")
        return question
def rag_answer(question: str, source: str):
    # context = retrieve_context(question, source)
    standalone_question = contextualize_question(question)
    context = retrieve_context(standalone_question,source)
    answer = (
            RAG_PROMPT
            | llm
            | StrOutputParser()
    ).invoke({
        "context": context,
        "question": standalone_question
    })
    save_to_memory(question, answer)

    return answer


def build_retriever(query: str, source: str):
    q = query.lower()
    wants_flow = any(k in q for k in ["quy trình", "flow", "sơ đồ", "bước", "luồng"])
    lambda_mult = 0.35 if wants_flow else 0.45

    return db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 8,
            "fetch_k": 20,
            "lambda_mult": lambda_mult,
            "filter": {"source": source}
        }
    )
def retrieve_context(question: str, source: str) -> str:
    retriever = build_retriever(question, source)
    docs = retriever.invoke(question)

    if not docs:
        docs = db.similarity_search(question, k=4, filter={"source": source})

    if not docs:
        return ""

    return "\n\n".join(
        f"[SOURCE: {d.metadata.get('source', 'unknown')} | "
        f"CHUNK: {d.metadata.get('chunk_id', '?')}]\n"
        f"{d.page_content}"
        for d in docs
    )
