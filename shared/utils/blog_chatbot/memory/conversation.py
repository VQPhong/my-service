from langchain_classic.memory import ConversationBufferWindowMemory
from shared.core.Config import MEMORY_WINDOW_K

# ======================================================
# MEMORY INSTANCE
# Giai đoạn 1: in-memory, mất khi restart
# Giai đoạn 2 (web): thay bằng pg_memory.py
# ======================================================
memory = ConversationBufferWindowMemory(
    k=MEMORY_WINDOW_K,
    return_messages=True
)
def get_history() -> list:
    """Lấy lịch sử hội thoại hiện tại"""
    memory_vars = memory.load_memory_variables({})
    return memory_vars.get("history", [])

def save_to_memory(question: str, answer: str):
    """Lưu Q&A vào memory"""
    memory.save_context(
        {"input": question},
        {"output": answer}
    )

def format_history_str(chat_history_obj: list) -> str:
    """Format list messages thành string cho LLM"""
    result = ""
    for msg in chat_history_obj:
        role = "Người dùng" if msg.type == "human" else "Trợ lý"
        result += f"{role}: {msg.content}\n"
    return result