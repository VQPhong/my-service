# Skill: Ollama Integration - Quy tắc gọi LLM và Embedding

## Mục tiêu

Tất cả Ollama calls phải đi qua 2 file trung tâm. Không import trực tiếp `ollama`, `OllamaClient`, `OllamaEmbeddings`, hoặc `ChatOllama` trong `shared/services/` hoặc `shared/agents/`.

---

## Embedding

```python
from shared.core.embedding import embed_query, embed_documents

# Single text (search query, similarity lookup):
vector: list[float] = embed_query("mô tả văn bản")

# Batch (indexing documents):
vectors: list[list[float]] = embed_documents(["text 1", "text 2"])
```

**Khi nào dùng gì:**
- `embed_query` - cho search query, semantic routing, single-doc embed
- `embed_documents` - cho batch indexing (qdrant ingest)

---

## LLM Chat

**Trường hợp 1 - Module-level client (service tự gọi LLM):**

```python
from shared.core.llm_client import create_llm_client

_llm = create_llm_client()   # dùng QDRANT_OLLAMA_URL mặc định

def my_function():
    response = _llm.chat(
        model="qwen2.5:7b-instruct",
        messages=[{"role": "user", "content": "..."}],
        format="json",                    # optional
        options={"temperature": 0},       # optional
    )
    text = response.message.content
```

**Trường hợp 2 - Injected client (agent/router truyền vào):**

```python
from shared.core.llm_client import LLMClient

def my_agent_run(llm_client: LLMClient, model: str):
    response = llm_client.chat(
        model=model,
        messages=[...],
        tools=[...],    # optional, dùng cho ReAct tool calling
    )
    msg = response.message
    if msg.tool_calls:
        for tc in msg.tool_calls:
            print(tc.function.name, tc.function.arguments)
```

Client được inject từ `app.state.ollama` (set trong `main.py` qua `create_llm_client()`).

---

## Response types

```python
ChatResponse
  .message: ChatMessage
    .content: str | None
    .tool_calls: list[ToolCall] | None
      [i].function: ToolFunction
        .name: str
        .arguments: dict
```

---

## Swap provider (tương lai)

Để đổi từ Ollama sang OpenAI / Anthropic / vLLM:

1. **Embedding:** Sửa `shared/core/embedding.py` - thay `OllamaEmbeddings` bằng client mới, giữ nguyên signature `embed_query(text) -> list[float]` và `embed_documents(texts) -> list[list[float]]`.

2. **LLM Chat:** Sửa `shared/core/llm_client.py` - thay `OllamaClient` trong `LLMClient.__init__()` và normalize response về `ChatResponse` trong `LLMClient.chat()`.

Không cần sửa bất kỳ file service hoặc agent nào khác.

---

## Không làm

```python
# SAI - import trực tiếp trong service/agent
from ollama import Client as OllamaClient
from langchain_ollama import OllamaEmbeddings, ChatOllama

# ĐÚNG
from shared.core.embedding import embed_query
from shared.core.llm_client import create_llm_client, LLMClient
```

**Ngoại lệ:** `shared/utils/blog_chatbot/` và `shared/utils/internal_chatbot/` dùng LangChain pipeline riêng với config khác - không áp dụng rule này.
