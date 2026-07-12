# Chatbot Agent Module - Implementation Guide

> Dành cho **intern implement trực tiếp**. Không có `[TBD]`. Mỗi vấn đề chỉ có một quyết định.
>
> File này là **tổng quan + tham khảo**. Chi tiết implement từng phần ở sub-file tương ứng trong
> `skill_docs/system-analysis-and-design/chatbot_agent/`.

---

## A. Tổng quan

### A1. Overview & Stack

**Module:** `app_modules/chatbot_agent/` - port **8006**
**Vai trò:** Nhận request từ external client, load lịch sử hội thoại, gọi agent_gateway, trả kết quả đồng bộ.

| Lớp | Công nghệ | Ghi chú |
|-----|-----------|---------|
| API module | Python, FastAPI | Port 8006 |
| Agent Gateway | Python, FastAPI | Port 8005, có sẵn |
| Agent class | `ChatbotRAGAgent(BaseAgent)` | Single-pass, không tool loop |
| Vector search | Qdrant, collection `qi_docs` | Embedding: `qwen3-embedding:4b`, dim 2560 |
| Session store | PostgreSQL | Bảng `ca_chat_sessions`, `ca_chat_messages` |
| LLM | Ollama - `qwen2.5:7b-instruct` | Qua agent_gateway |
| Mã hoá | AES-256-GCM | Key: env `CA_ENCRYPTION_KEY` |

---

### A2. API

#### `POST /chat`

**Request:**
```json
{
  "prompt": "Quy trình lắp ráp động cơ là gì?",
  "username": "phong7098",
  "permissions": ["assembly", "ism"],
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "doc_filter": { "file_name": "quy_trinh_lap_rap.md" }
}
```

| Field | Type | Bắt buộc | Mô tả |
|-------|------|----------|-------|
| `prompt` | string | ✓ | Câu hỏi của user |
| `username` | string | ✓ | Dùng để lưu session |
| `permissions` | list[string] | ✓ | Filter tài liệu - xem A7 |
| `session_id` | UUID string | ✗ | Bỏ trống = tạo session mới |
| `doc_filter.file_name` | string | ✗ | Filter theo tên file exact |

**Response 200:**
```json
{
  "answer": "Quy trình gồm 3 bước: ...",
  "sources": [
    { "file_name": "quy_trinh_lap_rap.md", "heading": "Bước 1 > Chuẩn bị", "preview": "Kiểm tra linh kiện..." }
  ],
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "agent_type": "chatbot_rag"
}
```

**Errors:**

| HTTP | Khi nào |
|------|---------|
| 422 | `permissions` rỗng hoặc `username` thiếu |
| 503 | Qdrant không trả kết quả (lỗi kết nối) |
| 502 | LLM lỗi |
| 504 | Agent chạy quá 30 giây |

---

#### `GET /chat/sessions/{session_id}`

Trả về lịch sử hội thoại đã decrypt (plain text).

**Response 200:**
```json
[
  { "role": "user", "content": "Câu hỏi...", "created_at": "2026-04-27T10:00:00Z" },
  { "role": "assistant", "content": "Câu trả lời...", "sources": [...], "created_at": "2026-04-27T10:00:01Z" }
]
```

#### `DELETE /chat/sessions/{session_id}`

Xoá session và toàn bộ lịch sử. Response: `{ "success": true }`

---

### A3. Architecture Diagram

```
[External Client]
  POST /chat  { prompt, username, permissions[], session_id?, doc_filter? }
       │
       ▼
[chatbot_agent - port 8006]
  ① Validate input (permissions không rỗng, username có giá trị)
  ② Load / tạo session  →  ca_chat_sessions
  ③ Load 10 turn lịch sử gần nhất  →  ca_chat_messages (decrypt)
  ④ POST /agents/run/sync → agent_gateway (port 8005)
       │   body: { user_input, agent_type="chatbot_rag",
       │           state: { history, user_permissions, doc_filter } }
       │
       ▼
[agent_gateway - port 8005]
  ⑤ Tạo task, worker chạy ChatbotRAGAgent.run()
  ⑥ Đợi kết quả (timeout 30s), trả về đồng bộ
       │
       ▼
[ChatbotRAGAgent]
  ⑦ Qdrant search qi_docs (permission filter + doc_filter)
  ⑧ Build prompt → gọi LLM → plain string answer
  ⑨ Build sources từ retrieved chunks
       │
       ▼
[chatbot_agent]
  ⑩ Encrypt answer + user prompt → lưu ca_chat_messages
  ⑪ Trả { answer, sources, session_id, agent_type } về client
```

---

### A4. Agent Gateway Contract *(đã implement)*

`chatbot_agent` gọi endpoint sau, **không cần sửa agent_gateway**.

```
POST http://<GATEWAY_HOST>/agents/run/sync
Content-Type: application/json

Body:
{
  "user_input": "<câu hỏi>",
  "agent_type": "chatbot_rag",
  "state": {
    "user_permissions": ["assembly", "ism"],
    "doc_filter": { "file_name": "<tên file hoặc null>" },
    "history": [{"role": "user", "content": "..."}, ...]
  }
}

Response 200: { "status": 2, "result": {"response": {"answer": "...", "sources": [...]}}, "error": null }
Response 504: timeout (> 30s)
Response 502: agent failed
```

> `ChatbotRAGAgent` đã đăng ký vào registry. Stub ở `shared/agents/chatbot_rag_agent.py` - xem
> [03_agent.md](chatbot_agent/03_agent.md) để implement đầy đủ.

---

### A5. Database Schema

```sql
CREATE TABLE ca_chat_sessions (
    id          SERIAL       PRIMARY KEY,
    session_id  UUID         NOT NULL DEFAULT gen_random_uuid() UNIQUE,
    username    VARCHAR(100) NOT NULL,
    created_at  TIMESTAMPTZ  DEFAULT NOW(),
    last_active TIMESTAMPTZ  DEFAULT NOW()
);
CREATE INDEX ON ca_chat_sessions (username);

CREATE TABLE ca_chat_messages (
    id                SERIAL       PRIMARY KEY,
    session_id        UUID         NOT NULL REFERENCES ca_chat_sessions(session_id) ON DELETE CASCADE,
    role              VARCHAR(20)  NOT NULL CHECK (role IN ('user', 'assistant')),
    encrypted_content TEXT         NOT NULL,   -- base64(iv[12] + ciphertext + tag[16])
    key_version       VARCHAR(20)  NOT NULL DEFAULT 'v1',  -- for key rotation support
    sources           JSONB,                   -- [{"file_name","heading","preview"}] - plain
    created_at        TIMESTAMPTZ  DEFAULT NOW()
);
CREATE INDEX ON ca_chat_messages (session_id, created_at DESC);
```

---

### A6. End-to-End Flow (Happy Path)

```
Client → POST /chat { prompt, username, permissions, session_id? }
  ↓
chatbot_agent:
  1. Validate: permissions không rỗng, username có giá trị
  2. get_or_create_session(username, session_id)
  3. fetch_messages(session_id, limit=20) → decrypt → history[20 msgs]
  4. POST /agents/run/sync { user_input=prompt, agent_type="chatbot_rag",
                             state: { history, user_permissions, doc_filter } }
  ↓
agent_gateway → ChatbotRAGAgent.run():
  5. embed(user_input) → vector
  6. qdrant.search("qi_docs", vector, filter=permissions+doc_filter, limit=5, threshold=0.5)
  7. build_context(chunks)
  8. ollama.chat(model, [system + history + context + user_input]) → plain string answer
  9. Build sources từ retrieved chunks (file_name, heading, preview[:80])
  ↓
chatbot_agent:
  10. insert_message(session_id, "user",      encrypt(prompt),  sources=None)
  11. insert_message(session_id, "assistant", encrypt(answer),  sources=sources)
  12. update_session_last_active(session_id)
  13. return { answer, sources, session_id, agent_type="chatbot_rag" }
```

**Session Handling:**

```
session_id không truyền → tạo session mới → trả session_id trong response
session_id truyền nhưng không tồn tại → tạo mới với session_id đó
session_id truyền và tồn tại → load lịch sử tiếp tục
```

---

### A7. Error Handling

| Lỗi | Xử lý | HTTP |
|-----|-------|------|
| `permissions = []` | Raise ngay, không gọi gateway | 422 |
| Qdrant không kết nối được | Catch exception, trả lỗi rõ | 503 |
| Qdrant trả 0 kết quả | Trả `{"answer": "Không tìm thấy...", "sources": []}` | 200 |
| LLM lỗi | Log error, raise HTTP 502 | 502 |
| Gateway timeout (> 30s) | `TimeoutException` → raise 504 | 504 |
| Decrypt fail (message cũ) | Log warning, bỏ message đó, tiếp tục load các message khác | - |

---

## B. MVP - Thứ tự thực hiện

Làm **đúng thứ tự**. Bước sau phụ thuộc bước trước.

| Bước | File hướng dẫn | Sản phẩm |
|------|---------------|---------|
| 0 | [01_setup.md](chatbot_agent/01_setup.md) | DB tables + env key |
| 1 | [02_config_retriever.md](chatbot_agent/02_config_retriever.md) | `setting.py` + `retriever.py` |
| 2 | [03_agent.md](chatbot_agent/03_agent.md) | `chatbot_rag_agent.py` (full) |
| 3 | [04_session_encryption.md](chatbot_agent/04_session_encryption.md) | `session_service.py` + `encryption.py` |
| 4 | [05_router.md](chatbot_agent/05_router.md) | `router.py` + `main.py` |

---

## C. Checklist

### Đã hoàn thành
- [x] `AGENT_REGISTRY["chatbot_rag"]` - `shared/agents/registry.py`
- [x] `POST /agents/run/sync` - `shared/routers/agent_gateway/router.py`

### Phase 1 - MVP (phải xong trước khi demo)
- [x] `setting.py` - constants đầy đủ, không hardcode ở nơi khác
- [x] `retriever.py` - `DocumentChunk`, `QdrantRetriever`
- [x] `ChatbotRAGAgent` implement đầy đủ (thay stub)
- [ ] Migration seed `ag_agents` (file 003) - chỉ cần nếu đổi DESCRIPTION
- [ ] Migration tạo `ca_chat_sessions`, `ca_chat_messages` - hoặc dùng `ensure_ca_tables()` ở startup
- [ ] `CA_ENCRYPTION_KEY` trong `.env` (cả chatbot_agent lẫn client backend)
- [x] `session_service.py` - CRUD đầy đủ (có `ensure_ca_tables()`)
- [x] `encryption.py` - `encrypt()`, `decrypt()`
- [x] `router.py` + `main.py` - module khởi động được
- [ ] `POST /chat` trả đúng `answer` + `sources` + `session_id` - cần test end-to-end
- [ ] `permissions=[]` → 422
- [ ] Qdrant 0 kết quả → 200 với "Không tìm thấy thông tin trong tài liệu."
- [ ] Decrypt fail → log warning, không crash session
- [x] `ChatbotRAGAgent` dùng retriever (không truy cập Qdrant trực tiếp)

### Phase 2 - Improve
- [ ] Score threshold tuning (hiện 0.5)
- [ ] Top-K tuning (hiện 5)
- [ ] Retry khi LLM lỗi (1 lần)
- [ ] Logging request/response cho debug

### Phase 3 - Scale
- [ ] Authentication + không trust permissions từ client
- [ ] SSE streaming thay thế sync endpoint
- [ ] FalkorDB sliding-window context (lấy chunk liền kề)
- [ ] Tách `ca_docs` collection riêng với `permissions: list[str]`
- [ ] Key rotation cho encryption

---

## D. Decision Log

| Vấn đề | Quyết định | Lý do |
|--------|-----------|-------|
| Response pattern | Sync endpoint (`/agents/run/sync`) | Đơn giản nhất cho MVP, không cần refactor gateway hay agent |
| Agent class | `BaseAgent` single-pass | RAG chatbot không cần tool loop - flow cố định, latency đoán được |
| Collection | `qi_docs` (có sẵn) | Không cần ingest lại, module chưa deploy nên chấp nhận sửa |
| Permission | Trust client tạm thời (whitelist sanitize) | Auth chưa có, unblock MVP trước |
| LLM output | Plain string, không ép JSON | Sources build từ chunks - không phụ thuộc LLM format |
| FalkorDB | Tắt hoàn toàn | Graph hiện tại là cấu trúc tài liệu, không phải semantic graph |
| Semantic routing | Tắt | Chỉ có 1 agent → routing vô nghĩa |
| History | 10 turn = 20 message | Đủ context, không tràn context window LLM |

---

## E. Future Work

### E1. GraphRAG thực sự
Graph hiện có trong FalkorDB (Document → Version → Chunk → NEXT) là **graph cấu trúc**, không phải **graph ngữ nghĩa**.
Để có GraphRAG thực sự, cần:
- Entity extraction từ tài liệu (LLM hoặc NLP)
- Graph schema: `(:Entity)-[:RELATED_TO]->(:Entity)`, `(:Document)-[:MENTIONS]->(:Entity)`
- Traverse graph khi có câu hỏi: tìm entity → traverse → expand context

### E2. FalkorDB Sliding Window (gần hơn)
Không cần semantic graph - dùng `NEXT` edges để lấy thêm chunk liền kề khi chunk tìm được là context không đủ.

### E3. Tách `ca_docs` collection
Khi chatbot cần permission model phức tạp hơn (nhiều role per doc), tạo `ca_docs` riêng với field `permissions: list[str]`, extend qdrant_ingestor để ghi song song.

### E4. Authentication
Khi Auth module sẵn sàng:
- Validate `X-Api-Key` header → lấy `client_id` + `permissions` từ DB
- Không dùng permissions từ client body

### E5. SSE Streaming
Thay `POST /agents/run/sync` bằng SSE endpoint để stream token từ LLM về client theo từng chunk.
