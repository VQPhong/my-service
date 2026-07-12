# Bước 2 - ChatbotRAGAgent

← [Quay lại tổng quan](../sys_analysis_chatbot_agent.md)

**Stub** (đoạn code tạm thời, chưa implement thật) **đã tồn tại** tại `shared/agents/chatbot_rag_agent.py`. Bước này là **thay toàn bộ nội dung** stub bằng implementation đầy đủ.

**Yêu cầu trước:** Bước 1 (`setting.py` + `retriever.py`) phải xong trước.

---

## File: `shared/agents/chatbot_rag_agent.py`

Kế thừa (extends) `BaseAgent` (`shared/agents/base_agent.py`). Implement (viết code cho) method `run(ctx, ollama_client, model)`.

---

## Pipeline (luồng xử lý) bắt buộc (không được thay đổi thứ tự)

```
1. Lấy user_permissions, doc_filter, history từ ctx.state
2. Embed (chuyển text thành vector số) ctx.user_input  →  vector
3. retriever.search(vector, permissions, doc_filter)  →  chunks (đoạn văn bản tìm được)
4. Build context string (xây dựng chuỗi ngữ cảnh) từ chunks (giới hạn MAX_CONTEXT_CHARS)
5. Gọi LLM (mô hình ngôn ngữ)  →  plain string answer (câu trả lời dạng văn bản thường)
6. Build sources (danh sách nguồn tài liệu) từ chunks (không từ LLM output)
7. Gán ctx.result = answer  và  ctx.state["sources"] = [...]
8. return ctx
```

**Retriever** (lớp truy xuất tài liệu)**:** dùng `QdrantRetriever` từ `shared/services/chatbot_agent/retriever.py`.
Agent **không được** import `QdrantClient` hoặc truy cập Qdrant trực tiếp.

**LLM client:** dùng `LLMClient` từ `shared/core/llm_client.py` - không gọi `ollama` trực tiếp.
`ollama_client` được inject (truyền vào từ bên ngoài, không tự tạo) qua tham số - dùng nó, không tự tạo client mới trong agent.

**Config:** import từ `app_modules/chatbot_agent/setting.py` - không hardcode (ghi cứng giá trị trong code) giá trị.

---

## Contracts (ràng buộc giao diện - input/output phải đúng dạng này)

### Input - đầu vào (`ctx.state`)

| Key | Type | Mô tả |
|-----|------|-------|
| `user_permissions` | `list[str]` | Đã được sanitize (lọc sạch) trước khi vào agent |
| `doc_filter` | `dict \| None` | `{"file_name": "..."}` hoặc `None` |
| `history` | `list[dict]` | `[{"role": "user\|assistant", "content": "..."}]` |

### Output - đầu ra

| Field | Type | Mô tả |
|-------|------|-------|
| `ctx.result` | `str` | Plain string (văn bản thường) - câu trả lời của LLM |
| `ctx.state["sources"]` | `list[dict]` | `[{"file_name", "heading", "preview"}]` - từ chunks, không từ LLM |

---

## Constraints (ràng buộc - những điều bắt buộc phải tuân theo)

- Khi Qdrant trả 0 kết quả: `ctx.result` phải là `"Không tìm thấy thông tin trong tài liệu."`, `sources = []`
- Prompt **phải có** instruction chống prompt injection (tấn công nhúng lệnh vào nội dung tài liệu để thao túng AI)
- History (lịch sử hội thoại) truyền vào LLM giới hạn `HISTORY_TURNS * 2` messages gần nhất
- LLM không được ép output JSON - plain string (văn bản thường)

---

## Logging (ghi nhật ký hoạt động để debug) bắt buộc

```
chatbot_rag.start   user_input=<80 chars>  permissions=<list>
chatbot_rag.retrieved  count=<n>
chatbot_rag.no_results  query=<80 chars>       ← khi count = 0
chatbot_rag.answered  len=<n>
chatbot_rag.llm_error  model=<model>  error=<e>
```

---

## Intern tự quyết định

- Cấu trúc system prompt (ngôn ngữ, thứ tự các block, style)
- Cách format context string từ chunks (separator - ký tự ngăn cách, header - tiêu đề mỗi đoạn)
- Cách format history trước khi đưa vào prompt
- Tách thành method private (hàm nội bộ trong class) hay viết inline (trực tiếp trong hàm `run`)
- Cách handle exception (xử lý lỗi) từ LLM: raise (ném lỗi ra ngoài) hay trả fallback (giá trị dự phòng)

---

## Sau khi implement xong: seed `ag_agents`

Chạy migration seed (khởi tạo dữ liệu ban đầu) `ag_agents` (file 003) để agent_gateway có thể discover (tìm và nhận diện) agent qua semantic routing (định tuyến dựa trên ý nghĩa câu hỏi).
Xem pattern ở các migration file đã có trong `migration/qdrant/`.

---

**Xong bước 2 → sang [04_session_encryption.md](04_session_encryption.md)**
