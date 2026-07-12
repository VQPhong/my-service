# Bước 4 - Router (bộ định tuyến API) & Module Entry (điểm khởi vào module)

← [Quay lại tổng quan](../sys_analysis_chatbot_agent.md)

Tạo 2 file. Đây là bước cuối - kết nối tất cả phần trước lại.

**Yêu cầu trước:** Bước 0-3 phải xong (`setting`, `retriever`, `session_service`, `encryption`).

---

## File 1: `shared/routers/chatbot_agent/router.py`

Cũng cần tạo `shared/routers/chatbot_agent/__init__.py` (empty).

### Endpoints (các URL API mà module cung cấp) phải có

| Method | Path | Mô tả |
|--------|------|-------|
| `POST` | `/chat` | Nhận prompt, trả answer + sources + session_id |
| `GET` | `/chat/sessions/{session_id}` | Trả lịch sử đã decrypt |
| `DELETE` | `/chat/sessions/{session_id}` | Xoá session + toàn bộ messages |

### `POST /chat` - flow (luồng xử lý) bắt buộc

```
1. Validate (kiểm tra hợp lệ): username không rỗng, permissions không rỗng
2. Sanitize (lọc) permissions qua ALLOWED_PERMISSIONS whitelist (danh sách trắng)
   → nếu sau sanitize vẫn rỗng: raise 422 (trả lỗi về client)
3. get_or_create_session(pg, username, session_id?)
4. fetch_messages + decrypt (giải mã) → history list (danh sách lịch sử hội thoại)
   → decrypt fail trên message nào: log warning, bỏ qua message đó, không crash
5. Gọi POST {GATEWAY_URL}/agents/run/sync
   body: { user_input, agent_type="chatbot_rag",
           state: { user_permissions, doc_filter, history } }
6. Xử lý response (phản hồi từ gateway):
   → timeout (hết thời gian chờ): raise 504
   → status 502: raise 502
   → status 200: lấy result (answer) và state.sources
7. Lưu user message: insert_message(encrypted - đã mã hóa - prompt, key_version)
8. Lưu assistant message: insert_message(encrypted answer, key_version, sources)
9. update_session_last_active (cập nhật thời điểm hoạt động cuối)
10. Trả ChatResponse { answer, sources, session_id, agent_type }
```

**Permission sanitize** (lọc quyền truy cập) phải xảy ra trước bất kỳ thao tác nào khác. `safe_permissions` (sau whitelist - danh sách trắng)
là giá trị được truyền vào gateway - không dùng `body.permissions` trực tiếp.

```python
# TODO [TECH DEBT]: nợ kỹ thuật - permissions hiện được trust (tin tưởng) từ client (sau whitelist).
# Khi Auth implement, phải lấy từ token - không dùng giá trị client gửi lên.
```

### Schemas (Pydantic) - định nghĩa cấu trúc dữ liệu request/response

**ChatRequest** (dữ liệu client gửi lên)**:**

| Field | Type | Required (bắt buộc) |
|-------|------|----------|
| `prompt` | `str` | ✓ |
| `username` | `str` | ✓ |
| `permissions` | `list[str]` | ✓ |
| `session_id` | `str \| None` | ✗ |
| `doc_filter` | `dict \| None` | ✗ - `{"file_name": "..."}` |

**ChatResponse** (dữ liệu server trả về)**:**

| Field | Type |
|-------|------|
| `answer` | `str` |
| `sources` | `list[SourceItem]` - `{file_name, heading, preview}` |
| `session_id` | `str` |
| `agent_type` | `str` - luôn `"chatbot_rag"` |

### HTTP timeout (thời gian chờ tối đa) khi gọi gateway

Set client timeout = `GATEWAY_TIMEOUT + 5` giây (buffer - khoảng dư thêm để tránh bị cắt trước khi gateway kịp trả lỗi).
Gateway tự timeout ở 30s - client cần timeout lớn hơn một chút để nhận được error response thay vì bị cắt đứt giữa chừng.

---

## File 2: `app_modules/chatbot_agent/main.py`

FastAPI app. Phải:
- Khởi tạo `PostgresConnection` và mount (gắn vào `app.state` để dùng chung toàn app) trong lifespan (vòng đời app - code chạy khi server start/stop)
- `include_router(router)` với prefix (tiền tố URL, ví dụ `"/api"`) phù hợp
- Chạy được ở port **8006**

Tham khảo pattern (cách làm mẫu) khởi tạo lifespan từ `app_modules/survey_proposal/main.py`.

---

## Logging (ghi nhật ký hoạt động) bắt buộc

```
chat_request   username=<u>  session_id=<s>
gateway_timeout  session=<s>
gateway_error  status=<n>  session=<s>
chatbot.decrypt_fail  session=<s>  version=<v>
```

---

## Intern tự quyết định

- Cách tổ chức helper functions (hàm phụ trợ, không phải endpoint) trong router (tách file riêng hay để chung)
- Cách gọi gateway: `httpx` hay `requests` (async - bất đồng bộ, hay sync - đồng bộ)
- Cách format `history` trước khi gửi vào gateway state
- Có dùng Pydantic validator (kiểm tra tự động dữ liệu đầu vào) hay xử lý thủ công trong handler (hàm xử lý endpoint)
- Cách xử lý `session_id` trả về trong response khi client không truyền

---

## Test end-to-end (Postman)

**Lần đầu (không có session):**
```
POST http://localhost:8006/chat
{ "prompt": "Quy trình lắp ráp là gì?", "username": "phong7098", "permissions": ["assembly"] }
```
Expected: `200` với `answer`, `sources`, `session_id` mới.

**Tiếp tục session:**
Dùng `session_id` từ response trên → history phải có trong context LLM.

**Permissions rỗng → 422. Permissions không trong whitelist → 422.**

---

**Xong bước 4 → cập nhật checklist tại [tổng quan](../sys_analysis_chatbot_agent.md#c-checklist).**
