# Bước 4 - Router & Module Entry

← [Quay lại tổng quan](../sys_analysis_chatbot_agent.md)

> **Ghi chú:** File này là thiết kế gốc đã được review và cập nhật. Xem phần **Vấn đề đã sửa** bên dưới trước khi implement.
> File rút gọn hơn dùng cho intern: [05_router.md](05_router.md).

Tạo 2 file. Đây là bước cuối - kết nối tất cả phần trước lại.

**Yêu cầu trước:** Bước 0-3 phải xong (setting, retriever, session_service, encryption).

---

## Vấn đề đã sửa so với phiên bản gốc

### [BUG - CRITICAL] Đọc `answer` sai từ response gateway

Phiên bản gốc:
```python
answer = data.get("result") or "Không tìm thấy thông tin..."
```

Worker (`worker_ticks.py`) wrap result thành:
```python
ts.on_success(pg, row_id, {"response": result_ctx.result})
```

Nên `data["result"] = {"response": <ctx.result>}`, không phải plain string.
Với agent đã sửa (`ctx.result = {"answer": ..., "sources": [...]}`):
`data["result"] = {"response": {"answer": "...", "sources": [...]}}`

**Fix:** trích xuất qua 2 lớp:
```python
resp_payload = (data.get("result") or {}).get("response") or {}
answer  = resp_payload.get("answer") or "Không tìm thấy thông tin trong tài liệu."
sources = resp_payload.get("sources", [])
```

---

### [BUG - CRITICAL] `sources` đọc từ field `state` không tồn tại

Phiên bản gốc:
```python
sources = (data.get("state") or {}).get("sources", [])
```

`AgentTaskResponse` **không có field `state`** - chỉ có: `task_id, agent_type, status, result, error, retry, created_at, updated_at`. `data.get("state")` luôn trả `None` → sources luôn là `[]`.

Sources phải được đọc từ `result` (đã fix trong `03_agent_OLD.md`): xem fix bên trên.

---

### [ARCHITECTURE - CẦN CHÚ Ý] `shared/routers/` import từ `app_modules/`

Router tại `shared/routers/chatbot_agent/router.py` import:
```python
from app_modules.chatbot_agent.setting import ALLOWED_PERMISSIONS, GATEWAY_URL, GATEWAY_TIMEOUT
```

Điều này tạo dependency chiều ngược (`shared/` → `app_modules/`), không đúng kiến trúc phân tầng (CLAUDE.md).
Tương tự, `shared/agents/chatbot_rag_agent.py` cũng import từ `app_modules.chatbot_agent.setting`.

**Hướng xử lý dài hạn:** Các setting cần bởi `shared/` nên chuyển vào `shared/core/setting.py` hoặc `shared/core/setting_common.py`.
**MVP tạm chấp nhận** theo quyết định D. Decision Log trong `sys_analysis_chatbot_agent.md` - đánh dấu là tech debt.

---

### [SCHEMA - CẦN BỔ SUNG] `ca_chat_messages` thiếu cột `key_version`

Schema trong `sys_analysis_chatbot_agent.md` (A5) thiếu cột `key_version`. Nhưng `session_service.py` đã SELECT nó:
```python
"SELECT role, encrypted_content, key_version, sources, created_at FROM ca_chat_messages"
```

Schema đúng cần có:
```sql
key_version  VARCHAR(20)  NOT NULL DEFAULT 'v1',
```

---

## File 1: `shared/routers/chatbot_agent/router.py`

Cũng cần tạo `shared/routers/chatbot_agent/__init__.py` (empty file).

```python
from __future__ import annotations
import logging

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app_modules.chatbot_agent.setting import (
    ALLOWED_PERMISSIONS, GATEWAY_URL, GATEWAY_TIMEOUT
)
from shared.services.chatbot_agent.session_service import (
    get_or_create_session, fetch_messages, insert_message, update_session_last_active,
    delete_session,
)
from shared.services.chatbot_agent.encryption import encrypt, decrypt

log = logging.getLogger(__name__)
router = APIRouter(tags=["chatbot"])


# --- Schemas ---

class ChatRequest(BaseModel):
    prompt:      str
    username:    str
    permissions: list[str]
    session_id:  str | None = None
    doc_filter:  dict | None = None   # {"file_name": "..."}


class SourceItem(BaseModel):
    file_name: str
    heading:   str
    preview:   str


class ChatResponse(BaseModel):
    answer:     str
    sources:    list[SourceItem]
    session_id: str
    agent_type: str = "chatbot_rag"


# --- Helpers ---

def _sanitize_permissions(raw: list[str]) -> list[str]:
    # TODO [TECH DEBT]: trust client tạm thời. Khi Auth implement, lấy từ token.
    return [p for p in raw if p in ALLOWED_PERMISSIONS]


def _build_history(pg, session_id: str) -> list[dict]:
    rows = fetch_messages(pg, session_id, limit=20)
    history = []
    for r in rows:
        try:
            content = decrypt(r["encrypted_content"], r["key_version"])
        except Exception:
            log.warning("chatbot.decrypt_fail session=%s version=%s", session_id, r.get("key_version"))
            continue
        history.append({"role": r["role"], "content": content})
    return history


# --- Endpoints ---

@router.post("/chat", response_model=ChatResponse)
async def chat(request: Request, body: ChatRequest):
    if not body.username:
        raise HTTPException(422, detail="username không được rỗng")
    if not body.permissions:
        raise HTTPException(422, detail="permissions không được rỗng")

    safe_permissions = _sanitize_permissions(body.permissions)
    if not safe_permissions:
        raise HTTPException(422, detail="Không có permission hợp lệ")

    pg = request.app.state.postgres
    log.info("chat_request username=%s session_id=%s", body.username, body.session_id)

    # Session
    session    = get_or_create_session(pg, body.username, body.session_id)
    session_id = session["session_id"]

    # History
    history = _build_history(pg, session_id)

    # Gọi agent_gateway sync
    gateway_body = {
        "user_input": body.prompt,
        "agent_type": "chatbot_rag",
        "state": {
            "user_permissions": safe_permissions,
            "doc_filter":       body.doc_filter,
            "history":          history,
        },
    }
    try:
        async with httpx.AsyncClient(timeout=GATEWAY_TIMEOUT + 5) as client:
            resp = await client.post(f"{GATEWAY_URL}/agents/run/sync", json=gateway_body)
    except httpx.TimeoutException:
        log.error("gateway_timeout session=%s", session_id)
        raise HTTPException(504, detail="Chatbot không trả lời trong 30 giây")

    if resp.status_code == 504:
        raise HTTPException(504, detail="Chatbot không trả lời trong 30 giây")
    if resp.status_code == 502:
        raise HTTPException(502, detail="Không thể tạo câu trả lời, thử lại sau")
    if resp.status_code != 200:
        log.error("gateway_error status=%d session=%s", resp.status_code, session_id)
        raise HTTPException(502, detail="Lỗi agent gateway")

    # Trích xuất answer + sources từ cấu trúc {"result": {"response": {"answer": ..., "sources": [...]}}}
    data         = resp.json()
    resp_payload = (data.get("result") or {}).get("response") or {}
    answer       = resp_payload.get("answer") or "Không tìm thấy thông tin trong tài liệu."
    sources      = resp_payload.get("sources", [])

    # Lưu hội thoại (encrypted)
    enc_prompt, kv_prompt = encrypt(body.prompt)
    enc_answer, kv_answer = encrypt(answer)
    insert_message(pg, session_id, "user",      enc_prompt, kv_prompt, sources=None)
    insert_message(pg, session_id, "assistant", enc_answer, kv_answer, sources=sources)
    update_session_last_active(pg, session_id)

    return ChatResponse(
        answer=answer,
        sources=[SourceItem(**s) for s in sources],
        session_id=session_id,
    )


@router.get("/chat/sessions/{session_id}")
async def get_session_history(request: Request, session_id: str):
    pg   = request.app.state.postgres
    rows = fetch_messages(pg, session_id, limit=40)
    result = []
    for r in rows:
        try:
            content = decrypt(r["encrypted_content"], r["key_version"])
        except Exception:
            log.warning("chatbot.decrypt_fail session=%s version=%s", session_id, r.get("key_version"))
            continue
        result.append({
            "role":       r["role"],
            "content":    content,
            "sources":    r["sources"],
            "created_at": r["created_at"].isoformat() if r["created_at"] else None,
        })
    return result


@router.delete("/chat/sessions/{session_id}")
async def delete_session_endpoint(request: Request, session_id: str):
    pg      = request.app.state.postgres
    deleted = delete_session(pg, session_id)
    if not deleted:
        raise HTTPException(404, detail="Session không tồn tại")
    return {"success": True}
```

---

## File 2: `app_modules/chatbot_agent/main.py`

```python
from fastapi import FastAPI
from contextlib import asynccontextmanager

from shared.db.postgres import PostgresConnection
from shared.routers.chatbot_agent.router import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.postgres = PostgresConnection()
    yield
    app.state.postgres.close_all()


app = FastAPI(title="Chatbot Agent", lifespan=lifespan)
app.include_router(router)
```

**Chạy:**
```bash
uvicorn app_modules.chatbot_agent.main:app --port 8006 --reload
```

> Tham khảo `app_modules/survey_proposal/main.py` để xem pattern lifespan đầy đủ hơn nếu cần thêm cleanup.

---

## Schema DB đầy đủ (bổ sung `key_version`)

Schema trong `sys_analysis_chatbot_agent.md` thiếu `key_version`. Schema đúng:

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
    encrypted_content TEXT         NOT NULL,
    key_version       VARCHAR(20)  NOT NULL DEFAULT 'v1',   -- cần thiết cho decrypt
    sources           JSONB,
    created_at        TIMESTAMPTZ  DEFAULT NOW()
);
CREATE INDEX ON ca_chat_messages (session_id, created_at DESC);
```

---

## Test end-to-end (Postman)

**1. Lần đầu (không có session):**
```
POST http://localhost:8006/chat
{
  "prompt": "Quy trình lắp ráp là gì?",
  "username": "phong7098",
  "permissions": ["assembly"]
}
```
Expected: `200` với `answer`, `sources`, `session_id` mới.

**2. Tiếp tục session:**
```
POST http://localhost:8006/chat
{
  "prompt": "Bước đầu tiên cụ thể là gì?",
  "username": "phong7098",
  "permissions": ["assembly"],
  "session_id": "<session_id từ bước 1>"
}
```
Expected: `200`, có lịch sử hội thoại trong context LLM.

**3. Permissions rỗng → 422:**
```
POST http://localhost:8006/chat
{ "prompt": "test", "username": "phong7098", "permissions": [] }
```

**4. Permissions không có trong whitelist → 422:**
```
POST http://localhost:8006/chat
{ "prompt": "test", "username": "phong7098", "permissions": ["unknown_perm"] }
```

**5. Xem lịch sử:**
```
GET http://localhost:8006/chat/sessions/<session_id>
```

> Lưu ý: Test cần `CA_ENCRYPTION_KEY_V1` và `CA_ENCRYPTION_KEY_CURRENT` trong env.
> Không có key → `encryption.py` raise `RuntimeError` ngay khi import.

---

**Xong bước 4 → module hoàn chỉnh. Cập nhật checklist tại [tổng quan](../sys_analysis_chatbot_agent.md#c-checklist).**
