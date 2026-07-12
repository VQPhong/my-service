from __future__ import annotations

import logging

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app_modules.chatbot_agent.setting import (
    ALLOWED_PERMISSIONS, GATEWAY_URL, GATEWAY_TIMEOUT,
)
from shared.services.chatbot_agent.session_service import (
    get_or_create_session, fetch_messages, insert_message, update_session_last_active,
    delete_session,
)
from shared.services.chatbot_agent.encryption import encrypt, decrypt

log = logging.getLogger(__name__)
router = APIRouter(tags=["chatbot"])


class ChatRequest(BaseModel):
    prompt:      str
    username:    str
    permissions: list[str]
    session_id:  str | None = None
    file_names:  list[str] | None = None   # filter retrieval to these documents (empty = all)


class SourceItem(BaseModel):
    file_name: str
    path:      list[str]   # heading breadcrumb as ordered list ["h1", "h2", ...]
    content:   str


class ChatResponse(BaseModel):
    answer:     str
    sources:    list[SourceItem]
    citations:  list[int] = []   # 0-based indices into sources[] cited in the answer
    session_id: str
    agent_type: str = "chatbot_rag"


def _sanitize_permissions(raw: list[str]) -> list[str]:
    # TODO [TECH DEBT]: trust client temporarily - replace with token-based auth
    return [p for p in raw if p in ALLOWED_PERMISSIONS]


def _build_history(session_id: str) -> list[dict]:
    rows = fetch_messages(session_id, limit=20)
    history = []
    for r in rows:
        try:
            content = decrypt(r["encrypted_content"], r["key_version"])
        except Exception:
            log.warning("chatbot.decrypt_fail session=%s version=%s", session_id, r.get("key_version"))
            continue
        history.append({"role": r["role"], "content": content})
    return history


@router.post("/chat", response_model=ChatResponse)
async def chat(request: Request, body: ChatRequest):
    if not body.username:
        raise HTTPException(422, detail="username không được rỗng")
    if not body.permissions:
        raise HTTPException(422, detail="permissions không được rỗng")

    safe_permissions = _sanitize_permissions(body.permissions)
    if not safe_permissions:
        raise HTTPException(422, detail="Không có permission hợp lệ")

    log.info("chat_request username=%s session_id=%s", body.username, body.session_id)

    session    = get_or_create_session(body.username, body.session_id)
    session_id = session["session_id"]

    history = _build_history(session_id)

    gateway_body = {
        "user_input": body.prompt,
        "agent_type": "chatbot_rag",
        "state": {
            "user_permissions": safe_permissions,
            "file_names":       body.file_names,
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

    data         = resp.json()
    resp_payload = (data.get("result") or {}).get("response") or {}
    answer       = resp_payload.get("answer") or "Không tìm thấy thông tin trong tài liệu."
    sources      = resp_payload.get("sources", [])
    citations    = resp_payload.get("citations", [])

    enc_prompt, kv_prompt = encrypt(body.prompt)
    enc_answer, kv_answer = encrypt(answer)
    insert_message(session_id, "user",      enc_prompt, kv_prompt, sources=None)
    insert_message(session_id, "assistant", enc_answer, kv_answer, sources=sources)
    update_session_last_active(session_id)

    return ChatResponse(
        answer=answer,
        sources=[SourceItem(**s) for s in sources],
        citations=citations,
        session_id=session_id,
    )


@router.get("/chat/sessions/{session_id}")
async def get_session_history(request: Request, session_id: str):
    rows = fetch_messages(session_id, limit=40)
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
    deleted = delete_session(session_id)
    if not deleted:
        raise HTTPException(404, detail="Session không tồn tại")
    return {"success": True}
