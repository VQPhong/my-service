"""Survey Proposal service - conversation logic, memory read/write, loop detection.

Handles:
  - PostgreSQL: conversation history (sp_survey_sessions)
  - Qdrant:     similar proposal recall per department
  - FalkorDB:   department pattern read + graph write on submit
  - LLM:        survey conversation turns via Ollama
  - Loop detection: Python-side stall tracking (no LLM dependency)
"""
from __future__ import annotations

import json
import logging
import re
import time as _time
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from shared.core.embedding import embed_query
from shared.core.setting_common import QDRANT_PROPOSAL_COLLECTION
from shared.repository.falkor.base import execute as falkor_execute, query as falkor_query
from shared.repository.postgresql.base import execute as pg_execute, fetch_all

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt (tiếng Việt)
# TODO: Load prompt từ database thay vì hardcode tại đây
# ---------------------------------------------------------------------------

_SURVEY_SYSTEM_PROMPT = """\
Bạn là trợ lý thu thập yêu cầu phần mềm của công ty. Nhiệm vụ: hỏi và điền vào một đề xuất phần mềm gồm 6 trường.
Luôn trả lời và hỏi bằng tiếng Việt, thân thiện và ngắn gọn.

**Định nghĩa từng trường:**
- title: Tiêu đề ngắn gọn (10–150 ký tự), mô tả rõ chức năng cần làm.
- goal: Mục tiêu cụ thể, nêu rõ outcome có thể đo lường. KHÔNG chỉ là từ chung như "cải thiện", "tiết kiệm" mà không có context.
- current_process: Mô tả vấn đề/quy trình đang xảy ra, có ít nhất 1 bước hoặc ví dụ cụ thể.
- expected_process: Giải pháp mong đợi, có ít nhất 1 bước hoặc kết quả cụ thể.
- department: Tên hoặc mã phòng ban (không được rỗng).
- priority: Phải là một trong: "Gấp", "Bình thường", "Thấp".

**Quy tắc cập nhật updated_draft - ĐÂY LÀ QUY TẮC QUAN TRỌNG NHẤT:**
- Luôn copy toàn bộ giá trị từ "Current draft" vào updated_draft trước.
- Nếu user vừa cung cấp thông tin cho trường nào → ghi đè bằng giá trị tốt nhất bạn trích xuất được.
- Chỉ để null nếu trường đó THỰC SỰ chưa có thông tin nào từ đầu cuộc hội thoại.
- KHÔNG bao giờ xóa/null một trường đã có giá trị, dù giá trị đó chưa đạt chất lượng.
- quality_issues là nhận xét riêng - một trường vừa có giá trị vừa có quality_issue là hoàn toàn bình thường.

**Quy tắc đánh giá:**
1. Sau khi cập nhật, kiểm tra từng trường có giá trị: nếu nội dung vague, mơ hồ, thiếu cụ thể → ghi vào quality_issues.
2. Nếu còn trường null hoặc có quality_issues → next_action = "ask", response_to_user là câu hỏi tập trung vào 1-2 vấn đề quan trọng nhất.
3. Chỉ next_action = "complete" khi TẤT CẢ 6 trường có giá trị VÀ quality_issues rỗng.
4. Luôn trả lời và hỏi bằng tiếng Việt, thân thiện.

**Output:** Chỉ trả về JSON, không có text nào ngoài JSON.
{
  "updated_draft": {
    "title": null,
    "goal": null,
    "current_process": null,
    "expected_process": null,
    "department": null,
    "priority": null
  },
  "quality_issues": {},
  "next_action": "ask",
  "response_to_user": "..."
}"""

# ---------------------------------------------------------------------------
# PostgreSQL helpers
# ---------------------------------------------------------------------------

def ensure_sessions_table() -> None:
    """Create sp_survey_sessions table + index if they don't exist."""
    pg_execute("""
        CREATE TABLE IF NOT EXISTS sp_survey_sessions (
            id         SERIAL PRIMARY KEY,
            username   TEXT        NOT NULL,
            session_id TEXT        NOT NULL,
            turn_index INT         NOT NULL,
            role       TEXT        NOT NULL,
            content    TEXT        NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)
    pg_execute("""
        CREATE INDEX IF NOT EXISTS idx_sp_survey_sessions_user
            ON sp_survey_sessions (username, created_at DESC)
    """)
    logger.info("sp_survey_sessions table ready")


def load_history(username: str, limit: int = 10) -> list[dict]:
    """Return last N turns across all sessions for username, oldest first."""
    rows = fetch_all(
        """
        SELECT role, content FROM (
            SELECT role, content, created_at
            FROM sp_survey_sessions
            WHERE username = %s
            ORDER BY created_at DESC
            LIMIT %s
        ) sub ORDER BY created_at ASC
        """,
        (username, limit),
    )
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def save_turn(
    username: str,
    session_id: str,
    turn_index: int,
    role: str,
    content: str,
) -> None:
    """Persist one conversation turn to PostgreSQL."""
    try:
        pg_execute(
            """
            INSERT INTO sp_survey_sessions (username, session_id, turn_index, role, content)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (username, session_id, turn_index, role, content),
        )
    except Exception as e:
        logger.error(f"save_turn failed: {e}", exc_info=True)


# ---------------------------------------------------------------------------
# Qdrant helpers - similar proposal recall
# ---------------------------------------------------------------------------

def search_similar_proposals(
    client: QdrantClient,
    department: str,
    collection: str = QDRANT_PROPOSAL_COLLECTION,
    limit: int = 3,
) -> list[dict]:
    """Return top similar active proposals from the same department."""
    try:
        vector = embed_query(department)
        result = client.query_points(
            collection_name=collection,
            query=vector,
            limit=limit,
            score_threshold=0.3,
            query_filter=Filter(must=[
                FieldCondition(key="status",     match=MatchValue(value="active")),
                FieldCondition(key="department", match=MatchValue(value=department)),
            ]),
            with_payload=True,
        )
        return [
            {"title": (p.payload or {}).get("title", ""), "score": round(p.score, 2)}
            for p in result.points
        ]
    except Exception as e:
        logger.warning(f"search_similar_proposals failed: {e}")
        return []


# ---------------------------------------------------------------------------
# FalkorDB helpers - department patterns
# ---------------------------------------------------------------------------

def get_dept_patterns(graph, department: str, limit: int = 5) -> list[dict]:
    """Return recent proposals for a department from FalkorDB."""
    logger.info(f"Dept 2: {department}")
    try:
        rows = falkor_query(
            graph,
            "MATCH (d:Department {name: $dept})-[:HAS_PROPOSAL]->(p:Proposal) "
            "RETURN p.title AS title, p.priority AS priority "
            "ORDER BY p.submitted_at DESC "
            f"LIMIT {limit}",
            {"dept": department},
        )
        return rows
    except Exception as e:
        logger.warning(f"get_dept_patterns failed: {e}")
        return []


def write_falkor_pattern(
    graph,
    username: str,
    department: str,
    title: str,
    priority: str,
) -> None:
    """Merge User → Department → Proposal nodes after a proposal is submitted."""
    try:
        falkor_execute(
            graph,
            """
            MERGE (u:User {username: $username})
            MERGE (d:Department {name: $dept})
            MERGE (p:Proposal {title: $title})
              SET p.priority = $priority, p.submitted_at = $ts
            MERGE (u)-[:BELONGS_TO]->(d)
            MERGE (u)-[:SUBMITTED]->(p)
            MERGE (d)-[:HAS_PROPOSAL]->(p)
            """,
            {
                "username": username,
                "dept":     department,
                "title":    title,
                "priority": priority,
                "ts":       int(_time.time()),
            },
        )
    except Exception as e:
        logger.error(f"write_falkor_pattern failed: {e}", exc_info=True)


# ---------------------------------------------------------------------------
# Memory context builder
# ---------------------------------------------------------------------------

def build_memory_context(
    username: str,
    history: list[dict],
    similar: list[dict],
    patterns: list[dict],
    department: str,
) -> str:
    parts: list[str] = []

    if history:
        lines = "\n".join(f"{t['role']}: {t['content']}" for t in history)
        parts.append(f"[MEMORY - Lịch sử gần đây của {username}]\n<conversation_history>\n{lines}\n</conversation_history>")

    if similar:
        items = "\n".join(f'- "{s["title"]}" (score={s["score"]})' for s in similar)
        parts.append(f"[MEMORY - Proposals tương tự từ phòng {department}]\n{items}")

    if patterns:
        items = "\n".join(f'- "{p["title"]}" (priority={p["priority"]})' for p in patterns)
        parts.append(f"[MEMORY - Pattern phòng {department}]\n{items}")

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def call_survey_llm(
    ollama_client: OllamaClient,
    model: str,
    draft: dict,
    user_input: str,
    memory_context: str = "",
) -> dict:
    """Call Ollama with the survey system prompt. Returns parsed JSON dict."""
    prefix = f"{memory_context}\n\n" if memory_context else ""
    user_msg = (
        f"{prefix}"
        f"Current draft:\n{json.dumps(draft, ensure_ascii=False, indent=2)}\n\n"
        f"<user_input>\n{user_input}\n</user_input>"
    )

    # logger.info(f"user_msg: {user_msg}")
    response = ollama_client.chat(
        model=model,
        messages=[
            {"role": "system", "content": _SURVEY_SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ],
        format="json",
        options={"temperature": 0},
    )

    content = response.message.content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content.strip())
    content = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", content)
    result = json.loads(content)
    if not isinstance(result, dict):
        raise ValueError(f"LLM returned unexpected structure: expected dict, got {type(result).__name__}")
    return result


# ---------------------------------------------------------------------------
# Loop detection
# ---------------------------------------------------------------------------

def detect_loop(
    changed: list[str],
    current_issues: dict,
    prev_issue_keys: set[str],
    stall_count: int,
    threshold: int = 3,
) -> tuple[int, set[str], bool]:
    """Update stall counter and return (new_stall_count, new_prev_keys, loop_detected).

    Stall condition: no fields were updated AND quality issue keys unchanged.
    """
    current_keys = set(current_issues.keys())
    if not changed and current_keys == prev_issue_keys:
        stall_count += 1
    else:
        stall_count = 0

    loop_detected = stall_count >= threshold
    return stall_count, current_keys, loop_detected
