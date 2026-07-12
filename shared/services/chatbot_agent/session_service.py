"""Session CRUD for chatbot_agent.

Uses shared/repository/postgresql/base.py helpers - no manual cursor management.
"""
from __future__ import annotations

import json
import uuid

from shared.repository.postgresql.base import execute, fetch_all, fetch_one


def get_or_create_session(username: str, session_id: str | None) -> dict:
    """Return existing session or create a new one.

    If session_id is None or not found, a new session is created.
    Always returns a dict with keys: id, session_id, username.
    """
    if session_id:
        row = fetch_one(
            "SELECT id, session_id, username FROM ca_chat_sessions WHERE session_id = %s",
            (session_id,),
        )
        if row:
            return row

    sid = session_id or str(uuid.uuid4())
    row = execute(
        """
        INSERT INTO ca_chat_sessions (session_id, username)
        VALUES (%s, %s)
        ON CONFLICT (session_id) DO UPDATE SET username = EXCLUDED.username
        RETURNING id, session_id, username
        """,
        (sid, username),
    )
    return row


def fetch_messages(session_id: str, limit: int = 20) -> list[dict]:
    """Return messages ordered oldest → newest (for LLM history)."""
    rows = fetch_all(
        """
        SELECT role, encrypted_content, key_version, sources, created_at
        FROM ca_chat_messages
        WHERE session_id = %s
        ORDER BY created_at DESC
        LIMIT %s
        """,
        (session_id, limit),
    )
    return list(reversed(rows))


def insert_message(
    session_id:        str,
    role:              str,
    encrypted_content: str,
    key_version:       str,
    sources:           list | None = None,
) -> None:
    sources_json = json.dumps(sources) if sources is not None else None
    execute(
        """
        INSERT INTO ca_chat_messages (session_id, role, encrypted_content, key_version, sources)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (session_id, role, encrypted_content, key_version, sources_json),
    )


def update_session_last_active(session_id: str) -> None:
    execute(
        "UPDATE ca_chat_sessions SET last_active = NOW() WHERE session_id = %s",
        (session_id,),
    )


def delete_session(session_id: str) -> bool:
    """Delete session and all messages (CASCADE). Returns True if found and deleted."""
    row = execute(
        "DELETE FROM ca_chat_sessions WHERE session_id = %s RETURNING id",
        (session_id,),
    )
    return row is not None


def ensure_ca_tables() -> None:
    execute("""
        CREATE TABLE IF NOT EXISTS ca_chat_sessions (
            id          SERIAL       PRIMARY KEY,
            session_id  UUID         NOT NULL DEFAULT gen_random_uuid() UNIQUE,
            username    VARCHAR(100) NOT NULL,
            created_at  TIMESTAMPTZ  DEFAULT NOW(),
            last_active TIMESTAMPTZ  DEFAULT NOW()
        )
    """)
    execute("""
        CREATE INDEX IF NOT EXISTS idx_ca_sessions_username
        ON ca_chat_sessions (username)
    """)
    execute("""
        CREATE TABLE IF NOT EXISTS ca_chat_messages (
            id                SERIAL      PRIMARY KEY,
            session_id        UUID        NOT NULL
                              REFERENCES ca_chat_sessions(session_id) ON DELETE CASCADE,
            role              VARCHAR(20) NOT NULL CHECK (role IN ('user', 'assistant')),
            encrypted_content TEXT        NOT NULL,
            key_version       VARCHAR(20) NOT NULL DEFAULT 'v1',
            sources           JSONB,
            created_at        TIMESTAMPTZ DEFAULT NOW()
        )
    """)
    execute("""
        CREATE INDEX IF NOT EXISTS idx_ca_messages_session_time
        ON ca_chat_messages (session_id, created_at DESC)
    """)
