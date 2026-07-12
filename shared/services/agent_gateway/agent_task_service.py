"""PostgreSQL state machine for ag_agent_tasks.

Status codes:  0=PENDING  1=RUNNING  2=DONE  3=FAILED
"""
from __future__ import annotations

import logging
from typing import Optional

from shared.repository.postgresql.base import execute, fetch_one

logger = logging.getLogger(__name__)

MAX_RETRY        = 5
BACKOFF_BASE_SEC = 30


def ensure_agent_tasks_table() -> None:
    execute("""
        CREATE TABLE IF NOT EXISTS ag_agent_tasks (
            id         SERIAL       PRIMARY KEY,
            task_id    UUID         NOT NULL UNIQUE DEFAULT gen_random_uuid(),
            agent_type TEXT         NOT NULL,
            input      JSONB        NOT NULL,
            status     SMALLINT     NOT NULL DEFAULT 0,
            result     JSONB,
            error      TEXT,
            retry      INT          NOT NULL DEFAULT 0,
            permanent  BOOLEAN      NOT NULL DEFAULT FALSE,
            next_retry TIMESTAMPTZ,
            stuck_at   TIMESTAMPTZ,
            created_at TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ  NOT NULL DEFAULT NOW()
        )
    """)
    execute("""
        CREATE INDEX IF NOT EXISTS idx_ag_agent_tasks_claim
            ON ag_agent_tasks (status, next_retry)
            WHERE status IN (0, 3) AND permanent = FALSE
    """)
    execute("""
        CREATE INDEX IF NOT EXISTS idx_ag_agent_tasks_stuck
            ON ag_agent_tasks (stuck_at)
            WHERE status = 1
    """)
    logger.info("ag_agent_tasks table ready")


def create_task(agent_type: str, input_payload: dict) -> str:
    """INSERT a new task. Returns task_id (UUID string)."""
    import json
    row = execute(
        "INSERT INTO ag_agent_tasks (agent_type, input) VALUES (%s, %s) RETURNING task_id",
        (agent_type, json.dumps(input_payload)),
    )
    task_id = str(row["task_id"])
    logger.info(f"create_task: agent_type={agent_type} task_id={task_id}")
    return task_id


def claim_task() -> Optional[dict]:
    """Atomically claim one PENDING or retry-ready FAILED task. Returns row dict or None."""
    return execute("""
        WITH claimed AS (
            SELECT id FROM ag_agent_tasks
            WHERE  (status = 0 OR (status = 3 AND permanent = FALSE AND next_retry <= NOW()))
            ORDER BY created_at
            LIMIT 1
            FOR UPDATE SKIP LOCKED
        )
        UPDATE ag_agent_tasks
        SET    status   = 1,
               stuck_at = NOW(),
               updated_at = NOW()
        FROM   claimed
        WHERE  ag_agent_tasks.id = claimed.id
        RETURNING ag_agent_tasks.id, task_id::text, agent_type, input, retry
    """)


def get_task(task_id: str) -> Optional[dict]:
    return fetch_one(
        "SELECT id, task_id::text, agent_type, status, result, error, retry, created_at, updated_at "
        "FROM ag_agent_tasks WHERE task_id = %s::uuid",
        (task_id,),
    )


def on_success(row_id: int, result: dict) -> None:
    import json
    execute(
        "UPDATE ag_agent_tasks SET status=2, result=%s, stuck_at=NULL, updated_at=NOW() WHERE id=%s",
        (json.dumps(result), row_id),
    )
    logger.info(f"on_success: row={row_id}")


def on_failure(row_id: int, error: str, permanent: bool = False) -> None:
    if permanent:
        execute(
            "UPDATE ag_agent_tasks SET status=3, permanent=TRUE, error=%s, stuck_at=NULL, updated_at=NOW() WHERE id=%s",
            (error[:2000], row_id),
        )
        logger.warning(f"on_failure (permanent): row={row_id} error={error[:120]}")
    else:
        execute(f"""
            UPDATE ag_agent_tasks
            SET    status     = CASE WHEN retry + 1 >= {MAX_RETRY} THEN 3 ELSE 0 END,
                   retry      = retry + 1,
                   next_retry = CASE
                                    WHEN retry + 1 < {MAX_RETRY}
                                    THEN NOW() + (({BACKOFF_BASE_SEC} * (2 ^ (retry + 1))) || ' seconds')::INTERVAL
                                    ELSE NULL
                                END,
                   error      = LEFT(%s, 2000),
                   stuck_at   = NULL,
                   updated_at = NOW()
            WHERE  id = %s AND status = 1
        """, (error, row_id))
        logger.warning(f"on_failure: row={row_id} error={error[:120]}")


def reset_stuck_tasks(timeout_minutes: int = 15) -> int:
    """Reset tasks stuck in RUNNING for longer than timeout_minutes. Returns count reset."""
    row = execute(f"""
        WITH reset AS (
            UPDATE ag_agent_tasks
            SET    status    = 0,
                   stuck_at  = NULL,
                   updated_at = NOW()
            WHERE  status   = 1
              AND  stuck_at < NOW() - INTERVAL '{timeout_minutes} minutes'
            RETURNING id
        )
        SELECT COUNT(*) AS cnt FROM reset
    """)
    count = int(row["cnt"]) if row else 0
    return count
