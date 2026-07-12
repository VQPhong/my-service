"""PostgreSQL state machine for IngestTasks.

Status codes  (PipelineStatus):
    0 = PENDING  |  1 = PROCESSING  |  2 = DONE  |  3 = FAILED

target codes  (IngestTarget):
    0 = NONE  |  1 = QDRANT_ONLY  |  2 = QDRANT_FALKOR
"""
from __future__ import annotations

import logging
from typing import Optional

from shared.repository.postgresql.base import execute, fetch_all, fetch_one

logger = logging.getLogger(__name__)

MAX_RETRY = 5
BACKOFF_BASE_SEC = 30

MAX_CALLBACK_RETRY = 10
CALLBACK_BACKOFF_BASE_SEC = 30


def create_task(dto) -> Optional[str]:  # noqa: ANN001
    """INSERT qi_ingest_tasks. Returns row id (UUID str) or None if already exists.

    Conflict target is (source_id, version_num): prevents duplicate tasks when
    two simultaneous requests arrive for the same document version.
    """
    qdrant_status = 0 if dto.target in (1, 2) else None
    falkor_status = 0 if dto.target == 2 else None

    sql = """
        INSERT INTO qi_ingest_tasks
            (task_id, source_id, file_name, file_content,
             version_num, content_hash,
             prev_chunk_count, permission, target,
             callback_url, abp_entity_id,
             qdrant_status, falkor_status)
        VALUES
            (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (source_id, version_num) DO NOTHING
        RETURNING id
    """
    row = execute(sql, (
        str(dto.task_id), dto.source_id, dto.file_name, dto.file_content,
        dto.version_num, dto.content_hash,
        dto.prev_chunk_count, dto.permission,
        dto.target, dto.callback_url, dto.abp_entity_id,
        qdrant_status, falkor_status,
    ))
    if row:
        logger.info(f"create_task: inserted task_id={dto.task_id} source={dto.source_id} v{dto.version_num}")
    else:
        logger.info(f"create_task: conflict - source={dto.source_id} v{dto.version_num} already exists")
    return str(row["id"]) if row else None


def get_task(task_id: str) -> Optional[dict]:
    sql = """
        SELECT id, task_id, source_id, file_name, version_num, content_hash,
               prev_chunk_count, permission, target,
               callback_url, callback_status, callback_attempts,
               qdrant_status, qdrant_retry, qdrant_error,
               falkor_status, falkor_retry, falkor_error,
               chunk_count,
               created_at, updated_at
        FROM qi_ingest_tasks
        WHERE task_id = %s
    """
    return fetch_one(sql, (task_id,))


# ---------------------------------------------------------------------------
# Qdrant worker
# ---------------------------------------------------------------------------

def claim_qdrant() -> Optional[dict]:
    """Atomically claim one PENDING Qdrant task. Returns row dict or None.

    Excludes source_ids that already have a task in PROCESSING (qdrant_status=1)
    to prevent concurrent processing of the same document.
    """
    sql = """
        WITH claimed AS (
            SELECT id FROM qi_ingest_tasks t
            WHERE  target          IN (1, 2)
              AND  qdrant_status    = 0
              AND  (qdrant_next_retry IS NULL OR qdrant_next_retry <= NOW())
              AND  NOT EXISTS (
                       SELECT 1 FROM qi_ingest_tasks t2
                       WHERE  t2.source_id     = t.source_id
                         AND  t2.qdrant_status = 1
                   )
            ORDER BY created_at
            LIMIT 1
            FOR UPDATE SKIP LOCKED
        )
        UPDATE qi_ingest_tasks
        SET    qdrant_status     = 1,
               qdrant_next_retry = NULL,
               updated_at        = NOW()
        FROM   claimed
        WHERE  qi_ingest_tasks.id   = claimed.id
        RETURNING
            qi_ingest_tasks.id, task_id, source_id, file_name, file_content,
            version_num, content_hash, chunk_count, prev_chunk_count,
            permission, target, callback_url
    """
    return execute(sql)


def on_success_qdrant(row_id: str, chunk_count: int):
    sql = """
        UPDATE qi_ingest_tasks
        SET    qdrant_status = 2,
               chunk_count   = %s,
               updated_at    = NOW()
        WHERE  id            = %s
          AND  qdrant_status = 1
    """
    execute(sql, (chunk_count, row_id))
    logger.info(f"on_success_qdrant: row={row_id} chunk_count={chunk_count}")


def get_latest_version(source_id: str) -> Optional[dict]:
    """Return {version_num, chunk_count} of the latest task for source_id, or None."""
    sql = """
        SELECT version_num, chunk_count FROM qi_ingest_tasks
        WHERE  source_id = %s
        ORDER BY version_num DESC
        LIMIT 1
    """
    return fetch_one(sql, (source_id,))


def get_task_by_source_version(source_id: str, version_num: int) -> Optional[dict]:
    """Lookup task by (source_id, version_num) - used when create_task hits a conflict."""
    sql = """
        SELECT id, task_id, source_id, version_num, target,
               qdrant_status, falkor_status, chunk_count,
               qdrant_error, falkor_error,
               created_at, updated_at
        FROM qi_ingest_tasks
        WHERE source_id = %s AND version_num = %s
    """
    return fetch_one(sql, (source_id, version_num))


def find_done_by_hash(source_id: str, content_hash: str) -> Optional[int]:
    """Return chunk_count of the latest DONE Qdrant task with the same content_hash, or None."""
    sql = """
        SELECT chunk_count FROM qi_ingest_tasks
        WHERE  source_id     = %s
          AND  content_hash  = %s
          AND  qdrant_status = 2
        ORDER BY version_num DESC
        LIMIT 1
    """
    row = fetch_one(sql, (source_id, content_hash))
    return row["chunk_count"] if row else None


def on_failure_qdrant(row_id: str, error_msg: str):
    sql = """
        UPDATE qi_ingest_tasks
        SET    qdrant_status     = CASE WHEN qdrant_retry + 1 >= %s THEN 3 ELSE 0 END,
               qdrant_retry      = qdrant_retry + 1,
               qdrant_next_retry = CASE
                                       WHEN qdrant_retry + 1 < %s
                                       THEN NOW() + ((%s * (2 ^ (qdrant_retry + 1))) || ' seconds')::INTERVAL
                                       ELSE NULL
                                   END,
               qdrant_error      = LEFT(%s, 2000),
               updated_at        = NOW()
        WHERE  id            = %s
          AND  qdrant_status = 1
    """
    execute(sql, (MAX_RETRY, MAX_RETRY, BACKOFF_BASE_SEC, error_msg, row_id))


# ---------------------------------------------------------------------------
# Falkor worker
# ---------------------------------------------------------------------------

def claim_falkor() -> Optional[dict]:
    sql = """
        WITH claimed AS (
            SELECT id FROM qi_ingest_tasks
            WHERE  target          = 2
              AND  qdrant_status   = 2
              AND  falkor_status   = 0
              AND  (falkor_next_retry IS NULL OR falkor_next_retry <= NOW())
            ORDER BY created_at
            LIMIT 1
            FOR UPDATE SKIP LOCKED
        )
        UPDATE qi_ingest_tasks
        SET    falkor_status     = 1,
               falkor_next_retry = NULL,
               updated_at        = NOW()
        FROM   claimed
        WHERE  qi_ingest_tasks.id   = claimed.id
        RETURNING qi_ingest_tasks.id, task_id, source_id, file_name,
                  version_num, chunk_count, permission, callback_url
    """
    return execute(sql)


def on_success_falkor(row_id: str):
    sql = """
        UPDATE qi_ingest_tasks
        SET    falkor_status = 2, updated_at = NOW()
        WHERE  id = %s AND falkor_status = 1
    """
    execute(sql, (row_id,))
    logger.info(f"on_success_falkor: row={row_id}")


def on_failure_falkor(row_id: str, error_msg: str):
    sql = """
        UPDATE qi_ingest_tasks
        SET    falkor_status     = CASE WHEN falkor_retry + 1 >= %s THEN 3 ELSE 0 END,
               falkor_retry      = falkor_retry + 1,
               falkor_next_retry = CASE
                                       WHEN falkor_retry + 1 < %s
                                       THEN NOW() + ((%s * (2 ^ (falkor_retry + 1))) || ' seconds')::INTERVAL
                                       ELSE NULL
                                   END,
               falkor_error      = LEFT(%s, 2000),
               updated_at        = NOW()
        WHERE  id = %s AND falkor_status = 1
    """
    execute(sql, (MAX_RETRY, MAX_RETRY, BACKOFF_BASE_SEC, error_msg, row_id))


# ---------------------------------------------------------------------------
# Manual reset
# ---------------------------------------------------------------------------

def reset_task(task_id: str) -> bool:
    """Reset a FAILED task back to PENDING. Returns True if a row was updated."""
    sql = """
        UPDATE qi_ingest_tasks
        SET    qdrant_status     = CASE WHEN qdrant_status = 3 THEN 0 ELSE qdrant_status END,
               qdrant_retry      = CASE WHEN qdrant_status = 3 THEN 0 ELSE qdrant_retry END,
               qdrant_next_retry = CASE WHEN qdrant_status = 3 THEN NULL ELSE qdrant_next_retry END,
               qdrant_error      = CASE WHEN qdrant_status = 3 THEN NULL ELSE qdrant_error END,
               falkor_status     = CASE WHEN falkor_status = 3 THEN 0 ELSE falkor_status END,
               falkor_retry      = CASE WHEN falkor_status = 3 THEN 0 ELSE falkor_retry END,
               falkor_next_retry = CASE WHEN falkor_status = 3 THEN NULL ELSE falkor_next_retry END,
               falkor_error      = CASE WHEN falkor_status = 3 THEN NULL ELSE falkor_error END,
               updated_at        = NOW()
        WHERE  task_id = %s
          AND  (qdrant_status = 3 OR falkor_status = 3)
        RETURNING id
    """
    return execute(sql, (task_id,)) is not None


# ---------------------------------------------------------------------------
# Callback
# ---------------------------------------------------------------------------

def mark_callback_done(row_id: str):
    sql = """
        UPDATE qi_ingest_tasks
        SET    callback_status = 1, updated_at = NOW()
        WHERE  id = %s
    """
    execute(sql, (row_id,))


def mark_callback_failed(row_id: str, error: str, attempts: int):
    status = 2 if attempts >= MAX_CALLBACK_RETRY else 0
    sql = """
        UPDATE qi_ingest_tasks
        SET    callback_status     = %s,
               callback_attempts   = %s,
               callback_error      = LEFT(%s, 2000),
               callback_next_retry = CASE
                                         WHEN %s < %s
                                         THEN NOW() + ((%s * (2 ^ %s)) || ' seconds')::INTERVAL
                                         ELSE NULL
                                     END,
               updated_at          = NOW()
        WHERE  id = %s
    """
    execute(sql, (
        status, attempts, error,
        attempts, MAX_CALLBACK_RETRY,
        CALLBACK_BACKOFF_BASE_SEC, attempts,
        row_id,
    ))


def get_pending_callbacks() -> list[dict]:
    """Return tasks that are pipeline-complete and have unsent callback."""
    sql = """
        SELECT id, task_id, target,
               qdrant_status, falkor_status, chunk_count,
               qdrant_error, falkor_error,
               file_name, abp_entity_id,
               callback_url, callback_attempts
        FROM qi_ingest_tasks
        WHERE callback_url IS NOT NULL
          AND callback_status = 0
          AND (callback_next_retry IS NULL OR callback_next_retry <= NOW())
          AND (
              (target = 1 AND qdrant_status IN (2, 3))
           OR (target = 2 AND qdrant_status IN (2, 3) AND falkor_status IN (2, 3))
          )
        ORDER BY created_at
        LIMIT 20
    """
    return fetch_all(sql)
