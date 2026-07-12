"""
PostgreSQL base query helpers - eliminates connection/cursor boilerplate.

SQL injection prevention:
  Always pass values via the `params` argument (tuple/list).
  NEVER format values into the sql string with f-strings or % operator.
  psycopg2 escapes params automatically when passed separately.
"""
from __future__ import annotations

from typing import Optional

from shared.db.postgres import PostgresConnection

_pg: Optional[PostgresConnection] = None


def set_pg(pg: PostgresConnection) -> None:
    """Register the module-level PostgresConnection singleton.

    Call once in module startup after app.state.postgres.connect().
    Services import only from this module - never from shared.db directly.
    """
    global _pg
    _pg = pg


def _get_pg() -> PostgresConnection:
    if _pg is None:
        raise RuntimeError(
            "PostgresConnection not initialized. "
            "Call shared.repository.postgresql.base.set_pg() in your module startup."
        )
    return _pg


def fetch_one(sql: str, params=None) -> Optional[dict]:
    """Execute SELECT, return the first row as a dict or None."""
    pg = _get_pg()
    with pg.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            row = cur.fetchone()
            if not row:
                return None
            cols = [desc[0] for desc in cur.description]
            return dict(zip(cols, row))


def fetch_all(sql: str, params=None) -> list[dict]:
    """Execute SELECT, return all rows as a list of dicts."""
    pg = _get_pg()
    with pg.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
            if not rows:
                return []
            cols = [desc[0] for desc in cur.description]
            return [dict(zip(cols, r)) for r in rows]


def execute(sql: str, params=None) -> Optional[dict]:
    """Execute INSERT/UPDATE/DELETE with auto-commit.

    Returns the first row from RETURNING as a dict, or None if no row returned.
    Rolls back on any exception so the connection is returned to the pool in a
    clean state (avoids InFailedSqlTransaction on subsequent pool reuse).
    """
    pg = _get_pg()
    row = None
    cols = None
    with pg.get_conn() as conn:
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                if cur.description:
                    row = cur.fetchone()
                    if row:
                        cols = [desc[0] for desc in cur.description]
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    if row and cols:
        return dict(zip(cols, row))
    return None
