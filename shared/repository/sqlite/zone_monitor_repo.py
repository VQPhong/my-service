"""SQLite query helpers for zone_monitor events."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Optional

from shared.db.sqlite.zone_monitor_conn import get_connection


def fetch_zone_events(
    camera_id: str,
    zone_id: Optional[str] = None,
    from_dt: Optional[datetime] = None,
    to_dt: Optional[datetime] = None,
) -> list[sqlite3.Row]:
    """Return zone_events rows ordered by zone_id, created_at ASC."""
    sql = """
        SELECT camera_id, zone_id, is_absent, created_at
        FROM zone_events
        WHERE camera_id = ?
    """
    params: list = [camera_id]

    if zone_id is not None:
        sql += " AND zone_id = ?"
        params.append(zone_id)
    if from_dt is not None:
        sql += " AND created_at >= ?"
        params.append(from_dt.isoformat())
    if to_dt is not None:
        sql += " AND created_at <= ?"
        params.append(to_dt.isoformat())

    sql += " ORDER BY zone_id, created_at ASC"

    conn = get_connection()
    try:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()
