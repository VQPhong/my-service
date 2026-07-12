import sqlite3
from enum import IntEnum
from pathlib import Path

# Đặt tại project-root/localdb/sqlite/ - được tạo tự động tại startup.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_DIR  = _PROJECT_ROOT / "localdb" / "sqlite"
DB_PATH = DB_DIR / "zone_monitor.db"


class EventStatus(IntEnum):
    NEW     = 0  # mới ghi, chưa xử lý
    PENDING = 1  # đang chờ đồng bộ lên SSMS
    SYNCED  = 2  # đã đồng bộ xong


def get_connection() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def ensure_db() -> None:
    """
    Tạo thư mục và bảng nếu chưa tồn tại.
    Gọi một lần tại startup trước mọi thao tác DB.
    """
    DB_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS zone_events (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id   TEXT    NOT NULL,
                zone_id     TEXT    NOT NULL,
                pose_id     INTEGER,
                is_absent   INTEGER NOT NULL DEFAULT 0
                                CHECK(is_absent IN (0, 1)),
                status      INTEGER NOT NULL DEFAULT 0,
                created_at  TEXT    NOT NULL,
                updated_at  TEXT
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_zone_events_lookup
            ON zone_events (camera_id, zone_id, created_at)
        """)
        conn.commit()
    finally:
        conn.close()
