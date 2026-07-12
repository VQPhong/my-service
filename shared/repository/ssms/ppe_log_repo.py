import time
from datetime import datetime, date, time as time_type
from typing import Optional

from shared.db.ssms.production_conn import get_connection
from shared.core.setting import DB_RETRY_COUNT, DB_RETRY_DELAY_SEC


class PpeLogRepository:
    """
    Repository cho các bảng log PPE:
      Db_PPE_RunLog, Db_PPE_DetectionLog, Db_PPE_ImagePath, Db_PPE_ViolationSummary
    """

    # --------------------------- Retry helper --------------------------------

    @staticmethod
    def _db_call(fn):
        """
        Retry wrapper: thử gọi fn() tối đa DB_RETRY_COUNT lần.
        Nếu tất cả đều thất bại, raise exception cuối cùng.
        """
        last_err = None
        for attempt in range(DB_RETRY_COUNT):
            try:
                return fn()
            except Exception as e:
                last_err = e
                if attempt < DB_RETRY_COUNT - 1:
                    print(
                        f"[PpeLogRepo] DB error (attempt {attempt + 1}/{DB_RETRY_COUNT}): {e}, "
                        f"retrying in {DB_RETRY_DELAY_SEC}s..."
                    )
                    time.sleep(DB_RETRY_DELAY_SEC)
        raise last_err

    # --------------------------- RunLog --------------------------------------

    def insert_run_log(
        self,
        camera_id: str,
        session_id: str,
        session_dir: str,
        start_time: datetime,
    ) -> int:
        """INSERT RunLog, trả về Id mới."""
        sql = """
            INSERT INTO dbo.Db_PPE_RunLog
                (CameraId, SessionId, SessionDir, StartTime, Status, CreationTime)
            OUTPUT INSERTED.Id
            VALUES (?, ?, ?, ?, 'running', GETUTCDATE())
        """

        def _call():
            conn = get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(sql, camera_id, session_id, session_dir, start_time)
                row = cursor.fetchone()
                conn.commit()
                return int(row[0])
            finally:
                conn.close()

        return self._db_call(_call)

    def update_run_log(
        self,
        run_log_id: int,
        end_time: datetime,
        status: str,
        total_frames: int,
        total_violations: int,
        video_path: Optional[str],
    ):
        sql = """
            UPDATE dbo.Db_PPE_RunLog
            SET EndTime = ?, Status = ?, TotalFrames = ?, TotalViolations = ?, VideoPath = ?
            WHERE Id = ?
        """

        def _call():
            conn = get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(sql, end_time, status, total_frames, total_violations, video_path, run_log_id)
                conn.commit()
            finally:
                conn.close()

        self._db_call(_call)

    # --------------------------- DetectionLog --------------------------------

    def insert_detection_log(
        self,
        run_log_id: int,
        timestamp: datetime,
        detected_classes: Optional[str],
        violation_classes: Optional[str],
        has_violation: bool,
        detection_count: int,
        min_conf: Optional[float],
        max_conf: Optional[float],
    ) -> int:
        """INSERT DetectionLog, trả về Id mới."""
        sql = """
            INSERT INTO dbo.Db_PPE_DetectionLog
                (RunLogId, RecordTimestamp, DetectedClasses, ViolationClasses, HasViolation,
                 DetectionCount, MinConfidence, MaxConfidence, CreationTime)
            OUTPUT INSERTED.Id
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, GETUTCDATE())
        """

        def _call():
            conn = get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    sql,
                    run_log_id, timestamp, detected_classes, violation_classes,
                    has_violation, detection_count, min_conf, max_conf,
                )
                row = cursor.fetchone()
                conn.commit()
                return int(row[0])
            finally:
                conn.close()

        return self._db_call(_call)

    # --------------------------- ImagePath -----------------------------------

    def insert_image_path(
        self,
        run_log_id: int,
        detection_log_id: int,
        image_type: str,
        file_name: str,
        file_path: str,
        violation_behavior: Optional[str],
        folder_path: str,
    ):
        sql = """
            INSERT INTO dbo.Db_PPE_ImagePath
                (RunLogId, DetectionLogId, ImageType, FileName, FilePath,
                 ViolationBehavior, FolderPath, CreationTime)
            VALUES (?, ?, ?, ?, ?, ?, ?, GETUTCDATE())
        """

        def _call():
            conn = get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    sql,
                    run_log_id, detection_log_id, image_type,
                    file_name, file_path, violation_behavior, folder_path,
                )
                conn.commit()
            finally:
                conn.close()

        self._db_call(_call)

    # --------------------------- ViolationSummary ----------------------------

    def insert_violation_summary(
        self,
        run_log_id: int,
        area_name: str,
        monitor_date: date,
        time_from: time_type,
        time_to: time_type,
        total_detections: int,
        violation_count: int,
        violation_datetime: Optional[datetime],
        main_violation_behavior: Optional[str],
    ):
        sql = """
            INSERT INTO dbo.Db_PPE_ViolationSummary
                (RunLogId, AreaName, MonitorDate, TimeFrom, TimeTo,
                 TotalDetections, ViolationCount, ViolationDatetime,
                 MainViolationBehavior, CreationTime)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, GETUTCDATE())
        """

        def _call():
            conn = get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    sql,
                    run_log_id, area_name, monitor_date, time_from, time_to,
                    total_detections, violation_count, violation_datetime, main_violation_behavior,
                )
                conn.commit()
            finally:
                conn.close()

        self._db_call(_call)

    def summarize_run_log(self, run_log_id: int, image_rows: list):
        """
        Insert representative image paths and update RunLog status -> 'summarized'
        in a single transaction. Rolls back entirely on any error.

        image_rows: list of tuples
            (RunLogId, DetectionLogId, ImageType, FileName, FilePath,
             ViolationBehavior, FolderPath)
        """
        insert_sql = """
            INSERT INTO dbo.Db_PPE_ImagePath
                (RunLogId, DetectionLogId, ImageType, FileName, FilePath,
                 ViolationBehavior, FolderPath, CreationTime)
            VALUES (?, ?, ?, ?, ?, ?, ?, GETUTCDATE())
        """

        def _call():
            conn = get_connection()
            conn.autocommit = False
            try:
                cursor = conn.cursor()
                for row in image_rows:
                    cursor.execute(insert_sql, *row)
                cursor.execute(
                    "UPDATE dbo.Db_PPE_RunLog SET Status = 'summarized' WHERE Id = ?",
                    run_log_id,
                )
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except Exception:
                    pass
                raise
            finally:
                conn.close()

        self._db_call(_call)

    # --------------------------- Recovery helpers ----------------------------

    def get_running_sessions(self, session_id: Optional[str] = None) -> list[dict]:
        """Return RunLog rows with Status='running', optionally filtered by session_id."""
        sql = """
            SELECT Id, SessionId, SessionDir, CameraId, StartTime
            FROM dbo.Db_PPE_RunLog
            WHERE Status = 'running'
        """
        params = []
        if session_id:
            sql += " AND SessionId = ?"
            params.append(session_id)

        def _call():
            conn = get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(sql, *params)
                rows = cursor.fetchall()
                return [
                    {
                        "id":          r[0],
                        "session_id":  r[1],
                        "session_dir": r[2],
                        "camera_id":   r[3],
                        "start_time":  r[4],
                    }
                    for r in rows
                ]
            finally:
                conn.close()

        return self._db_call(_call)

    def mark_failed(self, run_log_id: int):
        """Update RunLog status -> 'failed'."""
        def _call():
            conn = get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    "UPDATE dbo.Db_PPE_RunLog SET Status = 'failed' WHERE Id = ?",
                    run_log_id,
                )
                conn.commit()
            finally:
                conn.close()

        self._db_call(_call)

    def delete_session_summaries(self, run_log_id: int):
        """
        Xóa ViolationSummary và ImagePath rows cho session này.
        Dùng trước khi re-insert để đảm bảo idempotency khi gọi recover nhiều lần.
        """
        def _call():
            conn = get_connection()
            conn.autocommit = False
            try:
                cursor = conn.cursor()
                cursor.execute(
                    "DELETE FROM dbo.Db_PPE_ViolationSummary WHERE RunLogId = ?",
                    run_log_id,
                )
                cursor.execute(
                    "DELETE FROM dbo.Db_PPE_ImagePath WHERE RunLogId = ?",
                    run_log_id,
                )
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except Exception:
                    pass
                raise
            finally:
                conn.close()

        self._db_call(_call)


ppe_log_repository = PpeLogRepository()
