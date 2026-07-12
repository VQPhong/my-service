import json
import time

from shared.db.ssms.production_conn import get_connection
from shared.utils.common.encode_decode_utils import td_to_time, decrypt_fpath

TTL_SECONDS = 30 * 60


class CameraRepository:
    """
    Quản lý danh sách camera và lịch chạy lấy từ SQL Server.

    - get_cameras()              -> list[{"camera_id": str, "video_path": str}]
    - get_schedules(camera_id)  -> list[tuple(day_of_week: int, start: time, end: time)]
      day_of_week: 0 = Monday … 6 = Sunday (theo Python weekday())

    Cả hai phương thức dùng chung cache TTL 30 phút.
    """

    def __init__(self):
        self._cameras: list[dict] | None = None
        self._schedules: dict[str, list[tuple]] | None = None
        self._last_fetch: float = 0.0

    def _is_stale(self) -> bool:
        return time.time() - self._last_fetch > TTL_SECONDS

    def _fetch_all(self, ftype: int = 1, camera_id: str | None = None):
        conn = get_connection()
        try:
            cursor = conn.cursor()

            if camera_id is not None:
                cursor.execute("""
                    SELECT Id, Fpath
                    FROM production.dbo.CV_Camera
                    WHERE FType = ?
                      AND IsActive = 1
                      AND IsDeleted = 0
                      AND Id = ?
                """, ftype, camera_id)
            else:
                cursor.execute("""
                    SELECT Id, Fpath
                    FROM production.dbo.CV_Camera
                    WHERE FType = ?
                      AND IsActive = 1
                      AND IsDeleted = 0
                """, ftype)
            cameras: list[dict] = []
            for row in cursor.fetchall():
                cameras.append({
                    "camera_id": str(row[0]),
                    "video_path": decrypt_fpath(str(row[1])),
                })

            cursor.execute("""
                SELECT CameraId, DayOfWeek, StartTime, EndTime
                FROM production.dbo.CV_CameraSchedule
                WHERE IsActive = 1
                  AND IsDeleted = 0
            """)
            schedules: dict[str, list[tuple]] = {}
            for row in cursor.fetchall():
                cam_id = str(row[0])
                # DB dùng SQL Server DATEPART(weekday) mặc định: 1=Sun, 2=Mon, …, 5=Thu, 7=Sat
                # Python weekday(): 0=Mon, 1=Tue, …, 3=Thu, 6=Sun
                # Công thức: (db_dow - 2) % 7
                dow = (int(row[1]) - 2) % 7
                start = td_to_time(row[2])
                end = td_to_time(row[3])
                schedules.setdefault(cam_id, []).append((dow, start, end))

            self._cameras = cameras
            self._schedules = schedules
            self._last_fetch = time.time()

        finally:
            conn.close()

    def _ensure_fresh(self, ftype: int = 1, camera_id: str | None = None):
        if self._cameras is None or self._is_stale():
            self._fetch_all(ftype, camera_id)

    @staticmethod
    def _parse_zone_points(data: dict) -> list[tuple]:
        """Parse point1..pointN từ ExtraProperties JSON - hỗ trợ bất kỳ số điểm nào."""
        points = []
        i = 1
        while (pt := data.get(f"point{i}")) is not None:
            points.append((float(pt["x1"]), float(pt["y1"])))
            i += 1
        return points

    def get_cameras(self, ftype: int = 1, camera_id: str | None = None) -> list[dict]:
        """
        Trả về danh sách camera active.

        Args:
            ftype: loại camera (FType trong CV_Camera, mặc định = 1).
            camera_id: nếu truyền, chỉ lấy camera có Id khớp. None = tất cả.
        """
        self._ensure_fresh(ftype, camera_id)
        return self._cameras  # type: ignore[return-value]

    def get_schedules(self, camera_id: str) -> list[tuple]:
        self._ensure_fresh()
        return self._schedules.get(camera_id, [])  # type: ignore[union-attr]

    def get_zones(self, camera_id: str, min_points: int = 3) -> list[list[tuple]]:
        """
        Returns zone polygons for a camera as lists of (x_norm, y_norm) tuples [0–1].
        Zones với số điểm < min_points sẽ bị bỏ qua và log ra.
        ExtraProperties JSON format: {"point1": {"x1": f, "y1": f}, "point2": ..., ...}
        """
        conn = get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT Id, ExtraProperties
                FROM production.dbo.CV_CameraZone
                WHERE CameraId = ?
                  AND IsActive = 1
                  AND IsDeleted = 0
            """, camera_id)
            zones = []
            for row in cursor.fetchall():
                zone_id = str(row[0])
                props = row[1] or ""
                if not props.strip():
                    continue
                try:
                    data = json.loads(props)
                    points = self._parse_zone_points(data)
                    if len(points) < min_points:
                        print(f"[CameraRepo] Invalid zone {zone_id}, required >= {min_points} points, got {len(points)}")
                        continue
                    zones.append(points)
                except Exception as e:
                    print(f"[CameraRepo] Error parsing zone {zone_id}: {e}")
            return zones
        finally:
            conn.close()


    def get_zone_configs(self, camera_id: str, min_points: int = 3) -> list[dict]:
        """
        Returns zone configs including zone ID - dùng cho zone_monitor_camera.
        Zones với số điểm < min_points sẽ bị bỏ qua và log ra.
        Returns: list[{"zone_id": str, "points": list[tuple(x_norm, y_norm)]}]
        """
        conn = get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT Id, ExtraProperties
                FROM production.dbo.CV_CameraZone
                WHERE CameraId = ?
                  AND IsActive = 1
                  AND IsDeleted = 0
            """, camera_id)
            zones = []
            for row in cursor.fetchall():
                zone_id = str(row[0])
                props = row[1] or ""
                if not props.strip():
                    continue
                try:
                    data = json.loads(props)
                    points = self._parse_zone_points(data)
                    if len(points) < min_points:
                        print(f"[CameraRepo] Invalid zone {zone_id}, required >= {min_points} points, got {len(points)}")
                        continue
                    zones.append({"zone_id": zone_id, "points": points})
                except Exception as e:
                    print(f"[CameraRepo] Error parsing zone {zone_id}: {e}")
            return zones
        finally:
            conn.close()


camera_repository = CameraRepository()