import asyncio
import time
from datetime import datetime
from pathlib import Path

import cv2

from shared.core.paths import DATA_ROOT
from shared.core.setting import (
    DEBUG,
    JPEG_QUALITY,
    SAVE_VIDEO,
    ZONE_MONITOR_ABSENT_RATIO,
    ZONE_MONITOR_CHECK_SECONDS,
    ZONE_MONITOR_DEBUG_FRAME_INTERVAL,
    ZONE_MONITOR_DEBUG_VIDEO_FPS,
    ZONE_MONITOR_PERSON_MODEL,
    ZONE_MONITOR_SLEEP_SECONDS,
)
from shared.db.sqlite.zone_monitor_conn import EventStatus, get_connection
from shared.manager.camera.camera_scheduler_manager import CameraScheduler
from shared.utils.camera.frame_draw_utils import draw_timestamp, open_video_writer
from shared.utils.detector.yolo_models_utils import get_model
from shared.utils.zone_monitor.presence_checker import check_presence_in_zones


class ZoneAbsenceManager:
    """
    Quản lý vòng lặp kiểm tra presence/absence cho một camera.

    Chu kỳ: sleep ZONE_MONITOR_SLEEP_SECONDS -> (nếu trong lịch) check ZONE_MONITOR_CHECK_SECONDS -> lặp lại.
    Mỗi check window: capture frames từ RTSP, detect người, tính absent_ratio per zone,
    ghi kết quả vào SQLite.

    Khi PROJ_DEBUG=1:
      - Mỗi ZONE_MONITOR_DEBUG_FRAME_INTERVAL frame lưu 1 ảnh JPEG có timestamp vào
        DATA_ROOT/zone_monitor_debug/{camera_id}/
      - Nếu SAVE_VIDEO=True: xuất thêm video .mp4 cho mỗi check window.
    """

    def __init__(
        self,
        camera_id: str,
        video_path: str,
        zones_info: list[dict],
        scheduler: CameraScheduler | None = None,
    ):
        """
        zones_info: list[{"zone_id": str, "points": [(x_norm, y_norm), ...]}]
        scheduler:  CameraScheduler | None - nếu None, luôn chạy
        """
        self._camera_id  = camera_id
        self._video_path = video_path
        self._zones_info = zones_info
        self._scheduler  = scheduler
        self._running    = False
        self._cap: cv2.VideoCapture | None = None

        if DEBUG:
            self._debug_dir: Path | None = DATA_ROOT / "zone_monitor_debug" / camera_id
            self._debug_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._debug_dir = None

    # ------------------------------------------------------------------
    # Async loop
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._running = True
        loop = asyncio.get_running_loop()
        while self._running:
            await asyncio.sleep(ZONE_MONITOR_SLEEP_SECONDS)
            if not self._running:
                break
            if self._scheduler is not None and not self._scheduler.should_run():
                continue
            await loop.run_in_executor(None, self._run_check_window)

    def stop(self) -> None:
        self._running = False
        self._release_capture()

    # ------------------------------------------------------------------
    # RTSP capture (persistent)
    # ------------------------------------------------------------------

    def _ensure_capture(self) -> bool:
        """Mở / tái kết nối RTSP nếu cần. Trả về True nếu stream sẵn sàng."""
        if self._cap is not None and self._cap.isOpened():
            return True
        self._cap = cv2.VideoCapture(self._video_path)
        if not self._cap.isOpened():
            print(f"[ZoneAbsence:{self._camera_id}] Cannot open stream.")
            self._cap = None
            return False
        return True

    def _release_capture(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # ------------------------------------------------------------------
    # Check window
    # ------------------------------------------------------------------

    def _run_check_window(self) -> None:
        """Capture frames trong check window, detect, rồi ghi SQLite."""
        model = get_model(ZONE_MONITOR_PERSON_MODEL)
        if model is None:
            print(f"[ZoneAbsence:{self._camera_id}] Model not loaded - skipping.")
            return

        if not self._ensure_capture():
            return

        # absent_count[zone_id] = số frame bị vắng mặt
        absent_count: dict[str, int] = {z["zone_id"]: 0 for z in self._zones_info}
        total_frames = 0
        deadline     = time.monotonic() + ZONE_MONITOR_CHECK_SECONDS

        # Debug: mốc thời gian cho tên file / video của window này
        window_ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_writer: cv2.VideoWriter | None = None

        try:
            while time.monotonic() < deadline:
                ret, frame = self._cap.read()
                if not ret:
                    # Stream ngắt - release để lần sau reconnect
                    self._release_capture()
                    break
                total_frames += 1

                try:
                    presence = check_presence_in_zones(frame, self._zones_info, model)
                except Exception as exc:
                    print(f"[ZoneAbsence:{self._camera_id}] Detection error: {exc}")
                    continue

                for zone_id, is_present in presence.items():
                    if not is_present:
                        absent_count[zone_id] += 1

                # -- Debug frame saving ------------------------------------
                if DEBUG and total_frames % ZONE_MONITOR_DEBUG_FRAME_INTERVAL == 0:
                    video_writer = self._save_debug_frame(
                        frame, window_ts, total_frames, video_writer
                    )

        except Exception as exc:
            print(f"[ZoneAbsence:{self._camera_id}] Check window error: {exc}")
            self._release_capture()
        finally:
            if video_writer is not None:
                video_writer.release()

        if total_frames == 0:
            print(f"[ZoneAbsence:{self._camera_id}] No frames captured - skipping.")
            return

        # Quyết định absent cho mỗi zone dựa trên absent_ratio
        now_iso = datetime.now().isoformat()
        rows: list[tuple] = []
        for zone in self._zones_info:
            zone_id      = zone["zone_id"]
            absent_ratio = absent_count[zone_id] / total_frames
            is_absent    = absent_ratio >= ZONE_MONITOR_ABSENT_RATIO
            rows.append((self._camera_id, zone_id, int(is_absent), int(EventStatus.NEW), now_iso))

        self._save_to_sqlite(rows)
        self._log(total_frames, rows)

    # ------------------------------------------------------------------
    # Debug helpers
    # ------------------------------------------------------------------

    def _save_debug_frame(
        self,
        frame: cv2.typing.MatLike,
        window_ts: str,
        frame_idx: int,
        video_writer: cv2.VideoWriter | None,
    ) -> cv2.VideoWriter | None:
        """
        Vẽ timestamp lên frame, lưu JPEG và (nếu SAVE_VIDEO) ghi vào VideoWriter.
        Trả về video_writer (khởi tạo lần đầu nếu chưa có).
        """
        annotated = frame.copy()
        ts_text   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        draw_timestamp(
            annotated, ts_text,
            position="top-left",
            color=(0, 255, 255),
            font_scale=0.8,
            with_background=False,
        )

        # Lưu JPEG
        img_name = f"{window_ts}_{frame_idx:04d}.jpg"
        cv2.imwrite(
            str(self._debug_dir / img_name),
            annotated,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
        )

        # Lưu video (mỗi check window = 1 file mp4)
        if SAVE_VIDEO:
            if video_writer is None:
                video_writer = open_video_writer(
                    str(self._debug_dir / f"{window_ts}.mp4"),
                    ZONE_MONITOR_DEBUG_VIDEO_FPS,
                    annotated.shape[:2],
                )
            video_writer.write(annotated)

        return video_writer

    # ------------------------------------------------------------------
    # SQLite
    # ------------------------------------------------------------------

    def _save_to_sqlite(self, rows: list[tuple]) -> None:
        try:
            conn = get_connection()
            try:
                conn.executemany(
                    """
                    INSERT INTO zone_events (camera_id, zone_id, is_absent, status, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                conn.commit()
            finally:
                conn.close()
        except Exception as exc:
            print(f"[ZoneAbsence:{self._camera_id}] SQLite write error: {exc}")

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log(self, total_frames: int, rows: list[tuple]) -> None:
        summary = ", ".join(
            f"zone={r[1]} absent={'yes' if r[2] else 'no'}"
            for r in rows
        )
        print(f"[ZoneAbsence:{self._camera_id}] frames={total_frames} | {summary}")
