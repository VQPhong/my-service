"""
AlertManager - fire-and-forget alerts khi phát hiện NG trong streaming inference.

Alerts được debounce theo (session_id, track_id, violation_type) với cooldown
cấu hình được.

Hành vi theo cấu hình:
  PPE_ALERT_ENABLED=False          -> không làm gì.
  PPE_ALERT_ENABLED=True, URL=""   -> chỉ log ra console (dùng khi chưa có API).
  PPE_ALERT_ENABLED=True, URL set  -> log + HTTP POST (fire-and-forget).

HTTP POST chạy trong thread pool (asyncio.to_thread) để không bao giờ block event loop.

Cách dùng:
    from shared.manager.detection.alert_manager import alert_manager

    # Sau mỗi batch inference:
    alert_manager.check_and_schedule(camera_id, session_id, saver.track_accum)
"""

import asyncio
import time
from datetime import datetime

import requests

from shared.core.setting import (
    PPE_ALERT_ENABLED,
    PPE_ALERT_API_BASE_URL,
    PPE_ALERT_SSL_VERIFY,
    PPE_ALERT_MIN_NG_SAMPLES,
    PPE_ALERT_NG_RATIO,
    PPE_ALERT_COOLDOWN_SEC,
    PPE_ALERT_CONFIRM_BATCHES,
)

_ALERT_ENDPOINT = "api/ppe-email/send-report-ng"


class AlertManager:
    """
    Kiểm tra track_accum sau mỗi inference batch và phát sinh alert
    cho các người có vi phạm PPE được xác nhận.

    Luôn log ra console khi PPE_ALERT_ENABLED=True.
    Bổ sung HTTP POST nếu PPE_ALERT_API_URL được cấu hình.
    """

    def __init__(self) -> None:
        # (session_id, track_id, violation_type) -> monotonic timestamp of last alert
        self._alerted: dict[tuple, float] = {}
        # (session_id, track_id, violation_type) -> số batch liên tiếp vượt ngưỡng NG
        self._consecutive: dict[tuple, int] = {}
        # Giới hạn số lượng concurrent HTTP requests
        self._sem = asyncio.Semaphore(4)

    def check_and_schedule(
        self,
        camera_id: str,
        session_id: str,
        track_accum: dict,
        ng_frame_map: dict | None = None,
    ) -> None:
        """
        Quét track_accum để tìm điều kiện NG. Chỉ fire alert khi NG ratio vượt
        ngưỡng trong PPE_ALERT_CONFIRM_BATCHES batch liên tiếp - tránh false
        positive khi NG xuất hiện ở vài frame đầu rồi người đó OK trở lại.

        Hành vi theo cấu hình:
          PPE_ALERT_ENABLED=False          -> không làm gì.
          PPE_ALERT_ENABLED=True, URL=""   -> chỉ log ra console.
          PPE_ALERT_ENABLED=True, URL set  -> log + HTTP POST.

        Gọi sau mỗi _run_inference_batch trong _inference_loop.
        """
        if not PPE_ALERT_ENABLED:
            return

        now      = time.monotonic()
        ts_str   = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        for tid, acc in track_accum.items():
            current_violations = set(self._detect_violations(acc))
            for kind in ("hand", "head", "face"):
                violation = f"{kind}_bare"
                key = (session_id, tid, violation)

                if violation in current_violations:
                    # Tăng counter liên tiếp
                    self._consecutive[key] = self._consecutive.get(key, 0) + 1
                else:
                    # Reset counter khi ratio về ngưỡng OK - log trạng thái OK
                    was_tracking = self._consecutive.pop(key, None)
                    if was_tracking:
                        print(
                            f"[ALERT] OK resolved  | {ts_str} | session={session_id}"
                            f" | camera={camera_id} | track_id={tid} | kind={kind}"
                        )
                    continue

                # Chỉ fire khi đủ N batch liên tiếp và hết cooldown
                if (
                    self._consecutive[key] >= PPE_ALERT_CONFIRM_BATCHES
                    and now - self._alerted.get(key, 0.0) >= PPE_ALERT_COOLDOWN_SEC
                ):
                    self._alerted[key] = now
                    frame_info = (ng_frame_map or {}).get(tid)
                    asyncio.create_task(
                        self._fire(camera_id, session_id, int(tid), violation, ts_str, frame_info)
                    )

    # -- Private ---------------------------------------------------------------

    @staticmethod
    def _detect_violations(acc: dict) -> list[str]:
        """Trả về danh sách vi phạm đủ ngưỡng alert từ một track accumulator."""
        found = []
        for kind in ("hand", "head", "face"):
            ok    = acc.get(f"{kind}_ok", 0)
            ng    = acc.get(f"{kind}_ng", 0)
            total = ok + ng
            if total >= PPE_ALERT_MIN_NG_SAMPLES and ng / total >= PPE_ALERT_NG_RATIO:
                found.append(f"{kind}_bare")
        return found

    async def _fire(
        self,
        camera_id: str,
        session_id: str,
        track_id: int,
        violation: str,
        ts_str: str,
        frame_info: dict | None = None,
    ) -> None:
        """
        Log NG alert và (tuỳ chọn) POST lên API endpoint.

        Luôn in log để có thể theo dõi ngay cả khi chưa cấu hình API.
        HTTP POST chỉ chạy khi PPE_ALERT_API_URL được set - fire-and-forget,
        không block event loop.
        """
        print(
            f"[ALERT] NG detected  | {ts_str} | session={session_id}"
            f" | camera={camera_id} | track_id={track_id} | violation={violation}"
        )

        # Gọi API nếu đã cấu hình base URL (fire-and-forget, không block)
        if PPE_ALERT_API_BASE_URL:
            import os as _os
            import json as _json

            # Ưu tiên timestamp của frame vi phạm; fallback về thời điểm gửi alert.
            payload_ts = ts_str
            if frame_info and frame_info.get("image_path"):
                fname = _os.path.basename(frame_info["image_path"]).replace(".jpg", "")
                try:
                    dt = datetime.strptime(fname, "%Y%m%d_%H%M%S_%f")
                    payload_ts = dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                except ValueError:
                    pass

            url = f"{PPE_ALERT_API_BASE_URL.rstrip('/')}/{_ALERT_ENDPOINT}"
            # camelCase keys để khớp System.Text.Json mặc định của ABP/ASP.NET Core
            payload = {
                "cameraId":  camera_id,
                "sessionId": session_id,
                "trackId":   track_id,
                "violation":  violation,
                "timestamp":  payload_ts,
                "imagePath": frame_info.get("image_path") if frame_info else None,
                "bbox":      frame_info.get("bbox")       if frame_info else None,
                "violations": frame_info.get("violations") if frame_info else None,
            }
            print(f"[AlertManager] POST {url} | payload={_json.dumps(payload, ensure_ascii=False, default=list)}")
            async with self._sem:
                try:
                    await asyncio.to_thread(_post_alert, url, payload)
                except Exception as e:
                    print(
                        f"[AlertManager] POST failed "
                        f"(cam={camera_id} track={track_id} {violation}): {e}"
                    )


def _post_alert(url: str, payload: dict) -> None:
    """Synchronous POST - chạy trong thread pool qua asyncio.to_thread."""
    requests.post(url, json=payload, timeout=5, verify=PPE_ALERT_SSL_VERIFY)


# Module-level singleton - dùng chung toàn bộ ứng dụng.
alert_manager = AlertManager()
