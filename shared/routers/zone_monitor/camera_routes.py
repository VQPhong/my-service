import asyncio

import cv2
from fastapi import APIRouter, HTTPException

from shared.repository.ssms.camera_repo import camera_repository

router = APIRouter(prefix="/zone-monitor", tags=["zone-monitor"])

_PING_TIMEOUT = 5.0  # giây


def _try_open(video_path: str) -> bool:
    cap = cv2.VideoCapture(video_path)
    ok = cap.isOpened()
    cap.release()
    return ok


@router.get("/camera/{camera_id}/ping")
async def ping_camera(camera_id: str):
    """
    Kiểm tra camera (CV_Camera.Id) có đang hoạt động không.
    Thử mở stream RTSP với timeout 5 giây.
    """
    cameras = camera_repository.get_cameras(ftype=2)
    cam = next((c for c in cameras if c["camera_id"] == camera_id), None)

    if cam is None:
        raise HTTPException(
            status_code=404,
            detail=f"Camera {camera_id} not found (FType=2, IsActive=1).",
        )

    loop = asyncio.get_running_loop()
    try:
        alive = await asyncio.wait_for(
            loop.run_in_executor(None, _try_open, cam["video_path"]),
            timeout=_PING_TIMEOUT,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Camera ping timeout.")

    return {"camera_id": camera_id, "alive": alive}
