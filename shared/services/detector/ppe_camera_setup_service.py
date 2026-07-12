"""PPE camera system initialization - extracted from app_modules/ppe_camera/main.py."""
from __future__ import annotations

import asyncio
import os
from datetime import datetime
from pathlib import Path

import cv2
from fastapi import FastAPI

from shared.core.setting import (
    PPE_CAMERA_ID,
    PPE_SUPER_DEBUG,
    PPE_SUPER_DEBUG_PATH,
    PPE_SUPER_DEBUG_ZONE,
)
from shared.core.shared_state import shared_state_registry
from shared.manager.camera.camera_manager import CameraManager
from shared.manager.camera.camera_scheduler_manager import CameraScheduler
from shared.manager.detection.detection_manager import DetectionManager
from shared.repository.ssms.camera_repo import camera_repository
from shared.services.detector.base_detect_services import PPEDetector

_VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}


def _on_task_error(task: asyncio.Task) -> None:
    if not task.cancelled():
        try:
            exc = task.exception()
            if exc:
                import traceback
                tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
                print(f"[Task] crashed: {tb}")
        except asyncio.InvalidStateError:
            pass


async def _super_debug_producer(camera_id: str) -> None:
    """Run all videos at PPE_SUPER_DEBUG_PATH sequentially, each as its own session."""
    debug_root = Path(PPE_SUPER_DEBUG_PATH)
    video_paths = sorted(
        p for p in debug_root.iterdir()
        if p.is_file() and p.suffix.lower() in _VIDEO_EXTS
    )

    if not video_paths:
        print(f"[SuperDebug] No video files found in {PPE_SUPER_DEBUG_PATH}")
        return

    print(f"[SuperDebug] {len(video_paths)} video(s) to process")
    state    = shared_state_registry.get(camera_id)
    frame_id = 0

    for video_path in video_paths:
        session_id = f"{camera_id}_{datetime.now():%Y%m%d_%H%M%S}"
        print(f"[SuperDebug] session {session_id} -> {video_path.name}")

        cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            print(f"[SuperDebug] Cannot open {video_path.name}, skipping")
            cap.release()
            continue

        state.session_id = session_id
        state.frame_size = None

        while True:
            video_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                break

            if state.frame_size is None:
                h, w = frame.shape[:2]
                state.frame_size = (w, h)

            await state.frame_queue.put((frame_id, frame, session_id, video_ms))
            frame_id += 1
            await asyncio.sleep(0)

        cap.release()
        state.session_id = None

        print(f"[SuperDebug] Video done, sending sentinel for {session_id}")
        await state.frame_queue.put((None, None, None, None))

    print("[SuperDebug] All videos processed")


async def setup(app: FastAPI, schedulers: dict) -> None:
    """Initialize PPE camera system. Stores managers on app.state."""
    if PPE_SUPER_DEBUG:
        cam_id = "debug_cam"
        shared_state_registry.get(cam_id).zone_polygons = [PPE_SUPER_DEBUG_ZONE]

        detection_manager = DetectionManager(
            camera_ids=[cam_id],
            detector=PPEDetector(),
        )
        asyncio.create_task(detection_manager.start()).add_done_callback(_on_task_error)
        asyncio.create_task(_super_debug_producer(cam_id)).add_done_callback(_on_task_error)

        app.state.camera_managers = []
        app.state.detection_manager = detection_manager
        print(f"[PPESetup] Super debug mode - videos from: {PPE_SUPER_DEBUG_PATH}")
        return

    _env_camera_id = os.getenv("CAMERA_ID") or None
    resolved_cam_id = _env_camera_id or PPE_CAMERA_ID or None
    if resolved_cam_id:
        print(f"[PPESetup] Camera ID filter: {resolved_cam_id}")

    cameras = camera_repository.get_cameras(camera_id=resolved_cam_id)

    for cfg in cameras:
        cam_id = cfg["camera_id"]
        ranges = camera_repository.get_schedules(cam_id)
        schedulers[cam_id] = CameraScheduler(ranges)

        zones = camera_repository.get_zones(cam_id)
        if zones:
            shared_state_registry.get(cam_id).zone_polygons = zones
            print(f"[PPESetup:{cam_id}] {len(zones)} zone(s) loaded")

    camera_managers = [
        CameraManager(
            camera_id=cfg["camera_id"],
            video_path=cfg["video_path"],
            scheduler=schedulers[cfg["camera_id"]],
        )
        for cfg in cameras
    ]

    detection_manager = DetectionManager(
        camera_ids=[cfg["camera_id"] for cfg in cameras],
        detector=PPEDetector(),
    )

    for cam in camera_managers:
        asyncio.create_task(cam.start()).add_done_callback(_on_task_error)

    asyncio.create_task(detection_manager.start()).add_done_callback(_on_task_error)

    app.state.camera_managers = camera_managers
    app.state.detection_manager = detection_manager
    print("[PPESetup] System started")
