"""Region monitor camera system initialization - extracted from app_modules/region_monitor_camera/main.py."""
from __future__ import annotations

import asyncio

from fastapi import FastAPI

from shared.core.setting import CAMERA_LIST, CAMERA_REGIONS
from shared.core.shared_state import shared_state_registry
from shared.manager.camera.camera_manager import CameraManager
from shared.manager.camera.camera_scheduler_manager import CameraScheduler
from shared.manager.camera.region_monitor_manager import RegionMonitorManager
from shared.manager.detection.detection_manager import DetectionManager
from shared.services.detector.base_detect_services import PersonDetector


async def setup(app: FastAPI, scheduler: CameraScheduler) -> None:
    """Initialize region monitor camera system. Stores managers on app.state."""
    camera_managers = [
        CameraManager(
            camera_id=cfg["camera_id"],
            video_path=cfg["video_path"],
            scheduler=scheduler,
        )
        for cfg in CAMERA_LIST
    ]

    detection_manager = DetectionManager(
        camera_ids=[cfg["camera_id"] for cfg in CAMERA_LIST],
        detector=PersonDetector(),
    )

    region_monitor_manager = RegionMonitorManager(
        camera_ids=[cfg["camera_id"] for cfg in CAMERA_LIST],
    )

    for cam in camera_managers:
        asyncio.create_task(cam.start())

    # TODO: Make region assignment dynamic (currently loaded from settings at startup)
    for cfg in CAMERA_LIST:
        cam_id = cfg["camera_id"]
        state = shared_state_registry.get(cam_id)
        state.regions = CAMERA_REGIONS.get(cam_id, [])

    asyncio.create_task(detection_manager.start())
    asyncio.create_task(region_monitor_manager.start())

    app.state.camera_managers = camera_managers
    app.state.detection_manager = detection_manager
    app.state.region_monitor_manager = region_monitor_manager
    print("[RegionMonitorSetup] System started")
