"""Zone monitor camera system initialization - extracted from app_modules/zone_monitor_camera/main.py."""
from __future__ import annotations

import asyncio

from fastapi import FastAPI

from shared.db.sqlite.zone_monitor_conn import ensure_db
from shared.manager.camera.camera_scheduler_manager import CameraScheduler
from shared.manager.detection.zone_absence_manager import ZoneAbsenceManager
from shared.repository.ssms.camera_repo import camera_repository


async def setup(app: FastAPI) -> None:
    """Initialize zone monitor camera system. Stores managers on app.state."""
    ensure_db()

    cameras_cfg = camera_repository.get_cameras(ftype=2)
    app.state.cameras_cfg = cameras_cfg

    if not cameras_cfg:
        print("[ZoneMonitorSetup] No active monitor cameras (FType=2) found.")
        app.state.zone_managers = []
        return

    print(f"[ZoneMonitorSetup] Found {len(cameras_cfg)} camera(s):")
    zone_managers: list[ZoneAbsenceManager] = []

    for cfg in cameras_cfg:
        cam_id     = cfg["camera_id"]
        zones_info = camera_repository.get_zone_configs(cam_id)
        schedules  = camera_repository.get_schedules(cam_id)

        print(f"  [{cam_id}] zones={len(zones_info)} schedules={len(schedules)}")

        if not zones_info:
            print(f"  [{cam_id}] No active zones - skipping.")
            continue

        scheduler = CameraScheduler(schedules) if schedules else None

        manager = ZoneAbsenceManager(
            camera_id=cam_id,
            video_path=cfg["video_path"],
            zones_info=zones_info,
            scheduler=scheduler,
        )
        zone_managers.append(manager)
        asyncio.create_task(manager.start())

    app.state.zone_managers = zone_managers
    print(f"[ZoneMonitorSetup] {len(zone_managers)} manager(s) started.")
