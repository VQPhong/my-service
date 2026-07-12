from fastapi import FastAPI

from shared.core.setting import CAMERA_ALLOWED_RANGES_2
from shared.manager.camera.camera_scheduler_manager import CameraScheduler
from shared.routers.data.export_routes import router as export_router
from shared.routers.detector.analystic_routes import router as analystic_router
from shared.routers.detector.control_routes import bind_scheduler
from shared.routers.detector.stream_routes import router as stream_router
from shared.routers.super_common import router as common_router
from shared.services.detector.region_monitor_setup_service import setup as region_setup

app = FastAPI()

app.include_router(export_router)
app.include_router(analystic_router)
app.include_router(stream_router)
app.include_router(common_router)

scheduler = CameraScheduler(CAMERA_ALLOWED_RANGES_2)
app.include_router(bind_scheduler(scheduler))


@app.on_event("startup")
async def startup():
    await region_setup(app, scheduler)


@app.on_event("shutdown")
def shutdown():
    for cam in getattr(app.state, "camera_managers", []):
        cam.stop()
    detection_manager = getattr(app.state, "detection_manager", None)
    if detection_manager:
        detection_manager.stop()
    print("[FastAPI] System stopped")
