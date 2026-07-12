from fastapi import FastAPI

from shared.manager.camera.camera_scheduler_manager import CameraScheduler
from shared.routers.data.export_routes import router as export_router
from shared.routers.detector.analystic_routes import router as analystic_router
from shared.routers.detector.control_routes import bind_scheduler
from shared.routers.detector.recovery_routes import router as recovery_router
from shared.routers.super_common import router as common_router
from shared.services.detector.ppe_camera_setup_service import setup as ppe_setup

app = FastAPI()

from shared.core.middleware.auth_middleware import AuthState, register_middleware
auth_state = AuthState()
register_middleware(app, auth_state)

app.include_router(export_router)
app.include_router(analystic_router)
app.include_router(recovery_router)
app.include_router(common_router)

_schedulers: dict[str, CameraScheduler] = {}
app.include_router(bind_scheduler(_schedulers))


@app.on_event("startup")
async def startup():
    await ppe_setup(app, _schedulers)


@app.on_event("shutdown")
def shutdown():
    for cam in getattr(app.state, "camera_managers", []):
        cam.stop()
    detection_manager = getattr(app.state, "detection_manager", None)
    if detection_manager:
        detection_manager.stop()
    print("[FastAPI] System stopped")
