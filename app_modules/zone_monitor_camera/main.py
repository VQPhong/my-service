from fastapi import FastAPI

from shared.routers.super_common import router as common_router
from shared.routers.zone_monitor.camera_routes import router as camera_router
from shared.routers.zone_monitor.event_routes import router as event_router
from shared.services.detector.zone_monitor_setup_service import setup as zone_setup

app = FastAPI()

from shared.core.middleware.auth_middleware import AuthState, register_middleware
auth_state = AuthState()
register_middleware(app, auth_state)

app.include_router(common_router)
app.include_router(camera_router)
app.include_router(event_router)


@app.on_event("startup")
async def startup():
    await zone_setup(app)


@app.on_event("shutdown")
def shutdown():
    for m in getattr(app.state, "zone_managers", []):
        m.stop()
    print("[ZoneMonitor] Stopped.")
