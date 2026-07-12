from fastapi import FastAPI

from shared.routers.object_detection.detect_routes import router as detect_router
from shared.routers.super_common import router as common_router

app = FastAPI(title="Object Detection API")

from shared.core.middleware.auth_middleware import AuthState, register_middleware
auth_state = AuthState()
register_middleware(app, auth_state)

app.include_router(common_router)
app.include_router(detect_router)
