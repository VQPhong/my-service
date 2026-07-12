from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import os

ENV = os.getenv("APP_ENV", "development")

try:
    SECRET_KEY = os.environ['SECRET_KEY']
except KeyError as e:
    print(f"Error retrieving SECRET_KEY: {e}")
    SECRET_KEY = None

# Define excluded paths (exact match)
EXCLUDED_PATHS = [
    "/health",
    "/docs",
    "/openapi.json",
    "/favicon.ico",
    "/auxiliaries-tools"
]

# Define allowed origins that bypass SECRET_KEY
BYPASS_ORIGINS = [

]

def register_middleware(app: FastAPI):
    if ENV != "production":
        print("SECRET_KEY middleware is disabled in development mode")
        return

    @app.middleware("http")
    async def verify_secret_key(request: Request, call_next):
        path = request.url.path

        # Skip excluded paths
        if path in EXCLUDED_PATHS:
            return await call_next(request)

        # Skip requests from allowed origins
        origin = request.headers.get("origin")
        if origin in BYPASS_ORIGINS:
            return await call_next(request)

        # Check client secret key
        client_key = request.headers.get("x-secret-key")
        # if client_key != SECRET_KEY:
        #     return JSONResponse(
        #         status_code=401,
        #         content={"error": "Invalid or missing secret key"}
        #     )

        # Valid key
        response = await call_next(request)
        return response
