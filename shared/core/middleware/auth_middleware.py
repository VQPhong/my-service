from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

EXCLUDED_PATHS = ["/health", "/docs", "/openapi.json", "/favicon.ico"]


class AuthState:
    """
    Stateful authorization
    """

    def is_authorized(self, request: Request) -> bool:
        # TODO: implement actual auth logic (token store, session, v.v.)
        return True


def register_middleware(app: FastAPI, auth_state: AuthState | None = None) -> None:
    state = auth_state or AuthState()

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        if request.url.path in EXCLUDED_PATHS:
            return await call_next(request)

        if not state.is_authorized(request):
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized"},
            )

        return await call_next(request)
