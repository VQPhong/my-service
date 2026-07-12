import logging
import logging.config

from fastapi import FastAPI

logging.config.dictConfig({
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default": {
            "format": "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
            "datefmt": "%H:%M:%S",
        },
    },
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "default"}},
    "root": {"level": "INFO", "handlers": ["console"]},
    "loggers": {
        "httpx":    {"level": "WARNING"},
        "httpcore": {"level": "WARNING"},
    },
})

from app_modules.chatbot_agent.setting import (
    POSTGRES_HOST, POSTGRES_PORT, POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_DB,
)
from shared.db.postgres import PostgresConnection
from shared.repository.postgresql.base import set_pg
from shared.routers.chatbot_agent.router import router
from shared.services.chatbot_agent.session_service import ensure_ca_tables

logger = logging.getLogger(__name__)

app = FastAPI(title="Chatbot Agent")
app.include_router(router)


@app.on_event("startup")
async def startup():
    app.state.postgres = PostgresConnection(
        host=POSTGRES_HOST, port=POSTGRES_PORT,
        user=POSTGRES_USER, password=POSTGRES_PASSWORD, database=POSTGRES_DB,
    )
    app.state.postgres.connect()
    set_pg(app.state.postgres)
    ensure_ca_tables()
    logger.info("Chatbot Agent started")


@app.on_event("shutdown")
async def shutdown():
    conn = getattr(app.state, "postgres", None)
    if conn is not None:
        try:
            conn.close()
        except Exception as e:
            logger.error("Error closing postgres: %s", e)
    logger.info("Chatbot Agent stopped")
