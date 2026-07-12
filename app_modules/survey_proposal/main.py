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
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "default",
        },
    },
    "root": {
        "level": "INFO",
        "handlers": ["console"],
    },
    "loggers": {
        "httpx":    {"level": "WARNING"},
        "httpcore": {"level": "WARNING"},
        "hpack":    {"level": "WARNING"},
    },
})

from shared.core.llm_client import create_llm_client

from app_modules.survey_proposal.setting import (
    FALKOR_GRAPH_NAME,
    FALKOR_HOST,
    FALKOR_PASSWORD,
    FALKOR_PORT,
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_PORT,
    POSTGRES_USER,
    QDRANT_API_KEY,
    QDRANT_OLLAMA_URL,
    QDRANT_PROPOSAL_COLLECTION,
    QDRANT_URL,
    QDRANT_VECTOR_SIZE,
)
from shared.db.falkordb import FalkorDBConnection
from shared.db.postgres import PostgresConnection
from shared.db.qdrant import QdrantConnection
from shared.repository.postgresql.base import set_pg
from shared.routers.software_proposal.survey_router import router as survey_router
from shared.routers.super_common import router as common_router
from shared.services.software_proposal import survey_service

logger = logging.getLogger(__name__)

app = FastAPI(title="Survey Proposal Agent")
app.include_router(survey_router, prefix="/survey")
app.include_router(common_router)


@app.on_event("startup")
async def startup():
    # PostgreSQL - required (conversation history)
    app.state.postgres = PostgresConnection(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
        database=POSTGRES_DB,
    )
    app.state.postgres.connect()
    set_pg(app.state.postgres)
    survey_service.ensure_sessions_table()

    # Qdrant - best-effort (similar proposal recall)
    try:
        app.state.qdrant = QdrantConnection(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            collection_name=QDRANT_PROPOSAL_COLLECTION,
            vector_size=QDRANT_VECTOR_SIZE,
        )
        app.state.qdrant.connect()
    except Exception as e:
        logger.warning(f"Qdrant unavailable - similar proposal recall disabled: {e}")
        app.state.qdrant = None

    # FalkorDB - best-effort (department patterns + graph write on submit)
    try:
        app.state.falkor = FalkorDBConnection(
            host=FALKOR_HOST,
            port=FALKOR_PORT,
            password=FALKOR_PASSWORD,
            graph_name=FALKOR_GRAPH_NAME,
        )
        app.state.falkor.connect()
    except Exception as e:
        logger.warning(f"FalkorDB unavailable - department patterns disabled: {e}")
        app.state.falkor = None

    # Ollama client - for survey LLM calls
    app.state.ollama = create_llm_client(host=QDRANT_OLLAMA_URL)

    logger.info("Survey Proposal Agent started")


@app.on_event("shutdown")
async def shutdown():
    for name in ("postgres", "qdrant", "falkor"):
        conn = getattr(app.state, name, None)
        if conn is not None:
            try:
                conn.close()
            except Exception as e:
                logger.error(f"Error closing {name}: {e}")
    logger.info("Survey Proposal Agent stopped")
