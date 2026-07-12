import asyncio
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
    # Suppress noisy third-party loggers
    "loggers": {
        "httpx": {"level": "WARNING"},
        "httpcore": {"level": "WARNING"},
        "hpack": {"level": "WARNING"},
    },
})

from shared.core.setting import (
    # TODO: uncomment when FalkorDB worker is re-enabled
    # FALKOR_GRAPH_NAME,
    # FALKOR_HOST,
    # FALKOR_PASSWORD,
    # FALKOR_PORT,
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_PORT,
    POSTGRES_USER,
)
from app_modules.qdrant_ingestor.setting import (
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_PROPOSAL_COLLECTION,
    QDRANT_SKILLS_COLLECTION,
    QDRANT_URL,
    QDRANT_VECTOR_SIZE,
)
# TODO: uncomment when FalkorDB worker is re-enabled
# from shared.db.falkordb import FalkorDBConnection
from shared.db.postgres import PostgresConnection
from shared.db.qdrant import QdrantConnection
from shared.repository.postgresql.base import set_pg
from shared.routers.qdrant_ingest.router import router as ingest_router
from shared.routers.agent_skill.router import router as skill_router
from shared.routers.software_proposal.router import router as proposal_router
from shared.routers.super_common import router as common_router
from shared.services.qdrant_ingest.worker_ticks import callback_tick, qdrant_tick

logger = logging.getLogger(__name__)

WORKER_POLL_INTERVAL = 3  # seconds between polls when idle

app = FastAPI(title="Qdrant Ingestor")
app.include_router(ingest_router)
app.include_router(skill_router)
app.include_router(proposal_router)
app.include_router(common_router)


# ---------------------------------------------------------------------------
# Worker loop
# ---------------------------------------------------------------------------

async def _worker_loop(name: str, tick_fn, app: FastAPI):
    logger.info(f"[{name}] started, polling every {WORKER_POLL_INTERVAL}s")
    while True:
        try:
            did_work = await asyncio.get_event_loop().run_in_executor(None, tick_fn, app)
        except Exception as e:
            logger.error(f"[{name}] unhandled error: {e}", exc_info=True)
            did_work = False
        if not did_work:
            await asyncio.sleep(WORKER_POLL_INTERVAL)


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup():
    # Qdrant
    app.state.qdrant = QdrantConnection(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        collection_name=QDRANT_COLLECTION,
        vector_size=QDRANT_VECTOR_SIZE,
    )
    app.state.qdrant.connect()

    # PostgreSQL
    app.state.postgres = PostgresConnection(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
        database=POSTGRES_DB,
    )
    app.state.postgres.connect()
    set_pg(app.state.postgres)

    # FalkorDB (disabled - uncomment to re-enable)
    # app.state.falkor = FalkorDBConnection(
    #     host=FALKOR_HOST,
    #     port=FALKOR_PORT,
    #     password=FALKOR_PASSWORD,
    #     graph_name=FALKOR_GRAPH_NAME,
    # )
    # app.state.falkor.connect()

    # Background workers — store references to prevent GC mid-execution
    app.state.bg_tasks = [
        asyncio.create_task(_worker_loop("qdrant-worker", qdrant_tick, app)),
        asyncio.create_task(_worker_loop("callback-worker", callback_tick, app)),
        # TODO (falkor-worker): re-enable when FalkorDB is activated
        # asyncio.create_task(_worker_loop("falkor-worker", falkor_tick, app)),
    ]

    logger.info("Qdrant Ingestor started")


@app.on_event("shutdown")
async def shutdown():
    for task in getattr(app.state, "bg_tasks", []):
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    for name, attr in [("qdrant", "qdrant"), ("postgres", "postgres")]:
        try:
            getattr(app.state, attr).close()
        except Exception as e:
            logger.error(f"Error closing {name} connection: {e}")
    # TODO (falkor-worker): re-enable when FalkorDB is activated
    # app.state.falkor.close()
    logger.info("Qdrant Ingestor stopped")
