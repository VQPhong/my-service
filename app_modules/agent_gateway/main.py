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
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "default"}},
    "root": {"level": "INFO", "handlers": ["console"]},
    "loggers": {
        "httpx":    {"level": "WARNING"},
        "httpcore": {"level": "WARNING"},
        "hpack":    {"level": "WARNING"},
    },
})

from shared.core.llm_client import create_llm_client

from app_modules.agent_gateway.setting import (
    AGENT_LLM_MODEL,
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
    QDRANT_URL,
    QDRANT_VECTOR_SIZE,
    WORKER_POLL_INTERVAL,
    NUM_WORKERS
)
from shared.db.falkordb import FalkorDBConnection
from shared.db.postgres import PostgresConnection
from shared.db.qdrant import QdrantConnection
from shared.repository.postgresql.base import set_pg
from shared.routers.agent_gateway.router import router as agent_router
from shared.routers.super_common import router as common_router
from shared.services.agent_gateway.agent_task_service import ensure_agent_tasks_table
from shared.services.agent_gateway.worker_ticks import agent_tick, watchdog_tick

logger = logging.getLogger(__name__)

app = FastAPI(title="Agent Gateway")
app.include_router(agent_router, prefix="/agents")
app.include_router(common_router)


async def _worker_loop(name: str, tick_fn, app: FastAPI):
    logger.info(f"[{name}] started, polling every {WORKER_POLL_INTERVAL}s when idle")
    while True:
        try:
            did_work = await asyncio.get_event_loop().run_in_executor(None, tick_fn, app)
        except Exception as e:
            logger.error(f"[{name}] unhandled error: {e}", exc_info=True)
            did_work = False
        if not did_work:
            await asyncio.sleep(WORKER_POLL_INTERVAL)


@app.on_event("startup")
async def startup():
    # PostgreSQL — required
    app.state.postgres = PostgresConnection(
        host=POSTGRES_HOST, port=POSTGRES_PORT,
        user=POSTGRES_USER, password=POSTGRES_PASSWORD, database=POSTGRES_DB,
    )
    app.state.postgres.connect()
    set_pg(app.state.postgres)
    ensure_agent_tasks_table()

    # Qdrant — best-effort
    try:
        app.state.qdrant = QdrantConnection(
            url=QDRANT_URL, api_key=QDRANT_API_KEY,
            collection_name="ag_agents", vector_size=QDRANT_VECTOR_SIZE,
        )
        app.state.qdrant.connect()
    except Exception as e:
        logger.warning(f"Qdrant unavailable — semantic routing disabled: {e}")
        app.state.qdrant = None

    # FalkorDB — best-effort
    try:
        app.state.falkor = FalkorDBConnection(
            host=FALKOR_HOST, port=FALKOR_PORT,
            password=FALKOR_PASSWORD, graph_name=FALKOR_GRAPH_NAME,
        )
        app.state.falkor.connect()
    except Exception as e:
        logger.warning(f"FalkorDB unavailable: {e}")
        app.state.falkor = None

    # Ollama client
    app.state.ollama           = create_llm_client(host=QDRANT_OLLAMA_URL)
    app.state.agent_llm_model  = AGENT_LLM_MODEL

    # Workers: X agent workers + 1 watchdog
    app.state.bg_tasks = [
        asyncio.create_task(_worker_loop(f"agent-worker-{i+1}", agent_tick, app))
        for i in range(NUM_WORKERS)
    ] + [
        asyncio.create_task(_worker_loop("agent-watchdog", watchdog_tick, app)),
    ]


    logger.info("Agent Gateway started")


@app.on_event("shutdown")
async def shutdown():
    for task in getattr(app.state, "bg_tasks", []):
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    for name in ("postgres", "qdrant", "falkor"):
        conn = getattr(app.state, name, None)
        if conn is not None:
            try:
                conn.close()
            except Exception as e:
                logger.error(f"Error closing {name}: {e}")

    logger.info("Agent Gateway stopped")
