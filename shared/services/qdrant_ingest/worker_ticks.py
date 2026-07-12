"""Background worker tick functions for qdrant_ingestor.

Each tick function claims one pending task from PostgreSQL, processes it,
and updates the task state. Designed to be called from an asyncio poll loop
in main.py via _worker_loop.
"""
from __future__ import annotations

import logging

from fastapi import FastAPI

# TODO (falkor-worker): re-enable when FalkorDB is activated
# from qdrant_client.models import FieldCondition, Filter, MatchValue

from app_modules.qdrant_ingestor.setting import QDRANT_COLLECTION
from shared.services.qdrant_ingest import ingest_task_service as ts
from shared.services.qdrant_ingest.callback_service import send_callback
from shared.services.qdrant_ingest.qdrant_ingest_service import run_qdrant_ingest
# TODO (falkor-worker): re-enable when FalkorDB is activated
# from shared.services.qdrant_ingest.version_service import upsert_document_version

logger = logging.getLogger(__name__)


def qdrant_tick(app: FastAPI) -> bool:
    """One Qdrant worker tick - claim + process + callback trigger."""
    task = ts.claim_qdrant()
    if not task:
        return False

    row_id = str(task["id"])
    src = f"{task['source_id']} v{task['version_num']}"
    logger.info(f"[qdrant-worker] claimed task {task['task_id']} - {src}")

    try:
        existing_chunks = ts.find_done_by_hash(task["source_id"], task["content_hash"])
        if existing_chunks is not None:
            logger.info(f"[qdrant-worker] SKIP {src} - content_hash unchanged, reusing chunk_count={existing_chunks}")
            ts.on_success_qdrant(row_id, existing_chunks)
            logger.info(f"[qdrant-worker] DONE (skipped) {src}")
        else:
            chunk_count = run_qdrant_ingest(
                client=app.state.qdrant.get_client(),
                collection_name=QDRANT_COLLECTION,
                source_id=task["source_id"],
                file_name=task["file_name"],
                file_content=task["file_content"],
                permission=task["permission"],
                version_num=task["version_num"],
            )
            ts.on_success_qdrant(row_id, chunk_count)
            logger.info(f"[qdrant-worker] DONE {src} - {chunk_count} chunks")
    except Exception as e:
        logger.error(f"[qdrant-worker] FAILED {src} - {e}", exc_info=True)
        try:
            ts.on_failure_qdrant(row_id, str(e))
        except Exception as fe:
            logger.error(f"[qdrant-worker] CRITICAL: on_failure_qdrant also failed - {fe}", exc_info=True)

    if task["target"] == 1:
        updated = ts.get_task(str(task["task_id"]))
        if updated:
            send_callback(updated)

    return True


# TODO (falkor-worker): used by falkor_tick - re-enable when FalkorDB is activated
# def _fetch_qdrant_points(app: FastAPI, source_id: str, version_num: int) -> list:
#     """Scroll all Qdrant points for a given source_id + version_num."""
#     client = app.state.qdrant.get_client()
#     scroll_filter = Filter(must=[
#         FieldCondition(key="source_id", match=MatchValue(value=source_id)),
#         FieldCondition(key="version_num", match=MatchValue(value=version_num)),
#     ])
#     points, _ = client.scroll(
#         collection_name=QDRANT_COLLECTION,
#         scroll_filter=scroll_filter,
#         with_payload=True,
#         with_vectors=False,
#         limit=10_000,
#     )
#     logger.info(f"[falkor-worker] fetched {len(points)} Qdrant points for {source_id} v{version_num}")
#     return points


# TODO (falkor-worker): re-enable when FalkorDB is activated
# def falkor_tick(app: FastAPI) -> bool:
#     """One Falkor worker tick - claim + process + callback trigger."""
#     task = ts.claim_falkor()
#     if not task:
#         return False
#
#     row_id = str(task["id"])
#     src = f"{task['source_id']} v{task['version_num']}"
#     logger.info(f"[falkor-worker] claimed task {task['task_id']} - {src}")
#
#     try:
#         graph = app.state.falkor.get_graph()
#         points = _fetch_qdrant_points(app, task["source_id"], task["version_num"])
#         logger.info(f"[falkor-worker] writing to graph '{graph.name}' for {src}")
#         upsert_document_version(
#             graph=graph,
#             source_id=task["source_id"],
#             file_name=task["file_name"],
#             permission=task["permission"],
#             version_num=task["version_num"],
#             chunk_count=task["chunk_count"] or 0,
#             qdrant_points=points,
#         )
#         ts.on_success_falkor(row_id)
#         logger.info(f"[falkor-worker] DONE {src}")
#     except Exception as e:
#         logger.error(f"[falkor-worker] FAILED {src} - {e}", exc_info=True)
#         ts.on_failure_falkor(row_id, str(e))
#
#     updated = ts.get_task(str(task["task_id"]))
#     if updated:
#         send_callback(updated)
#
#     return True


def callback_tick(app: FastAPI) -> bool:
    """Retry pending/failed callbacks."""
    tasks = ts.get_pending_callbacks()
    for task in tasks:
        send_callback(task)
    return bool(tasks)
