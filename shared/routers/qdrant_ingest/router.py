import hashlib
import logging
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request

from shared.schemas.qdrant_ingest.models import (
    AbpIngestRequestDto,
    IngestAcceptedResponse,
    IngestRequestDto,
    TaskStatusResponse,
)
from shared.services.qdrant_ingest import ingest_task_service as ts

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ingest", tags=["ingest"])

_DEFAULT_TARGET = 1  # QDRANT_ONLY


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@router.post("", response_model=IngestAcceptedResponse, status_code=202)
async def ingest(request: Request, dto: AbpIngestRequestDto):
    if not dto.file_content.strip():
        raise HTTPException(400, "file_content is empty")

    try:
        latest = ts.get_latest_version(dto.file_name)
        version_num = (latest["version_num"] + 1) if latest else 1
        prev_chunk_count = latest["chunk_count"] if latest else None
    except Exception as e:
        logger.error(f"POST /ingest version lookup error: {e}", exc_info=True)
        raise HTTPException(503, "Service temporarily unavailable")

    internal = IngestRequestDto(
        task_id=uuid4(),
        source_id=dto.file_name,
        file_name=dto.file_name,
        file_content=dto.file_content,
        permission=dto.permission,
        target=_DEFAULT_TARGET,
        version_num=version_num,
        prev_chunk_count=prev_chunk_count,
        content_hash=_sha256(dto.file_content),
        callback_url=dto.callback_url,
        abp_entity_id=dto.abp_entity_id,
    )
    logger.info(
        f"POST /ingest - source={internal.source_id} v{internal.version_num} "
        f"hash={internal.content_hash[:8]}..."
    )

    try:
        row_id = ts.create_task(internal)
        if row_id is None:
            logger.info(f"POST /ingest - {internal.source_id} v{internal.version_num} already exists (idempotent)")
            existing = ts.get_task_by_source_version(internal.source_id, internal.version_num)
            if not existing:
                raise HTTPException(500, "Task lookup failed after conflict")
            return IngestAcceptedResponse(task_id=existing["task_id"])
        logger.info(f"POST /ingest - task={internal.task_id} created (row={row_id})")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"POST /ingest DB error: {e}", exc_info=True)
        raise HTTPException(503, "Service temporarily unavailable")

    return IngestAcceptedResponse(task_id=internal.task_id)


@router.get("/tasks/{task_id}", response_model=TaskStatusResponse)
async def get_task(request: Request, task_id: UUID):
    try:
        task = ts.get_task(str(task_id))
    except Exception as e:
        logger.error(f"GET /ingest/tasks/{task_id} DB error: {e}", exc_info=True)
        raise HTTPException(503, "Service temporarily unavailable")

    if not task:
        raise HTTPException(404, "Task not found")

    return TaskStatusResponse(
        task_id=task["task_id"],
        file_name=task["file_name"],
        source_id=task["source_id"],
        version_num=task["version_num"],
        target=task["target"],
        qdrant_status=task["qdrant_status"],
        falkor_status=task["falkor_status"],
        chunk_count=task["chunk_count"],
        qdrant_error=task["qdrant_error"],
        falkor_error=task["falkor_error"],
        created_at=str(task["created_at"]),
        updated_at=str(task["updated_at"]) if task["updated_at"] else None,
    )


@router.post("/tasks/{task_id}/reset", status_code=200)
async def reset_task(request: Request, task_id: UUID):
    try:
        updated = ts.reset_task(str(task_id))
    except Exception as e:
        logger.error(f"POST /ingest/tasks/{task_id}/reset DB error: {e}", exc_info=True)
        raise HTTPException(503, "Service temporarily unavailable")

    if not updated:
        raise HTTPException(404, "Task not found or not in FAILED state")
    return {"message": "Reset to PENDING"}
