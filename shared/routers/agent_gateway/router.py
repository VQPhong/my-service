import asyncio
import logging
import time

from fastapi import APIRouter, HTTPException, Request

from shared.agents.registry import AGENT_REGISTRY
from shared.schemas.agent_gateway.models import AgentRunRequest, AgentTaskResponse
from shared.services.agent_gateway import agent_task_service as ts
from shared.services.agent_gateway.agent_registry_service import resolve_agent_type

logger = logging.getLogger(__name__)

router = APIRouter(tags=["agents"])


@router.post("/run", status_code=202)
async def run_agent(request: Request, body: AgentRunRequest):
    """Submit an agent task. agent_type is optional - falls back to semantic routing."""
    agent_type = body.agent_type

    # Fallback chain: explicit → semantic search ag_agents → default "skill"
    if not agent_type or agent_type not in AGENT_REGISTRY:
        if agent_type and agent_type not in AGENT_REGISTRY:
            logger.info(f"run_agent: unknown agent_type='{agent_type}', falling back to semantic routing")

        qdrant = getattr(request.app.state, "qdrant", None)
        if qdrant is not None:
            agent_type = resolve_agent_type(qdrant.get_client(), body.user_input)
        else:
            agent_type = "skill"

    task_id = ts.create_task(agent_type, body.model_dump())
    return {"task_id": task_id, "resolved_agent_type": agent_type}


def _poll_task_sync(task_id: str, interval: float = 0.5) -> dict:
    """Blocking poll - runs in thread pool via asyncio.to_thread."""
    while True:
        task = ts.get_task(task_id)
        if task and task["status"] in (2, 3):  # DONE=2, FAILED=3
            return task
        time.sleep(interval)


@router.post("/run/sync", status_code=200)
async def run_agent_sync(request: Request, body: AgentRunRequest):
    """Submit task and block until done (timeout 30s). Used by chatbot_agent."""
    agent_type = body.agent_type

    if not agent_type or agent_type not in AGENT_REGISTRY:
        if agent_type and agent_type not in AGENT_REGISTRY:
            logger.info(f"run_agent_sync: unknown agent_type='{agent_type}', falling back to semantic routing")

        qdrant = getattr(request.app.state, "qdrant", None)
        agent_type = resolve_agent_type(qdrant.get_client(), body.user_input) if qdrant else "skill"

    task_id = await asyncio.to_thread(ts.create_task, agent_type, body.model_dump())

    try:
        task = await asyncio.wait_for(
            asyncio.to_thread(_poll_task_sync, task_id),
            timeout=30.0,
        )
    except asyncio.TimeoutError:
        raise HTTPException(504, "Agent task timed out after 30s")

    if task["status"] == 3:  # FAILED
        raise HTTPException(502, task.get("error") or "Agent task failed")

    return task


@router.get("/tasks/{task_id}", response_model=AgentTaskResponse)
async def get_task_status(request: Request, task_id: str):
    task = ts.get_task(task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    return task
