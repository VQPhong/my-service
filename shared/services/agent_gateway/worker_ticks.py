from __future__ import annotations

import logging

from fastapi import FastAPI

from shared.agents.context import AgentContext
from shared.agents.registry import AGENT_REGISTRY
from shared.services.agent_gateway import agent_task_service as ts

logger = logging.getLogger(__name__)


def _get_model(app: FastAPI) -> str:
    return getattr(app.state, "agent_llm_model", "qwen2.5:7b-instruct")


def agent_tick(app: FastAPI) -> bool:
    task = ts.claim_task()
    if not task:
        return False

    agent_cls = AGENT_REGISTRY.get(task["agent_type"])
    if not agent_cls:
        ts.on_failure(
            task["id"],
            f"Unknown agent_type: {task['agent_type']}",
            permanent=True,
        )
        return True

    try:
        ctx = AgentContext.from_input(task["input"])
        ctx.connections = {
            "postgres": app.state.postgres,
            "qdrant":   app.state.qdrant.get_client() if getattr(app.state, "qdrant", None) else None,
            "falkor":   app.state.falkor.get_graph()  if getattr(app.state, "falkor", None) else None,
        }

        result_ctx = agent_cls().run(ctx, app.state.ollama, _get_model(app))
        ts.on_success(task["id"], {"response": result_ctx.result})
        logger.info(f"[agent-worker] DONE task={task['task_id']} agent={task['agent_type']}")
    except Exception as e:
        logger.error(f"[agent-worker] FAILED task={task['task_id']}: {e}", exc_info=True)
        ts.on_failure(task["id"], str(e))

    return True


def watchdog_tick(app: FastAPI) -> bool:
    count = ts.reset_stuck_tasks(timeout_minutes=15)
    if count:
        logger.warning(f"[agent-watchdog] reset {count} stuck task(s)")
    return bool(count)
