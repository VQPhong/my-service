"""HTTP callback to ABP - at-least-once with exponential backoff."""
from __future__ import annotations

import ipaddress
import logging
from urllib.parse import urlparse
from uuid import UUID

import httpx

from shared.schemas.qdrant_ingest.models import CallbackDto
from shared.services.qdrant_ingest import ingest_task_service as ts

logger = logging.getLogger(__name__)


def _validate_callback_url(url: str) -> None:
    """Reject non-http(s) schemes and private/loopback IP targets (SSRF prevention)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"callback_url scheme not allowed: {parsed.scheme!r}")
    hostname = parsed.hostname or ""
    try:
        addr = ipaddress.ip_address(hostname)
        if addr.is_private or addr.is_loopback or addr.is_link_local:
            raise ValueError(f"callback_url targets a private/loopback address: {hostname}")
    except ValueError as exc:
        if "callback_url" in str(exc):
            raise
        # hostname is a domain name, not a raw IP - allow it


def _resolve_status(task: dict) -> str:
    if task["target"] == 1:
        return "succeeded" if task["qdrant_status"] == 2 else "failed"
    if task["qdrant_status"] == 2 and task.get("falkor_status") == 2:
        return "succeeded"
    return "failed"


def send_callback(task: dict):
    """Send HTTP callback for a completed task. Updates callback_status in DB."""
    if not task.get("callback_url"):
        return
    try:
        _validate_callback_url(task["callback_url"])
    except ValueError as e:
        logger.error(f"callback_url rejected (SSRF guard): {e}")
        ts.mark_callback_failed(str(task["id"]), str(e), 1)
        return

    status = _resolve_status(task)
    error_message = None
    if status == "failed":
        error_message = task.get("qdrant_error") or task.get("falkor_error")

    payload = CallbackDto(
        task_id=UUID(str(task["task_id"])),
        source_name=task["file_name"],
        status=status,
        abp_entity_id=task.get("abp_entity_id"),
        error_message=error_message,
    )

    attempts = (task.get("callback_attempts") or 0) + 1
    try:
        with httpx.Client(timeout=10) as client:
            r = client.post(
                task["callback_url"],
                json=payload.model_dump(by_alias=True),
            )
            r.raise_for_status()
        ts.mark_callback_done(str(task["id"]))
        logger.info(f"Callback sent for task {task['task_id']} - status={status}")
    except Exception as e:
        logger.warning(f"Callback failed for task {task['task_id']} (attempt {attempts}): {e}")
        ts.mark_callback_failed(str(task["id"]), str(e), attempts)
