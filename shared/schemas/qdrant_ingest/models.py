from typing import Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


# ABP .NET uses camelCase JSON by default (System.Text.Json / Newtonsoft).
# alias_generator=to_camel: Python snake_case ↔ camelCase wire format.
# populate_by_name=True: also accepts snake_case directly (dev/testing).
_abp_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class AbpIngestRequestDto(BaseModel):
    """DTO received from ABP - only fields ABP needs to send."""
    model_config = _abp_config

    file_name: str
    file_content: str
    permission: str
    callback_url: Optional[str] = None
    abp_entity_id: Optional[str] = None  # pass-through: stored and echoed in callback


class IngestRequestDto(BaseModel):
    """Internal DTO - fully resolved before hitting the service layer."""
    model_config = _abp_config

    task_id: UUID
    source_id: str
    file_content: str
    file_name: str
    permission: str
    target: int
    version_num: int
    prev_chunk_count: Optional[int] = None
    content_hash: str
    callback_url: Optional[str] = None
    abp_entity_id: Optional[str] = None


class CallbackDto(BaseModel):
    model_config = _abp_config

    task_id: UUID                          # idempotency key → taskId
    source_name: str                       # file_name → sourceName
    status: str                            # "succeeded" | "failed"
    abp_entity_id: Optional[str] = None   # ABP record ID → abpEntityId
    error_message: Optional[str] = None   # populated only when failed → errorMessage


class IngestAcceptedResponse(BaseModel):
    task_id: UUID
    message: str = "Accepted"


class TaskStatusResponse(BaseModel):
    task_id: UUID
    file_name: str
    source_id: str
    version_num: int
    target: int
    qdrant_status: Optional[int]
    falkor_status: Optional[int]
    chunk_count: Optional[int]
    qdrant_error: Optional[str]
    falkor_error: Optional[str]
    created_at: str
    updated_at: Optional[str]
