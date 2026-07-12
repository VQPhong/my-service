from __future__ import annotations

from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, field_validator
from pydantic.alias_generators import to_camel

_abp_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

_VALID_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}


class SkillUpsertDto(BaseModel):
    """DTO nhận từ caller để tạo hoặc cập nhật một skill."""
    model_config = _abp_config

    name: str
    description: str                        # embedded - mô tả khi nào dùng skill này
    permission: str                         # phân quyền truy cập skill
    api_url: str                            # endpoint đầy đủ
    http_method: str                        # GET/POST/PUT/PATCH/DELETE
    payload_schema: dict[str, Any]          # JSON Schema tham số đầu vào
    response_description: str               # mô tả kết quả trả về
    example_prompts: list[str] = []         # câu hỏi mẫu - cũng được embed
    is_active: bool = True

    @field_validator("http_method")
    @classmethod
    def validate_method(cls, v: str) -> str:
        upper = v.upper()
        if upper not in _VALID_METHODS:
            raise ValueError(f"http_method must be one of {_VALID_METHODS}")
        return upper


class SkillUpsertResponse(BaseModel):
    model_config = _abp_config

    skill_id: UUID
    message: str = "OK"


class SkillSearchDto(BaseModel):
    """DTO tìm kiếm skill theo ngữ nghĩa."""
    model_config = _abp_config

    query: str
    permission: Optional[str] = None       # lọc theo permission (None = tất cả)
    limit: int = 5
    score_threshold: float = 0.5


class SkillResult(BaseModel):
    """Một skill trả về từ kết quả tìm kiếm."""
    model_config = _abp_config

    skill_id: UUID
    score: float
    name: str
    description: str
    permission: str
    api_url: str
    http_method: str
    payload_schema: dict[str, Any]
    response_description: str
    example_prompts: list[str]
    is_active: bool


class SkillSearchResponse(BaseModel):
    model_config = _abp_config

    results: list[SkillResult]
