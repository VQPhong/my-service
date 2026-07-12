import logging
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app_modules.qdrant_ingestor.setting import QDRANT_SKILLS_COLLECTION
from shared.schemas.agent_skill.models import (
    SkillSearchDto,
    SkillSearchResponse,
    SkillUpsertDto,
    SkillUpsertResponse,
)
from shared.services.agent_skill import skill_service as ss

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/skills", tags=["skills"])


@router.post("", response_model=SkillUpsertResponse, status_code=201)
async def upsert_skill(request: Request, dto: SkillUpsertDto):
    """Tạo hoặc cập nhật một skill trong registry.

    Nếu skill cùng `name` đã tồn tại, embedding và payload sẽ được ghi đè.
    """
    client = request.app.state.qdrant.get_client()
    try:
        skill_id = ss.upsert_skill(client, QDRANT_SKILLS_COLLECTION, dto)
    except Exception as e:
        logger.error(f"POST /skills error: {e}", exc_info=True)
        raise HTTPException(503, "Failed to upsert skill")
    return SkillUpsertResponse(skill_id=skill_id)


@router.get("/search", response_model=SkillSearchResponse)
async def search_skills(
    request: Request,
    query: Annotated[str, Query(description="Câu hỏi / prompt của người dùng")],
    permission: Annotated[Optional[str], Query(description="Lọc theo permission")] = None,
    limit: Annotated[int, Query(ge=1, le=20)] = 5,
    score_threshold: Annotated[float, Query(ge=0.0, le=1.0)] = 0.5,
):
    """Tìm kiếm skill phù hợp với câu hỏi / prompt của người dùng.

    Trả về danh sách skill có semantic score >= score_threshold,
    kèm payload_schema để caller (agent) biết cần truyền tham số gì.
    """
    dto = SkillSearchDto(
        query=query,
        permission=permission,
        limit=limit,
        score_threshold=score_threshold,
    )
    client = request.app.state.qdrant.get_client()
    try:
        results = ss.search_skills(client, QDRANT_SKILLS_COLLECTION, dto)
    except Exception as e:
        logger.error(f"GET /skills/search error: {e}", exc_info=True)
        raise HTTPException(503, "Failed to search skills")
    return SkillSearchResponse(results=results)
