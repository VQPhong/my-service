import logging
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from shared.core.setting_common import QDRANT_PROPOSAL_COLLECTION
from shared.schemas.software_proposal.models import (
    ProposalSearchResponse,
    ProposalUpsertDto,
    ProposalUpsertResponse,
)
from shared.services.software_proposal import proposal_service as ps

logger = logging.getLogger(__name__)

# NOTE: proposals use direct Qdrant upsert - they never go through the ingest
# task pipeline, so they have no falkor_status and never touch FalkorDB.
router = APIRouter(prefix="/proposals", tags=["proposals"])


@router.post("", response_model=ProposalUpsertResponse, status_code=201)
async def upsert_proposal(request: Request, dto: ProposalUpsertDto):
    """Tạo hoặc cập nhật một software proposal.

    Nếu `ssms_id` đã tồn tại, version cũ sẽ được archive và version mới được tạo.
    Trả về danh sách đề xuất tương tự và phân tích LLM đồng bộ.
    """
    client = request.app.state.qdrant.get_client()
    try:
        result = ps.upsert_proposal(client, QDRANT_PROPOSAL_COLLECTION, dto)
    except Exception as e:
        logger.error(f"POST /proposals error: {e}", exc_info=True)
        raise HTTPException(503, "Failed to upsert proposal")
    return result


@router.get("/search", response_model=ProposalSearchResponse)
async def search_proposals(
    request: Request,
    query: Annotated[str, Query(description="Câu hỏi / prompt tìm kiếm")],
    department: Annotated[Optional[str], Query(description="Lọc theo phòng ban")] = None,
    status: Annotated[str, Query(description="Trạng thái proposal")] = "active",
    limit: Annotated[int, Query(ge=1, le=20)] = 5,
    score_threshold: Annotated[float, Query(ge=0.0, le=1.0)] = 0.5,
):
    """Tìm kiếm proposal theo semantic similarity.

    - `department`: optional - narrow kết quả theo phòng ban
    - `status`: mặc định `active`; có thể truyền `archived` để xem lịch sử
    """
    client = request.app.state.qdrant.get_client()
    try:
        results = ps.search_proposals(
            client,
            QDRANT_PROPOSAL_COLLECTION,
            query=query,
            limit=limit,
            score_threshold=score_threshold,
            department=department,
            status=status,
        )
    except Exception as e:
        logger.error(f"GET /proposals/search error: {e}", exc_info=True)
        raise HTTPException(503, "Failed to search proposals")
    return ProposalSearchResponse(results=results)


@router.get("/{ssms_id}")
async def get_proposal(request: Request, ssms_id: int):
    """Lấy proposal đang active theo SSMS ID."""
    client = request.app.state.qdrant.get_client()
    try:
        result = ps.get_proposal_by_ssms_id(client, QDRANT_PROPOSAL_COLLECTION, ssms_id)
    except Exception as e:
        logger.error(f"GET /proposals/{ssms_id} error: {e}", exc_info=True)
        raise HTTPException(503, "Failed to get proposal")
    if result is None:
        raise HTTPException(404, f"Proposal ssms_id={ssms_id} not found")
    return result
