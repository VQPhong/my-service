import logging

from fastapi import APIRouter, HTTPException, Request

from app_modules.survey_proposal.setting import STALL_THRESHOLD, SURVEY_LLM_MODEL
from shared.core.setting_common import QDRANT_PROPOSAL_COLLECTION
from shared.schemas.software_proposal.models import ProposalUpsertDto
from shared.schemas.software_proposal.survey_models import (
    SurveyChatRequest,
    SurveyChatResponse,
    SurveyDraft,
    SurveyHistoryResponse,
    SurveySubmitRequest,
)
from shared.services.software_proposal import proposal_service as ps
from shared.services.software_proposal import survey_service as ss

logger = logging.getLogger(__name__)

router = APIRouter(tags=["survey"])

_DRAFT_FIELDS = ("title", "goal", "current_process", "expected_process", "department", "priority")


@router.post("/chat", response_model=SurveyChatResponse)
async def survey_chat(request: Request, body: SurveyChatRequest):
    # TODO: lấy username từ auth middleware (JWT / session token) thay vì body.username
    username   = body.username
    session_id = body.session_id

    # 1. Load PostgreSQL conversation history
    try:
        history = ss.load_history(username)
    except Exception as e:
        logger.error(f"load_history failed: {e}", exc_info=True)
        history = []

    # 2. Fetch Qdrant + FalkorDB context if department is known
    similar:  list[dict] = []
    patterns: list[dict] = []
    department = body.draft.department or ""

    if department:
        qdrant_conn = getattr(request.app.state, "qdrant", None)
        if qdrant_conn is not None:
            try:
                similar = ss.search_similar_proposals(qdrant_conn.get_client(), department)
                # logger.info(f"Search result similar: {similar}")
            except Exception as e:
                logger.warning(f"Qdrant search failed: {e}")

        falkor_conn = getattr(request.app.state, "falkor", None)
        if falkor_conn is not None:
            try:
                patterns = ss.get_dept_patterns(falkor_conn.get_graph(), department)
            except Exception as e:
                logger.warning(f"FalkorDB query failed: {e}")

    # 3. Determine turn index (rough - count from history length)
    turn_index = len(history)

    # 4. Save user turn
    try:
        ss.save_turn(username, session_id, turn_index, "user", body.user_input)
    except Exception as e:
        logger.error(f"save_turn (user) failed: {e}", exc_info=True)

    # 5. Build memory context + call LLM
    memory_ctx = ss.build_memory_context(username, history, similar, patterns, department)
    draft_dict = body.draft.model_dump()

    try:
        result = ss.call_survey_llm(
            request.app.state.ollama,
            SURVEY_LLM_MODEL,
            draft_dict,
            body.user_input,
            memory_ctx,
        )
    except Exception as e:
        logger.error(f"call_survey_llm failed: {e}", exc_info=True)
        raise HTTPException(503, "LLM call failed - thử lại sau.")

    # 6. Compute changed fields
    raw_updated = result.get("updated_draft", {})
    updated_dict = dict(draft_dict)  # start from current draft
    changed: list[str] = []
    for field in _DRAFT_FIELDS:
        val = raw_updated.get(field)
        if val is not None and str(val).strip():
            new_val = str(val).strip()
            if updated_dict.get(field) != new_val:
                changed.append(field)
            updated_dict[field] = new_val

    updated_draft   = SurveyDraft(**updated_dict)
    quality_issues  = result.get("quality_issues", {})
    next_action     = result.get("next_action", "ask")
    agent_response  = result.get("response_to_user", "")

    # 7. Loop detection
    new_stall, new_prev_keys, loop_detected = ss.detect_loop(
        changed=changed,
        current_issues=quality_issues,
        prev_issue_keys=set(body.prev_issue_keys),
        stall_count=body.stall_count,
        threshold=STALL_THRESHOLD,
    )

    # 8. Save agent turn
    try:
        ss.save_turn(username, session_id, turn_index + 1, "agent", agent_response)
    except Exception as e:
        logger.error(f"save_turn (agent) failed: {e}", exc_info=True)

    return SurveyChatResponse(
        updated_draft    = updated_draft,
        quality_issues   = quality_issues,
        next_action      = next_action,
        response_to_user = agent_response,
        stall_count      = new_stall,
        prev_issue_keys  = list(new_prev_keys),
        loop_detected    = loop_detected,
        loop_issues      = quality_issues if loop_detected else {},
    )


@router.post("/submit", status_code=201)
async def survey_submit(request: Request, body: SurveySubmitRequest):
    # TODO: lấy username từ auth middleware
    username = body.username
    draft    = body.draft

    # Validate all fields present
    missing = [f for f in _DRAFT_FIELDS if not getattr(draft, f)]
    if missing:
        raise HTTPException(422, f"Draft chưa đầy đủ - còn thiếu: {', '.join(missing)}")

    # Call proposal_service directly (shared layer)
    qdrant_conn = getattr(request.app.state, "qdrant", None)
    if qdrant_conn is None:
        raise HTTPException(503, "Qdrant không khả dụng - không thể submit proposal.")

    dto = ProposalUpsertDto(
        ssms_id          = 0,
        title            = draft.title or "",
        goal             = draft.goal or "",
        current_process  = draft.current_process or "",
        expected_process = draft.expected_process or "",
        user_explanation = "",
        department       = draft.department or "",
        priority         = draft.priority or "",
    )

    try:
        proposal_result = ps.upsert_proposal(
            qdrant_conn.get_client(),
            QDRANT_PROPOSAL_COLLECTION,
            dto,
        )
    except Exception as e:
        logger.error(f"upsert_proposal failed: {e}", exc_info=True)
        raise HTTPException(503, "Không thể tạo proposal - thử lại sau.")

    # Write FalkorDB graph (best-effort)
    falkor_conn = getattr(request.app.state, "falkor", None)
    falkor_written = False
    if falkor_conn is not None and draft.department and draft.title:
        try:
            ss.write_falkor_pattern(
                falkor_conn.get_graph(),
                username,
                draft.department,
                draft.title,
                draft.priority or "Bình thường",
            )
            falkor_written = True
        except Exception as e:
            logger.warning(f"write_falkor_pattern failed (non-fatal): {e}")

    return {**proposal_result.model_dump(), "falkor_written": falkor_written}


@router.get("/history/{username}", response_model=SurveyHistoryResponse)
async def get_history(request: Request, username: str):
    try:
        turns = ss.load_history(username, limit=20)
    except Exception as e:
        logger.error(f"get_history failed: {e}", exc_info=True)
        raise HTTPException(503, "Không thể tải lịch sử.")
    return SurveyHistoryResponse(turns=turns)
