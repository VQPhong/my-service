from __future__ import annotations

from pydantic import BaseModel


class SurveyDraft(BaseModel):
    title:            str | None = None
    goal:             str | None = None
    current_process:  str | None = None
    expected_process: str | None = None
    department:       str | None = None
    priority:         str | None = None


class SurveyChatRequest(BaseModel):
    # TODO: lấy username từ auth middleware (JWT / session token) thay vì client tự gửi
    username:        str
    session_id:      str            # uuid4, client tạo và giữ suốt session
    user_input:      str
    draft:           SurveyDraft   # client giữ và gửi lại mỗi turn
    stall_count:     int = 0       # loop detection state - client giữ
    prev_issue_keys: list[str] = []  # loop detection state - client giữ


class SurveyChatResponse(BaseModel):
    updated_draft:   SurveyDraft        # client lưu lại để gửi lượt sau
    quality_issues:  dict[str, str]
    next_action:     str                # "ask" | "complete"
    response_to_user: str
    stall_count:     int                # client lưu lại
    prev_issue_keys: list[str]          # client lưu lại
    loop_detected:   bool
    loop_issues:     dict[str, str]     # issues hiển thị khi loop_detected=True


class SurveySubmitRequest(BaseModel):
    # TODO: lấy username từ auth middleware
    username: str
    draft:    SurveyDraft               # final complete draft từ client


class SurveyHistoryResponse(BaseModel):
    turns: list[dict]                   # [{role, content}, ...]
