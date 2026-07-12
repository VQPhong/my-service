from datetime import datetime
from pydantic import BaseModel
from typing import List


class FrameViolationResult(BaseModel):
    frame_id: str
    timestamp: datetime
    ok_count: int
    ng_count: int
    warning_count: int


class SessionViolationResponse(BaseModel):
    session: str
    total_frames: int
    results: List[FrameViolationResult]
