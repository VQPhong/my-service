from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Query

from shared.schemas.zone_monitor.zone_monitor_models import SummaryResponse
from shared.services.zone_monitor.event_service import get_events_summary

router = APIRouter(prefix="/zone-monitor", tags=["zone-monitor"])


@router.get("/events/summary", response_model=SummaryResponse)
def events_summary(
    camera_id: str = Query(..., description="CV_Camera.Id"),
    zone_id: Optional[str] = Query(None, description="Lọc theo zone cụ thể (tuỳ chọn)"),
    from_dt: Optional[datetime] = Query(None, description="Từ thời điểm - ISO 8601"),
    to_dt: Optional[datetime] = Query(None, description="Đến thời điểm - ISO 8601"),
):
    """Tóm tắt có mặt / vắng mặt theo từng zone.

    Các event liên tiếp cùng is_absent được gộp thành một period.
    period_to = null nghĩa là period đang diễn ra (chưa kết thúc).
    """
    return get_events_summary(camera_id, zone_id, from_dt, to_dt)
