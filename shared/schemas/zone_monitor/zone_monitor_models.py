from datetime import datetime

from pydantic import BaseModel


class PresencePeriod(BaseModel):
    is_absent: bool
    period_from: datetime
    period_to: datetime | None = None  # None = đang diễn ra


class ZoneSummary(BaseModel):
    zone_id: str
    periods: list[PresencePeriod]
    total_periods: int


class SummaryResponse(BaseModel):
    camera_id: str
    zones: list[ZoneSummary]
