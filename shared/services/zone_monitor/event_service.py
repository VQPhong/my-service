"""Zone monitor event aggregation - business logic only."""
from __future__ import annotations

from datetime import datetime
from itertools import groupby
from typing import Optional

from shared.repository.sqlite.zone_monitor_repo import fetch_zone_events
from shared.schemas.zone_monitor.zone_monitor_models import (
    PresencePeriod,
    SummaryResponse,
    ZoneSummary,
)


def get_events_summary(
    camera_id: str,
    zone_id: Optional[str] = None,
    from_dt: Optional[datetime] = None,
    to_dt: Optional[datetime] = None,
) -> SummaryResponse:
    rows = fetch_zone_events(camera_id, zone_id, from_dt, to_dt)
    if not rows:
        return SummaryResponse(camera_id=camera_id, zones=[])

    zone_summaries: list[ZoneSummary] = []
    for zid, zone_rows in groupby(rows, key=lambda r: r["zone_id"]):
        periods = _build_periods(list(zone_rows))
        zone_summaries.append(ZoneSummary(
            zone_id=zid,
            periods=periods,
            total_periods=len(periods),
        ))

    return SummaryResponse(camera_id=camera_id, zones=zone_summaries)


def _build_periods(rows: list) -> list[PresencePeriod]:
    """Group consecutive events with the same is_absent into one period.

    The last period has period_to=None (still ongoing).
    """
    if not rows:
        return []

    periods: list[PresencePeriod] = []
    group_first = rows[0]
    group_last  = rows[0]

    for row in rows[1:]:
        if row["is_absent"] == group_last["is_absent"]:
            group_last = row
        else:
            periods.append(PresencePeriod(
                is_absent=bool(group_first["is_absent"]),
                period_from=datetime.fromisoformat(group_first["created_at"]),
                period_to=datetime.fromisoformat(group_last["created_at"]),
            ))
            group_first = row
            group_last  = row

    periods.append(PresencePeriod(
        is_absent=bool(group_first["is_absent"]),
        period_from=datetime.fromisoformat(group_first["created_at"]),
        period_to=None,
    ))

    return periods
