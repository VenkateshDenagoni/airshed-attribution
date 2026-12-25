"""GET /api/india router serving All-India live CPCB stations, Climate TRACE, and FIRMS fires."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from backend.schemas import IndiaOverviewResponse

router = APIRouter(prefix="/api", tags=["india"])


@router.get("/india", response_model=IndiaOverviewResponse)
async def get_india_overview(
    request: Request,
    refresh: bool = Query(False, description="Force bypass 45-min SQLite cache"),
    hours_ago: int = Query(0, ge=0, le=24, description="Timeline scrubber offset (0=now, 1..24h back)"),
) -> IndiaOverviewResponse:
    engine = request.app.state.engine
    payload = await engine.india_overview(force_refresh=refresh, hours_ago=hours_ago)
    return IndiaOverviewResponse(**payload)
