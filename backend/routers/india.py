"""GET /api/india router serving All-India live CPCB stations, Climate TRACE, and FIRMS fires."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from backend.schemas import IndiaOverviewResponse

router = APIRouter(prefix="/api", tags=["india"])


@router.get("/india", response_model=IndiaOverviewResponse)
async def get_india_overview(
    request: Request,
    refresh: bool = Query(False, description="Force bypass 45-min SQLite cache"),
) -> IndiaOverviewResponse:
    engine = request.app.state.engine
    payload = await engine.india_overview(force_refresh=refresh)
    return IndiaOverviewResponse(**payload)
