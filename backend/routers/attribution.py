"""GET /api/attribute router for single-coordinate source attribution & Sankey payload."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from backend.schemas import AttributionResponse

router = APIRouter(prefix="/api", tags=["attribution"])


@router.get("/attribute", response_model=AttributionResponse)
def get_attribution(
    request: Request,
    lat: float = Query(..., ge=-90.0, le=90.0, description="Target latitude (EPSG:4326)"),
    lon: float = Query(..., ge=-180.0, le=180.0, description="Target longitude (EPSG:4326)"),
    timestamp: str | None = Query(None, description="Optional ISO UTC timestamp"),
) -> AttributionResponse:
    engine = request.app.state.engine
    result = engine.attribute(lat=lat, lon=lon, timestamp_utc=timestamp)
    return AttributionResponse(**result)
