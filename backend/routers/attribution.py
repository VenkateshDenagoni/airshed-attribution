"""GET /api/attribute router supporting Click-Anywhere India + 24h timeline scrubbing."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request

from backend.schemas import AttributionResponse

router = APIRouter(prefix="/api", tags=["attribution"])


@router.get("/attribute", response_model=AttributionResponse)
async def get_attribution(
    request: Request,
    lat: float = Query(..., ge=-90.0, le=90.0, description="Target latitude (EPSG:4326)"),
    lon: float = Query(..., ge=-180.0, le=180.0, description="Target longitude (EPSG:4326)"),
    city: str | None = Query(None, description="Optional city override ('auto' resolves by coordinate)"),
    timestamp: str | None = Query(None, description="Optional ISO UTC timestamp"),
    hours_ago: int = Query(0, ge=0, le=24, description="Timeline scrubber offset (0=now, 1..24h back)"),
    mode: Literal["auto", "live", "historical"] = Query(
        "live", description="Live real-time mode, historical archive, or cached auto"
    ),
) -> AttributionResponse:
    engine = request.app.state.engine
    try:
        result = await engine.attribute(
            lat=lat,
            lon=lon,
            city=None if (city or "").strip().lower() == "auto" else city,
            timestamp_utc=timestamp,
            hours_ago=hours_ago,
            mode=mode,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return AttributionResponse(**result)
