"""GET /api/attribute router for single-coordinate source attribution & Sankey payload."""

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
    city: str | None = Query(None, description="Configured airshed city name"),
    timestamp: str | None = Query(None, description="Optional ISO UTC timestamp"),
    mode: Literal["auto", "live", "historical"] = Query(
        "auto", description="Live CPCB/Open-Meteo mode, historical archive, or auto-cached"
    ),
) -> AttributionResponse:
    engine = request.app.state.engine
    try:
        result = await engine.attribute(
            lat=lat, lon=lon, city=city, timestamp_utc=timestamp, mode=mode
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return AttributionResponse(**result)
