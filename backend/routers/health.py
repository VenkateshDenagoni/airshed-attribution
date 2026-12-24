"""GET /api/health router reporting sensor freshness, DAE repair ratio, and map layers."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from backend.schemas import HealthResponse

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(
    request: Request,
    city: str | None = Query(None, description="Configured airshed city name"),
) -> HealthResponse:
    engine = request.app.state.engine
    try:
        return HealthResponse(**engine.health(city=city))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
