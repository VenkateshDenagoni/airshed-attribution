"""GET /api/health router reporting sensor freshness, DAE repair ratio, and map layers."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.schemas import HealthResponse

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    engine = request.app.state.engine
    return HealthResponse(**engine.health())
