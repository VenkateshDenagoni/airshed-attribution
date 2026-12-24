"""POST /api/simulate router for Stage 4 what-if policy mitigation sliders."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from backend.schemas import SimulateRequest, SimulateResponse

router = APIRouter(prefix="/api", tags=["simulation"])


@router.post("/simulate", response_model=SimulateResponse)
def post_simulate(
    request: Request,
    body: SimulateRequest,
    city: str | None = Query(None, description="Optional city override"),
) -> SimulateResponse:
    engine = request.app.state.engine
    try:
        result = engine.simulate(
            lat=body.lat,
            lon=body.lon,
            multipliers=body.multipliers,
            city=city or body.city,
            timestamp_utc=body.timestamp_utc,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return SimulateResponse(**result)
