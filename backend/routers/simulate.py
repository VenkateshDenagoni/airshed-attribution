"""POST /api/simulate router for Stage 4 what-if policy mitigation sliders."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.schemas import SimulateRequest, SimulateResponse

router = APIRouter(prefix="/api", tags=["simulation"])


@router.post("/simulate", response_model=SimulateResponse)
def post_simulate(request: Request, body: SimulateRequest) -> SimulateResponse:
    engine = request.app.state.engine
    result = engine.simulate(
        lat=body.lat,
        lon=body.lon,
        multipliers=body.multipliers,
        timestamp_utc=body.timestamp_utc,
    )
    return SimulateResponse(**result)
