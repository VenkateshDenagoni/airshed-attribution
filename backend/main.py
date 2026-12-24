"""FastAPI entry point serving /api/attribute, /api/simulate, /api/health, and /api/india."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.engine import AirshedEngine
from backend.routers import attribution, health, india, simulate


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = AirshedEngine()
    yield


app = FastAPI(
    title="Airshed Attribution API",
    version="0.2.0",
    description="Prior-anchored 5-stage hybrid ML/physics source attribution & policy simulator across India.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(attribution.router)
app.include_router(simulate.router)
app.include_router(health.router)
app.include_router(india.router)
