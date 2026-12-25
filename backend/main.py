"""FastAPI entry point serving All-India live attribution, simulation, and background live poller."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.engine import AirshedEngine
from backend.routers import attribution, health, india, simulate

logger = logging.getLogger(__name__)


async def _live_poller_loop(engine: AirshedEngine, interval_seconds: int = 900) -> None:
    """Keep All-India CPCB, Open-Meteo wind/CAMS, and FIRMS fires warm in SQLite cache."""
    while True:
        try:
            await engine.warmup_live_cycle()
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
            logger.debug("Background live warmup cycle skipped: %s", exc)
        await asyncio.sleep(interval_seconds)


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = AirshedEngine()
    app.state.engine = engine
    poller_task: asyncio.Task[None] | None = None
    preload_task: asyncio.Task[None] | None = None
    if os.getenv("AIRSHED_DISABLE_POLLER") != "1":
        preload_task = asyncio.create_task(engine.preload_all_contexts())
        poller_task = asyncio.create_task(_live_poller_loop(engine))
    try:
        yield
    finally:
        for task in (poller_task, preload_task):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task


app = FastAPI(
    title="Airshed Attribution API",
    version="0.3.0",
    description="All-India always-live 5-stage hybrid ML/physics source attribution & policy simulator.",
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
