"""Pydantic response and request models for the FastAPI attribution & simulation API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DriverItem(BaseModel):
    feature: str
    label: str
    shap_value: float
    feature_value: float
    direction: str
    explanation: str


class ErrorBand(BaseModel):
    mean_ug: float
    ci_low_ug: float
    ci_high_ug: float
    plus_minus_pct: float


class SankeyNode(BaseModel):
    name: str
    category: str
    value: float
    plus_minus_pct: float | None = None
    ci_low_ug: float | None = None
    ci_high_ug: float | None = None


class SankeyLink(BaseModel):
    source: str
    target: str
    value: float
    source_key: str | None = None
    plus_minus_pct: float
    ci_low_ug: float
    ci_high_ug: float
    drivers: list[DriverItem] = Field(default_factory=list)


class AttributionResponse(BaseModel):
    city: str
    resolution_tier: str = "airshed_0.01deg"
    driver_mode: str = "tree_shap"
    hours_ago: int = 0
    timestamp_utc: str
    lat: float
    lon: float
    nearest_grid_id: str
    data_mode: str
    total_pm25_ug: float
    regional_pm25_ug: float
    local_pm25_ug: float
    aqi: int
    aqi_category: str
    mass_residual_pct: float
    inference_ms: float
    wind_speed_ms: float
    wind_direction_deg: float
    u_wind: float
    v_wind: float
    pblh_m: float
    repaired_stations_count: int = 0
    ambient_readings: dict[str, float | None] = Field(default_factory=dict)
    advisory: dict[str, str] = Field(default_factory=dict)
    upwind_culprits: list[dict[str, Any]] = Field(default_factory=list)
    sector_shares_ug: dict[str, float]
    sector_shares_pct: dict[str, float]
    error_bands: dict[str, ErrorBand]
    shap_drivers: dict[str, list[DriverItem]]
    sankey_nodes: list[SankeyNode]
    sankey_links: list[SankeyLink]
    upwind_plume_geojson: dict[str, Any]


class SimulateRequest(BaseModel):
    lat: float
    lon: float
    city: str | None = None
    timestamp_utc: str | None = None
    multipliers: dict[str, float] = Field(default_factory=dict)


class SimulateResponse(BaseModel):
    city: str
    timestamp_utc: str
    lat: float
    lon: float
    baseline_pm25: float
    simulated_pm25: float
    delta_pm25: float
    delta_pct: float
    baseline_aqi: int
    baseline_category: str
    simulated_aqi: int
    simulated_category: str
    delta_aqi: int
    baseline_sectors_ug: dict[str, float]
    simulated_sectors_ug: dict[str, float]
    sankey_nodes: list[SankeyNode]
    sankey_links: list[SankeyLink]
    inference_ms: float
    model_mode: str = "linear"


class HealthResponse(BaseModel):
    status: str
    city: str
    center_lat: float
    center_lon: float
    grid_cells: int
    station_count: int
    repaired_fraction: float
    data_freshness_utc: str
    configured_cities: list[str]
    trained_cities: list[str]
    available_timestamps: list[str]
    live_cache_enabled: bool = True
    artifacts_loaded: dict[str, bool]
    grid_heatmap: list[dict[str, float]]
    stations: list[dict[str, Any]]
    point_sources: list[dict[str, Any]]
    firms_fires: list[dict[str, Any]]


class IndiaOverviewResponse(BaseModel):
    status: str
    api_key_required: bool
    source_note: str
    hours_ago: int = 0
    total_stations: int
    total_cities: int
    data_freshness_utc: str | None = None
    repaired_station_ids: list[str] = Field(default_factory=list)
    wind_grid: dict[str, Any] = Field(default_factory=dict)
    cams_points: list[dict[str, float]] = Field(default_factory=list)
    cities: list[dict[str, Any]]
    stations: list[dict[str, Any]]
    point_sources: list[dict[str, Any]]
    firms_fires: list[dict[str, Any]]
