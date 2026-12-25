"""Configurable airshed registry supporting pilot and multi-city Indian deployments."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class BoundingBox:
    """Geographic bounding box in EPSG:4326 decimal degrees."""

    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    def expand(self, margin_deg: float) -> BoundingBox:
        return BoundingBox(
            min_lon=self.min_lon - margin_deg,
            min_lat=self.min_lat - margin_deg,
            max_lon=self.max_lon + margin_deg,
            max_lat=self.max_lat + margin_deg,
        )


@dataclass(frozen=True)
class AirshedConfig:
    """City-level airshed configuration for ingestion, modeling, and serving."""

    city_name: str
    ue_slug: str
    cpcb_city_query: str
    camx_city_name: str
    center_lat: float
    center_lon: float
    city_bbox: BoundingBox
    upwind_margin_deg: float = 1.5
    ue_year: int = 2018
    ue_release: str = "v2026.3"
    cpcb_city_aliases: tuple[str, ...] = ()
    has_ue_archive: bool = True

    def matches_city_station(self, city_str: str | None) -> bool:
        c = str(city_str or "").strip().lower()
        return bool(c) and (
            (self.cpcb_city_query in c) or any(alias in c for alias in self.cpcb_city_aliases)
        )

    @property
    def upwind_bbox(self) -> BoundingBox:
        return self.city_bbox.expand(self.upwind_margin_deg)

    @property
    def ue_2018_url(self) -> str:
        return (
            "https://urbanemissions.info/wp-content/uploads/emissioninventories/"
            f"ueinfo_{self.ue_slug}_{self.ue_year}emi_{self.ue_release}.rar"
        )

    @property
    def ue_2030_url(self) -> str:
        return (
            "https://urbanemissions.info/wp-content/uploads/emissioninventories/"
            f"ueinfo_{self.ue_slug}_2030emi_{self.ue_release}.rar"
        )

    @property
    def processed_dir(self) -> Path:
        return ROOT_DIR / "data" / "processed" / self.ue_slug

    @property
    def artifacts_dir(self) -> Path:
        return ROOT_DIR / "artifacts" / self.ue_slug

    def raw_ue_dir(self, year: int) -> Path:
        return ROOT_DIR / "data" / "raw" / "urbanemissions" / self.ue_slug / str(year)


CITY_REGISTRY: dict[str, AirshedConfig] = {
    "hyderabad": AirshedConfig(
        city_name="Hyderabad",
        ue_slug="hyderabad",
        cpcb_city_query="hyderabad",
        camx_city_name="Hyderabad",
        center_lat=17.45,
        center_lon=78.45,
        city_bbox=BoundingBox(min_lon=78.15, min_lat=17.15, max_lon=78.75, max_lat=17.75),
    ),
    "bengaluru": AirshedConfig(
        city_name="Bengaluru",
        ue_slug="bengaluru",
        cpcb_city_query="bengaluru",
        camx_city_name="Bengaluru",
        center_lat=12.97,
        center_lon=77.59,
        city_bbox=BoundingBox(min_lon=77.25, min_lat=12.65, max_lon=77.95, max_lat=13.30),
    ),
    "chennai": AirshedConfig(
        city_name="Chennai",
        ue_slug="chennai",
        cpcb_city_query="chennai",
        camx_city_name="Chennai",
        center_lat=13.08,
        center_lon=80.27,
        city_bbox=BoundingBox(min_lon=79.95, min_lat=12.75, max_lon=80.55, max_lat=13.40),
    ),
    "pune": AirshedConfig(
        city_name="Pune",
        ue_slug="pune",
        cpcb_city_query="pune",
        camx_city_name="Pune-Pimpri-Chinchwad",
        center_lat=18.52,
        center_lon=73.85,
        city_bbox=BoundingBox(min_lon=73.55, min_lat=18.25, max_lon=74.15, max_lat=18.80),
    ),
    "mumbai": AirshedConfig(
        city_name="Mumbai",
        ue_slug="mumbai",
        cpcb_city_query="mumbai",
        camx_city_name="Mumbai",
        center_lat=19.07,
        center_lon=72.88,
        city_bbox=BoundingBox(min_lon=72.65, min_lat=18.80, max_lon=73.25, max_lat=19.40),
    ),
    "kolkata": AirshedConfig(
        city_name="Kolkata",
        ue_slug="kolkata",
        cpcb_city_query="kolkata",
        camx_city_name="Kolkata-Howarh",
        center_lat=22.57,
        center_lon=88.36,
        city_bbox=BoundingBox(min_lon=88.05, min_lat=22.25, max_lon=88.70, max_lat=22.90),
    ),
    "ahmedabad": AirshedConfig(
        city_name="Ahmedabad",
        ue_slug="ahmedabad",
        cpcb_city_query="ahmedabad",
        camx_city_name="Ahmedabad-Gandhi-Nagar",
        center_lat=23.02,
        center_lon=72.57,
        city_bbox=BoundingBox(min_lon=72.25, min_lat=22.70, max_lon=72.90, max_lat=23.35),
    ),
    "jaipur": AirshedConfig(
        city_name="Jaipur",
        ue_slug="jaipur",
        cpcb_city_query="jaipur",
        camx_city_name="Jaipur",
        center_lat=26.91,
        center_lon=75.79,
        city_bbox=BoundingBox(min_lon=75.45, min_lat=26.60, max_lon=76.15, max_lat=27.20),
    ),
    "lucknow": AirshedConfig(
        city_name="Lucknow",
        ue_slug="lucknow",
        cpcb_city_query="lucknow",
        camx_city_name="Lucknow",
        center_lat=26.85,
        center_lon=80.95,
        city_bbox=BoundingBox(min_lon=80.60, min_lat=26.55, max_lon=81.30, max_lat=27.15),
    ),
    "delhi": AirshedConfig(
        city_name="Delhi NCR",
        ue_slug="delhi",
        cpcb_city_query="delhi",
        cpcb_city_aliases=(
            "gurugram",
            "gurgaon",
            "faridabad",
            "noida",
            "greater noida",
            "ghaziabad",
            "bahadurgarh",
            "manesar",
        ),
        camx_city_name="Delhi-NCR",
        center_lat=28.6139,
        center_lon=77.2090,
        city_bbox=BoundingBox(min_lon=76.80, min_lat=28.25, max_lon=77.60, max_lat=28.95),
        upwind_margin_deg=2.0,
        has_ue_archive=False,
    ),
}

_CITY_KEY_ALIASES: dict[str, str] = {
    "delhi ncr": "delhi",
    "delhi_ncr": "delhi",
    "new delhi": "delhi",
    "ncr": "delhi",
}


def get_airshed_config(city: str | None = None) -> AirshedConfig:
    """Resolve AirshedConfig from explicit ``city`` or AIRSHED_CITY environment variable."""
    raw_key = (city or os.getenv("AIRSHED_CITY", "Hyderabad")).strip().lower()
    key = _CITY_KEY_ALIASES.get(raw_key, raw_key)
    if key in CITY_REGISTRY:
        return CITY_REGISTRY[key]
    for cfg in CITY_REGISTRY.values():
        if cfg.city_name.lower() == raw_key or cfg.ue_slug == raw_key:
            return cfg
    available = ", ".join(sorted(cfg.city_name for cfg in CITY_REGISTRY.values()))
    raise ValueError(f"Unknown airshed city '{raw_key}'. Configured cities: {available}")


def list_trained_cities() -> list[str]:
    """Return city names that have prebuilt processed priors and Stage 4 surrogates."""
    trained = []
    for cfg in CITY_REGISTRY.values():
        if (cfg.processed_dir / "airshed_grid.parquet").exists() and (
            cfg.processed_dir / "stage2_decomposed.parquet"
        ).exists():
            trained.append(cfg.city_name)
    return trained
