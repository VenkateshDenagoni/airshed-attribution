"""Build unified 0.01 deg airshed priors, point sources, and fire tables."""

from __future__ import annotations

import ast
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.config import ROOT_DIR, AirshedConfig, get_airshed_config
from ml.ingestion.spatial_index import AirshedSpatialIndex, bbox_mask

logger = logging.getLogger(__name__)

RAW_DIR = ROOT_DIR / "data" / "raw"

TONS_PER_YEAR_TO_UG_PER_S = 1e12 / (365.0 * 86_400.0)
SECTORS: tuple[str, ...] = (
    "airport",
    "bricks",
    "const",
    "cook",
    "dgset",
    "dust",
    "heat",
    "indheavy",
    "indlight",
    "light",
    "road",
    "waste",
)
UE_SPECIES = ("FPRM", "CPRM", "PEC", "POA", "NO", "NO2", "CO", "SO2", "NMVOC")


def _parse_centroid(val: object) -> tuple[float, float]:
    if isinstance(val, dict):
        return float(val["longitude"]), float(val["latitude"])
    text = str(val).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = ast.literal_eval(text)
    return float(parsed["longitude"]), float(parsed["latitude"])


def _read_sector_csvs(base_dir: Path, slug: str, file_year: int, sectors: Sequence[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for sector in sectors:
        csv_path = base_dir / f"{slug}_gridemi_{file_year}_{sector}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing UrbanEmissions sector CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        df["sector"] = sector
        df["grid_id"] = (
            df["ix"].astype(int).map(lambda v: f"{v:02d}")
            + "_"
            + df["iy"].astype(int).map(lambda v: f"{v:02d}")
        )
        for col in UE_SPECIES:
            df[col] = pd.to_numeric(df[col], errors="raise").astype(np.float64)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_urbanemissions_grid(
    year: int = 2026,
    ue_dir: Path | None = None,
    sectors: Sequence[str] = SECTORS,
    city: str | None = None,
) -> pd.DataFrame:
    """Load UrbanEmissions 0.01 deg CSVs, interpolating 2018->2030 when target year > 2018."""
    cfg = get_airshed_config(city)

    if ue_dir is None and not cfg.has_ue_archive:
        from ml.ingestion.build_delhi_grid import build_delhi_ncr_grid

        combined = build_delhi_ncr_grid(year=year)
        if combined.isna().any().any():
            raise ValueError("NaN values detected in generated Delhi NCR prior grid.")
        return combined

    if ue_dir is not None:
        # Direct folder passed (e.g., unit test specifying 2018 folder)
        file_year = 2018 if (ue_dir / f"{cfg.ue_slug}_gridemi_2018_{sectors[0]}.csv").exists() else year
        combined = _read_sector_csvs(ue_dir, cfg.ue_slug, file_year, sectors)
        combined["year"] = file_year
    else:
        dir_2018 = cfg.raw_ue_dir(2018)
        dir_2030 = cfg.raw_ue_dir(2030)
        df_2018 = _read_sector_csvs(dir_2018, cfg.ue_slug, 2018, sectors)
        if year > 2018 and dir_2030.exists() and (dir_2030 / f"{cfg.ue_slug}_gridemi_2030_{sectors[0]}.csv").exists():
            df_2030 = _read_sector_csvs(dir_2030, cfg.ue_slug, 2030, sectors)
            df_2018 = df_2018.sort_values(["sector", "iy", "ix"]).reset_index(drop=True)
            df_2030 = df_2030.sort_values(["sector", "iy", "ix"]).reset_index(drop=True)
            w = float(np.clip((year - 2018) / (2030 - 2018), 0.0, 1.0))
            combined = df_2018.copy()
            for col in UE_SPECIES:
                combined[col] = (1.0 - w) * df_2018[col] + w * df_2030[col]
            combined["year"] = year
            logger.info("Interpolated %s priors 2018->2030 to %d (w=%.2f)", cfg.city_name, year, w)
        else:
            combined = df_2018
            combined["year"] = 2018

    combined["pm2_5_tpy"] = combined["FPRM"] + combined["PEC"] + combined["POA"]
    combined["pm10_tpy"] = combined["pm2_5_tpy"] + combined["CPRM"]
    combined["pm2_5_ug_s"] = combined["pm2_5_tpy"] * TONS_PER_YEAR_TO_UG_PER_S
    combined["no2_ug_s"] = combined["NO2"] * TONS_PER_YEAR_TO_UG_PER_S
    combined["so2_ug_s"] = combined["SO2"] * TONS_PER_YEAR_TO_UG_PER_S
    combined["co_ug_s"] = combined["CO"] * TONS_PER_YEAR_TO_UG_PER_S

    if combined.isna().any().any():
        bad_cols = combined.columns[combined.isna().any()].tolist()
        raise ValueError(f"NaN values detected in UrbanEmissions prior grid columns: {bad_cols}")

    ordered_cols = [
        "grid_id",
        "ix",
        "iy",
        "midlong",
        "midlat",
        "sector",
        "year",
        *UE_SPECIES,
        "pm2_5_tpy",
        "pm10_tpy",
        "pm2_5_ug_s",
        "no2_ug_s",
        "so2_ug_s",
        "co_ug_s",
    ]
    return combined[ordered_cols].sort_values(["sector", "iy", "ix"]).reset_index(drop=True)


def load_climate_trace_sources(
    csv_path: Path | None = None,
    preferred_year: int = 2025,
    city: str | None = None,
    clip_to_city_ring: bool = True,
) -> pd.DataFrame:
    """Parse Climate TRACE India PM2.5 sources, optionally clipped to configured upwind ring."""
    cfg = get_airshed_config(city)
    path = csv_path or (RAW_DIR / "climate_trace" / "ind_pm2_5_source.csv")
    df = pd.read_csv(path)
    coords = df["centroid"].map(_parse_centroid)
    df["longitude"] = [c[0] for c in coords]
    df["latitude"] = [c[1] for c in coords]
    if clip_to_city_ring:
        df = df[bbox_mask(cfg.upwind_bbox, df)].copy()

    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    has_preferred = df[df["year"] == preferred_year]
    if not has_preferred.empty:
        df = df.sort_values(["id", "year"]).drop_duplicates(subset=["id", "subsector"], keep="last")
        pref_keys = set(zip(has_preferred["id"], has_preferred["subsector"]))
        mask_keep = (df["year"] == preferred_year) | (
            ~pd.Series(list(zip(df["id"], df["subsector"])), index=df.index).isin(pref_keys)
        )
        df = pd.concat([has_preferred, df[mask_keep & (df["year"] != preferred_year)]], ignore_index=True)

    df["emissions_tpy"] = pd.to_numeric(df["emissionsQuantity"], errors="coerce").fillna(0.0)
    df["emissions_ug_s"] = df["emissions_tpy"] * TONS_PER_YEAR_TO_UG_PER_S
    df["in_city_grid"] = bbox_mask(cfg.city_bbox, df)
    keep_cols = [
        "id",
        "name",
        "sector",
        "subsector",
        "sourceType",
        "assetType",
        "longitude",
        "latitude",
        "in_city_grid",
        "emissions_tpy",
        "emissions_ug_s",
        "year",
    ]
    return df[keep_cols].sort_values("emissions_tpy", ascending=False).reset_index(drop=True)


def load_firms_fires(
    firms_dir: Path | None = None,
    city: str | None = None,
    clip_to_city_ring: bool = True,
) -> pd.DataFrame:
    """Load downloaded NASA FIRMS CSVs clipped to configured upwind ring (or full India)."""
    cfg = get_airshed_config(city)
    base_dir = firms_dir or (RAW_DIR / "firms_sat")
    csv_files = sorted(base_dir.glob("*.csv"))
    if not csv_files:
        return pd.DataFrame(columns=["latitude", "longitude", "acq_date", "acq_time", "frp", "confidence", "satellite"])

    parts: list[pd.DataFrame] = []
    for path in csv_files:
        df = pd.read_csv(path)
        if df.empty or "latitude" not in df.columns or "longitude" not in df.columns:
            continue
        df["source_file"] = path.name
        if clip_to_city_ring:
            df = df[bbox_mask(cfg.upwind_bbox, df)].copy()
        if not df.empty:
            parts.append(df)

    if not parts:
        return pd.DataFrame(columns=["latitude", "longitude", "acq_date", "acq_time", "frp", "confidence", "satellite", "source_file"])

    combined = pd.concat(parts, ignore_index=True)
    combined["frp"] = pd.to_numeric(combined["frp"], errors="coerce").fillna(0.0)
    if "confidence" in combined.columns:
        combined["confidence"] = combined["confidence"].astype(str)
    if "acq_time" in combined.columns:
        combined["acq_time"] = combined["acq_time"].astype(str).str.zfill(4)
    if "satellite" in combined.columns:
        combined["satellite"] = combined["satellite"].astype(str)
    if "version" in combined.columns:
        combined["version"] = combined["version"].astype(str)
    return combined.reset_index(drop=True)


def plot_prior_heatmap(grid_df: pd.DataFrame, out_path: Path, cfg: AirshedConfig | None = None) -> Path:
    """Save a 1 km emission heatmap over the configured airshed."""
    city_label = cfg.city_name if cfg else get_airshed_config().city_name
    total = grid_df.groupby(["iy", "ix", "midlat", "midlong"], as_index=False)["pm2_5_tpy"].sum()
    pivot = total.pivot(index="midlat", columns="midlong", values="pm2_5_tpy")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    im0 = axes[0].imshow(
        np.log1p(pivot.to_numpy()),
        origin="lower",
        extent=[pivot.columns.min(), pivot.columns.max(), pivot.index.min(), pivot.index.max()],
        cmap="inferno",
        aspect="auto",
    )
    axes[0].set_title(f"{city_label} 0.01 deg Prior PM2.5 (log1p tpy)")
    axes[0].set_xlabel("Longitude (EPSG:4326)")
    axes[0].set_ylabel("Latitude (EPSG:4326)")
    fig.colorbar(im0, ax=axes[0], label="log(1 + t/yr)")

    sector_totals = grid_df.groupby("sector")["pm2_5_tpy"].sum().sort_values(ascending=True)
    axes[1].barh(sector_totals.index, sector_totals.values, color="#2b6cb0")
    axes[1].set_title("Annual PM2.5 Prior by Sector (tons/year)")
    axes[1].set_xlabel("PM2.5 = FPRM + PEC + POA (t/yr)")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_all_priors(year: int = 2026, city: str | None = None) -> dict[str, Path]:
    """Run Week 1 prior ingestion into per-city processed directory."""
    cfg = get_airshed_config(city)
    out_dir = cfg.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    grid_df = load_urbanemissions_grid(year=year, city=cfg.city_name)
    grid_out = out_dir / "airshed_grid.parquet"
    grid_df.to_parquet(grid_out, index=False)

    idx = AirshedSpatialIndex(grid_df, ref_lat=cfg.center_lat, ref_lon=cfg.center_lon)
    sample = idx.nearest_cell(cfg.center_lat, cfg.center_lon)
    logger.info("Sample %s center snap -> %s", cfg.city_name, sample)

    ct_df = load_climate_trace_sources(city=cfg.city_name)
    ct_out = out_dir / "point_sources.parquet"
    ct_df.to_parquet(ct_out, index=False)

    firms_df = load_firms_fires(city=cfg.city_name)
    firms_out = out_dir / "firms_fires.parquet"
    firms_df.to_parquet(firms_out, index=False)

    plot_out = plot_prior_heatmap(grid_df, out_dir / f"{cfg.ue_slug}_prior_pm25.png", cfg=cfg)
    return {
        "airshed_grid": grid_out,
        "point_sources": ct_out,
        "firms_fires": firms_out,
        "heatmap": plot_out,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--city", default=None)
    parser.add_argument("--year", type=int, default=2026)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    outputs = build_all_priors(year=args.year, city=args.city)
    grid = pd.read_parquet(outputs["airshed_grid"])
    pts = pd.read_parquet(outputs["point_sources"])
    fires = pd.read_parquet(outputs["firms_fires"])
    print(f"airshed_grid.parquet: {len(grid):,} rows, NaNs={int(grid.isna().sum().sum())}, PM2.5={grid['pm2_5_tpy'].sum():.2f} tpy")
    print(f"point_sources.parquet: {len(pts):,} rows (point-source={int((pts['sourceType']=='point-source').sum())})")
    print(f"firms_fires.parquet: {len(fires):,} active fire detections in upwind ring")
