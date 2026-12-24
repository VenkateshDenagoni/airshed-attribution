"""Spatial indexing and EPSG:4326 bounding-box utilities for configured airsheds."""

from __future__ import annotations

import math
from collections.abc import Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import Point, box

from ml.config import BoundingBox, get_airshed_config

METERS_PER_DEG_LAT = 111_320.0
_DEFAULT_CFG = get_airshed_config()
HYDERABAD_CENTER_LAT = _DEFAULT_CFG.center_lat
HYDERABAD_CENTER_LON = _DEFAULT_CFG.center_lon
CITY_BBOX = _DEFAULT_CFG.city_bbox
UPWIND_BUFFER_BBOX = _DEFAULT_CFG.upwind_bbox


def bbox_contains(bbox: BoundingBox, lon: float, lat: float) -> bool:
    return bbox.min_lon <= lon <= bbox.max_lon and bbox.min_lat <= lat <= bbox.max_lat


def bbox_mask(
    bbox: BoundingBox,
    df: pd.DataFrame,
    lon_col: str = "longitude",
    lat_col: str = "latitude",
) -> pd.Series:
    return df[lon_col].between(bbox.min_lon, bbox.max_lon) & df[lat_col].between(bbox.min_lat, bbox.max_lat)


def bbox_to_geometry(bbox: BoundingBox):
    return box(bbox.min_lon, bbox.min_lat, bbox.max_lon, bbox.max_lat)


def latlon_to_local_km(
    lat: np.ndarray | float,
    lon: np.ndarray | float,
    ref_lat: float = _DEFAULT_CFG.center_lat,
    ref_lon: float = _DEFAULT_CFG.center_lon,
) -> tuple[np.ndarray, np.ndarray]:
    """Project EPSG:4326 coordinates to local East-North kilometers using a tangent plane."""
    cos_lat = math.cos(math.radians(ref_lat))
    dx_km = (np.asarray(lon, dtype=np.float64) - ref_lon) * (METERS_PER_DEG_LAT * cos_lat / 1000.0)
    dy_km = (np.asarray(lat, dtype=np.float64) - ref_lat) * (METERS_PER_DEG_LAT / 1000.0)
    return dx_km, dy_km


def clip_points_to_bbox(
    df: pd.DataFrame,
    bbox: BoundingBox = UPWIND_BUFFER_BBOX,
    lon_col: str = "longitude",
    lat_col: str = "latitude",
) -> gpd.GeoDataFrame:
    """Convert tabular lat/lon data to an EPSG:4326 GeoDataFrame clipped to ``bbox``."""
    subset = df[bbox_mask(bbox, df, lon_col=lon_col, lat_col=lat_col)].copy()
    geometry = [Point(xy) for xy in zip(subset[lon_col], subset[lat_col])]
    gdf = gpd.GeoDataFrame(subset, geometry=geometry, crs="EPSG:4326")
    return gdf.clip(bbox_to_geometry(bbox)).reset_index(drop=True)


class AirshedSpatialIndex:
    """KD-Tree spatial index over unique 0.01 deg airshed cells in local metric km."""

    def __init__(
        self,
        grid_cells: pd.DataFrame,
        ref_lat: float | None = None,
        ref_lon: float | None = None,
    ) -> None:
        unique_cells = (
            grid_cells[["grid_id", "ix", "iy", "midlong", "midlat"]]
            .drop_duplicates(subset=["grid_id"])
            .sort_values(["iy", "ix"])
            .reset_index(drop=True)
        )
        self.cells = unique_cells
        self.ref_lat = float(unique_cells["midlat"].mean()) if ref_lat is None else ref_lat
        self.ref_lon = float(unique_cells["midlong"].mean()) if ref_lon is None else ref_lon
        dx, dy = latlon_to_local_km(
            unique_cells["midlat"].to_numpy(),
            unique_cells["midlong"].to_numpy(),
            ref_lat=self.ref_lat,
            ref_lon=self.ref_lon,
        )
        self.coords_km = np.column_stack([dx, dy])
        self.tree = cKDTree(self.coords_km)

    def nearest_cell(self, lat: float, lon: float) -> dict[str, float | int | str]:
        """Return metadata and distance (km) for the grid cell nearest to (lat, lon)."""
        dx, dy = latlon_to_local_km(lat, lon, ref_lat=self.ref_lat, ref_lon=self.ref_lon)
        dist_km, idx = self.tree.query([float(dx), float(dy)], k=1)
        row = self.cells.iloc[int(idx)]
        return {
            "grid_id": str(row["grid_id"]),
            "ix": int(row["ix"]),
            "iy": int(row["iy"]),
            "midlong": float(row["midlong"]),
            "midlat": float(row["midlat"]),
            "distance_km": float(dist_km),
        }

    def cells_within_radius(self, lat: float, lon: float, radius_km: float) -> pd.DataFrame:
        """Return all grid cells within ``radius_km`` of (lat, lon)."""
        dx, dy = latlon_to_local_km(lat, lon, ref_lat=self.ref_lat, ref_lon=self.ref_lon)
        indices = self.tree.query_ball_point([float(dx), float(dy)], r=radius_km)
        if not indices:
            return self.cells.iloc[0:0].copy()
        subset = self.cells.iloc[indices].copy()
        pts = self.coords_km[indices]
        subset["distance_km"] = np.hypot(pts[:, 0] - float(dx), pts[:, 1] - float(dy))
        return subset.sort_values("distance_km").reset_index(drop=True)

    def map_points(self, lats: Iterable[float], lons: Iterable[float]) -> pd.DataFrame:
        """Vectorized mapping from arbitrary points to nearest grid cell IDs."""
        lat_arr = np.asarray(list(lats), dtype=np.float64)
        lon_arr = np.asarray(list(lons), dtype=np.float64)
        dx, dy = latlon_to_local_km(lat_arr, lon_arr, ref_lat=self.ref_lat, ref_lon=self.ref_lon)
        dists, indices = self.tree.query(np.column_stack([dx, dy]), k=1)
        matched = self.cells.iloc[indices].reset_index(drop=True)
        matched["distance_km"] = dists
        return matched

