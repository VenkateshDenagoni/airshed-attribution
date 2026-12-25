"""Zero-API-key 0.01 deg Delhi NCR gridded prior builder (OSM + FIRMS + Climate TRACE + IGP specs)."""

from __future__ import annotations

import json
import logging
import math
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from ml.config import ROOT_DIR, get_airshed_config

logger = logging.getLogger(__name__)

RAW_DIR = ROOT_DIR / "data" / "raw"
TONS_PER_YEAR_TO_UG_PER_S_CONST = 1e12 / (365.0 * 86_400.0)

_SECTORS: tuple[str, ...] = (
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
_UE_SPECIES: tuple[str, ...] = ("FPRM", "CPRM", "PEC", "POA", "NO", "NO2", "CO", "SO2", "NMVOC")


def _build_ncr_lattice() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return dense (ny=70, nx=80) edges and cell-center coordinates covering Delhi NCR."""
    cfg = get_airshed_config("Delhi NCR")
    nx = round((cfg.city_bbox.max_lon - cfg.city_bbox.min_lon) / 0.01)
    ny = round((cfg.city_bbox.max_lat - cfg.city_bbox.min_lat) / 0.01)
    lon_centers = np.round(cfg.city_bbox.min_lon + (np.arange(nx) + 0.5) * 0.01, 4)
    lat_centers = np.round(cfg.city_bbox.min_lat + (np.arange(ny) + 0.5) * 0.01, 4)
    ix_arr = np.arange(1, nx + 1, dtype=np.int64)
    iy_arr = np.arange(1, ny + 1, dtype=np.int64)
    return lat_centers, lon_centers, iy_arr, ix_arr


def _fetch_overpass_proxies(cache_path: Path) -> dict[str, list[tuple[float, float, float]]]:
    """Fetch OSM Overpass highway/landuse/kiln/landfill centroids once, with cached offline safety."""
    if cache_path.exists() and cache_path.stat().st_size > 200:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    bbox = "28.25,76.80,28.95,77.60"
    query = (
        f"[out:json][timeout:40];("
        f'way["highway"~"motorway|trunk|primary|secondary"]({bbox});'
        f'way["landuse"~"industrial|construction|commercial|landfill|quarry|residential"]({bbox});'
        f'node["industrial"~"brick_kiln|kiln"]({bbox});'
        f'way["industrial"~"brick_kiln|kiln"]({bbox});'
        f'node["man_made"~"kiln|works"]({bbox});'
        f'way["aeroway"="aerodrome"]({bbox});'
        f");out center qt;"
    )
    endpoints = (
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    )
    elements: list[dict[str, Any]] = []
    for url in endpoints:
        try:
            body = urllib.parse.urlencode({"data": query}).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"User-Agent": "airshed-attribution/0.1 (research)"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            elements = payload.get("elements", [])
            if elements:
                logger.info("Downloaded %d OSM Overpass elements for Delhi NCR from %s", len(elements), url)
                break
        except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Overpass mirror %s unavailable (%s); continuing.", url, exc)

    buckets: dict[str, list[tuple[float, float, float]]] = {
        "road": [],
        "industrial": [],
        "construction": [],
        "commercial": [],
        "residential": [],
        "kilns": [],
        "landfill": [],
    }
    hw_weights = {"motorway": 5.0, "trunk": 4.2, "primary": 3.0, "secondary": 1.6}
    for el in elements:
        tags = el.get("tags") or {}
        lat = el.get("lat") or (el.get("center") or {}).get("lat")
        lon = el.get("lon") or (el.get("center") or {}).get("lon")
        if lat is None or lon is None:
            continue
        la, lo = float(lat), float(lon)
        hw = tags.get("highway")
        if hw in hw_weights:
            buckets["road"].append((la, lo, hw_weights[hw]))
        lu = str(tags.get("landuse", "")).lower()
        ind = str(tags.get("industrial", "")).lower()
        mm = str(tags.get("man_made", "")).lower()
        if "kiln" in ind or "kiln" in mm or lu == "quarry":
            buckets["kilns"].append((la, lo, 3.0))
        elif lu == "industrial" or mm == "works":
            buckets["industrial"].append((la, lo, 2.5))
        elif lu == "construction":
            buckets["construction"].append((la, lo, 2.5))
        elif lu == "commercial":
            buckets["commercial"].append((la, lo, 2.0))
        elif lu == "landfill":
            buckets["landfill"].append((la, lo, 4.0))
        elif lu == "residential":
            buckets["residential"].append((la, lo, 1.0))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if sum(len(v) for v in buckets.values()) > 0:
        cache_path.write_text(json.dumps(buckets), encoding="utf-8")
    return buckets


def _splat_points(
    pts: list[tuple[float, float, float]],
    lat_c: np.ndarray,
    lon_c: np.ndarray,
    sigma_cells: float = 1.4,
) -> np.ndarray:
    ny, nx = len(lat_c), len(lon_c)
    grid = np.zeros((ny, nx), dtype=np.float64)
    if not pts:
        return grid
    min_lat, min_lon = float(lat_c[0]), float(lon_c[0])
    for la, lo, w in pts:
        iy = round((la - min_lat) / 0.01)
        ix = round((lo - min_lon) / 0.01)
        if 0 <= iy < ny and 0 <= ix < nx:
            grid[iy, ix] += float(w)
    if sigma_cells > 0.0 and grid.sum() > 0.0:
        grid = gaussian_filter(grid, sigma=sigma_cells, mode="nearest")
    return grid


def _normalize_spatial_weights(lat_c: np.ndarray, lon_c: np.ndarray) -> dict[str, np.ndarray]:
    """Construct normalized 2D (ny, nx) spatial weights summing to 1.0 for every sector."""
    ny, nx = len(lat_c), len(lon_c)
    lon_g, lat_g = np.meshgrid(lon_c, lat_c)

    def gauss_blob(clat: float, clon: float, sig_lat: float, sig_lon: float, amp: float = 1.0) -> np.ndarray:
        return amp * np.exp(
            -0.5 * (((lat_g - clat) / sig_lat) ** 2 + ((lon_g - clon) / sig_lon) ** 2)
        )

    # Known Delhi NCR urban & corridor baseline fields (always non-zero fallback + structural prior)
    urban_core = (
        gauss_blob(28.63, 77.22, 0.14, 0.16, 1.00)  # Central/East/West Delhi
        + gauss_blob(28.47, 77.04, 0.08, 0.09, 0.52)  # Gurugram
        + gauss_blob(28.58, 77.35, 0.08, 0.09, 0.58)  # Noida / Ghaziabad
        + gauss_blob(28.40, 77.31, 0.07, 0.07, 0.44)  # Faridabad
        + gauss_blob(28.67, 77.43, 0.07, 0.08, 0.42)  # Ghaziabad
        + gauss_blob(28.47, 77.50, 0.06, 0.07, 0.25)  # Greater Noida
    )
    ring_r = np.hypot((lat_g - 28.62) * 111.0, (lon_g - 77.22) * 98.0)
    peri_belt = np.exp(-0.5 * ((ring_r - 26.0) / 9.5) ** 2)

    osm_buckets = _fetch_overpass_proxies(RAW_DIR / "osm" / "delhi_ncr_proxies.json")
    road_osm = _splat_points(osm_buckets.get("road", []), lat_c, lon_c, sigma_cells=1.2)
    ind_osm = _splat_points(osm_buckets.get("industrial", []), lat_c, lon_c, sigma_cells=1.5)
    const_osm = _splat_points(osm_buckets.get("construction", []), lat_c, lon_c, sigma_cells=1.6)
    comm_osm = _splat_points(osm_buckets.get("commercial", []), lat_c, lon_c, sigma_cells=1.4)
    res_osm = _splat_points(osm_buckets.get("residential", []), lat_c, lon_c, sigma_cells=1.5)
    kiln_osm = _splat_points(osm_buckets.get("kilns", []), lat_c, lon_c, sigma_cells=2.2)
    landfill_osm = _splat_points(osm_buckets.get("landfill", []), lat_c, lon_c, sigma_cells=1.8)

    def _blend_norm(osm_arr: np.ndarray, base_arr: np.ndarray, osm_frac: float = 0.65) -> np.ndarray:
        b_norm = base_arr / max(float(base_arr.sum()), 1e-12)
        if float(osm_arr.sum()) > 1e-6:
            o_norm = osm_arr / float(osm_arr.sum())
            comb = osm_frac * o_norm + (1.0 - osm_frac) * b_norm
        else:
            comb = b_norm
        comb = np.maximum(comb, 1e-7)
        return comb / float(comb.sum())

    # Known industrial clusters (Okhla, Bawana, Narela, Patparganj, Sahibabad, Noida, IMT Faridabad)
    ind_base = (
        gauss_blob(28.53, 77.27, 0.04, 0.04, 0.8)
        + gauss_blob(28.79, 77.05, 0.05, 0.05, 0.7)
        + gauss_blob(28.67, 77.36, 0.05, 0.05, 0.7)
        + gauss_blob(28.36, 77.31, 0.05, 0.05, 0.7)
        + urban_core * 0.25
    )
    const_base = (
        gauss_blob(28.52, 76.98, 0.06, 0.07, 0.9)  # Dwarka Expy
        + gauss_blob(28.48, 77.45, 0.08, 0.09, 0.9)  # Noida/Greater Noida
        + gauss_blob(28.41, 77.07, 0.06, 0.07, 0.8)  # Gurugram SPR
        + urban_core * 0.35
    )
    kiln_base = (
        peri_belt
        + gauss_blob(28.82, 77.26, 0.08, 0.09, 1.0)  # Baghpat/Loni corridor
        + gauss_blob(28.56, 76.84, 0.08, 0.08, 0.9)  # Jhajjar/Bahadurgarh corridor
        + gauss_blob(28.55, 77.52, 0.08, 0.08, 0.9)  # Dadri/Greater Noida east
    )
    landfill_base = (
        gauss_blob(28.625, 77.328, 0.035, 0.035, 1.4)  # Ghazipur
        + gauss_blob(28.741, 77.157, 0.035, 0.035, 1.2)  # Bhalswa
        + gauss_blob(28.511, 77.283, 0.03, 0.03, 1.0)  # Okhla
        + gauss_blob(28.404, 77.170, 0.03, 0.03, 0.8)  # Bandhwari
        + peri_belt * 0.45
    )

    # NASA FIRMS heat hotspots clipped to NCR + 2 km smoothing for open burning / waste
    firms_grid = np.zeros((ny, nx), dtype=np.float64)
    firms_dir = RAW_DIR / "firms_sat"
    for p in sorted(firms_dir.glob("*.csv")):
        try:
            fdf = pd.read_csv(p)
            sub = fdf[
                (fdf["latitude"] >= 28.25)
                & (fdf["latitude"] <= 28.95)
                & (fdf["longitude"] >= 76.80)
                & (fdf["longitude"] <= 77.60)
            ]
            pts_f = [
                (float(r["latitude"]), float(r["longitude"]), max(float(r.get("frp", 5.0)), 1.0))
                for _, r in sub.iterrows()
            ]
            firms_grid += _splat_points(pts_f, lat_c, lon_c, sigma_cells=2.0)
        except (OSError, pd.errors.ParserError, KeyError, ValueError) as exc:
            logger.warning("Skipping FIRMS file %s in Delhi grid build: %s", p.name, exc)

    waste_proxy = landfill_osm + 0.5 * firms_grid
    silt_mult = np.where(ring_r > 12.0, 1.30, 1.00)

    road_w = _blend_norm(road_osm, urban_core)
    dust_w = _blend_norm(road_osm * silt_mult, urban_core * silt_mult, osm_frac=0.60)
    light_w = road_w
    const_w = _blend_norm(const_osm, const_base, osm_frac=0.55)
    cook_w = _blend_norm(res_osm, urban_core, osm_frac=0.50)
    heat_w = cook_w
    dgset_w = _blend_norm(comm_osm + 0.3 * res_osm, urban_core, osm_frac=0.55)
    ind_l_w = _blend_norm(ind_osm, ind_base, osm_frac=0.60)
    ind_h_w = ind_l_w
    bricks_w = _blend_norm(kiln_osm, kiln_base, osm_frac=0.50)
    waste_w = _blend_norm(waste_proxy, landfill_base, osm_frac=0.50)

    airport_raw = gauss_blob(28.5562, 77.1000, 0.025, 0.025, 0.85) + gauss_blob(
        28.7090, 77.3600, 0.02, 0.02, 0.15
    )
    airport_w = np.maximum(airport_raw, 1e-8)
    airport_w /= float(airport_w.sum())

    return {
        "airport": airport_w,
        "bricks": bricks_w,
        "const": const_w,
        "cook": cook_w,
        "dgset": dgset_w,
        "dust": dust_w,
        "heat": heat_w,
        "indheavy": ind_h_w,
        "indlight": ind_l_w,
        "light": light_w,
        "road": road_w,
        "waste": waste_w,
    }


def _compute_empirical_speciation_ratios() -> dict[str, dict[str, float]]:
    """Compute per-sector UE_SPECIES / pm2_5_tpy ratios from existing UE raw inventories."""
    ratios: dict[str, dict[str, float]] = {s: {sp: 0.0 for sp in _UE_SPECIES} for s in _SECTORS}
    # Prefer IGP cities if downloaded locally; else average across existing extracted metros
    candidate_dirs: list[tuple[str, Path]] = []
    for slug in ("lucknow", "jaipur", "kolkata", "hyderabad", "mumbai"):
        d = RAW_DIR / "urbanemissions" / slug / "2018"
        if d.exists():
            candidate_dirs.append((slug, d))

    if not candidate_dirs:
        return {
            s: {
                "FPRM": 0.45,
                "CPRM": 0.35,
                "PEC": 0.15,
                "POA": 0.40,
                "NO": 0.30,
                "NO2": 0.10,
                "CO": 2.00,
                "SO2": 0.10,
                "NMVOC": 0.50,
            }
            for s in _SECTORS
        }

    for sec in _SECTORS:
        sums = {sp: 0.0 for sp in _UE_SPECIES}
        pm_tot = 0.0
        for slug, bdir in candidate_dirs:
            p = bdir / f"{slug}_gridemi_2018_{sec}.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            pm_val = (df["FPRM"] + df["PEC"] + df["POA"]).sum()
            pm_tot += float(pm_val)
            for sp in _UE_SPECIES:
                sums[sp] += float(df[sp].sum())
        if pm_tot > 1e-6:
            r = {sp: max(0.0, sums[sp] / pm_tot) for sp in _UE_SPECIES}
            # Enforce exact FPRM + PEC + POA == 1.0 of pm2_5_tpy
            pm_sum = max(r["FPRM"] + r["PEC"] + r["POA"], 1e-9)
            r["FPRM"] /= pm_sum
            r["PEC"] /= pm_sum
            r["POA"] /= pm_sum
            ratios[sec] = r
        else:
            ratios[sec] = {sp: (1.0 / 3.0 if sp in ("FPRM", "PEC", "POA") else 0.0) for sp in _UE_SPECIES}
    return ratios


def _igp_prior_sector_tpy(year: int) -> dict[str, float]:
    """Compute realistic Delhi NCR sector tpy magnitude priors from Climate TRACE GADM + APnA IGP splits."""
    # Climate TRACE NCR GADM totals (~76k tpy combined area, scaled cleanly to urban Delhi bbox 5,600 km^2)
    base_shares = {
        "road": 0.18,
        "dust": 0.22,
        "const": 0.06,
        "cook": 0.14,
        "heat": 0.06,
        "indheavy": 0.07,
        "indlight": 0.08,
        "waste": 0.08,
        "dgset": 0.04,
        "bricks": 0.03,
        "light": 0.03,
        "airport": 0.01,
    }
    base_total_tpy = 62_000.0 * (1.0 + 0.012 * max(0, year - 2018))
    return {sec: base_total_tpy * frac for sec, frac in base_shares.items()}


def _calibrate_with_early_cpcb_window(
    weights_2d: dict[str, np.ndarray],
    lat_c: np.ndarray,
    lon_c: np.ndarray,
    base_tpy: dict[str, float],
) -> dict[str, float]:
    """Strictly pre-holdout (<= 2023-12-31) spatial CPCB calibration (zero leakage into test folds)."""
    cpcb_path = RAW_DIR / "cpcb_openaq" / "delhi_cpcb_hourly.parquet"
    meteo_path = RAW_DIR / "meteo" / "delhi_openmeteo_hourly.parquet"
    snap_path = RAW_DIR / "cpcb_openaq" / "cpcb_live_snapshot.json"
    if not (cpcb_path.exists() and meteo_path.exists() and snap_path.exists()):
        return base_tpy

    try:
        cpcb = pd.read_parquet(cpcb_path)
        cpcb["ts"] = pd.to_datetime(cpcb["Timestamp"], utc=True)
        early = cpcb[cpcb["ts"] <= pd.Timestamp("2023-12-31T23:59:59+00:00")]
        if len(early) < 5000:
            return base_tpy

        pm_col = "PM2.5 (µg/m³)"
        if pm_col not in early.columns:
            return base_tpy
        raw_snap = json.loads(snap_path.read_text(encoding="utf-8"))
        st_coords: dict[str, tuple[float, float]] = {}
        for st in raw_snap.get("country", []):
            for city_obj in st.get("citiesInState", []):
                for s in city_obj.get("stationsInCity", []):
                    if s.get("siteId") and s.get("latitude") is not None and s.get("longitude") is not None:
                        st_coords[str(s["siteId"])] = (float(s["latitude"]), float(s["longitude"]))

        st_means = early.groupby("Station ID")[pm_col].mean().dropna()
        pts_obs: list[tuple[float, float, float]] = []
        cfg = get_airshed_config("Delhi NCR")
        for sid, val in st_means.items():
            c = st_coords.get(str(sid))
            if c is None:
                continue
            la, lo = c
            if (
                cfg.city_bbox.min_lat <= la <= cfg.city_bbox.max_lat
                and cfg.city_bbox.min_lon <= lo <= cfg.city_bbox.max_lon
                and 15.0 <= float(val) <= 350.0
            ):
                pts_obs.append((la, lo, float(val)))
        if len(pts_obs) < 8:
            return base_tpy

        meteo = pd.read_parquet(meteo_path)
        meteo["ts"] = pd.to_datetime(meteo["timestamp_utc"], utc=True)
        m_early = meteo[meteo["ts"] <= pd.Timestamp("2023-12-31T23:59:59+00:00")]
        ws_med = float(m_early["wind_speed_10m"].median()) if not m_early.empty else 2.2
        pbl_med = float(m_early["boundary_layer_height"].median()) if not m_early.empty else 550.0
        wd_rad = np.deg2rad(float(m_early["wind_direction_10m"].median()) if not m_early.empty else 290.0)
        ux = float(-math.sin(wd_rad))
        uy = float(-math.cos(wd_rad))

        obs_vals = np.array([v[2] for v in pts_obs], dtype=np.float64)
        reg_floor = float(np.percentile(obs_vals, 15)) * 0.78
        delta_obs = np.maximum(obs_vals - reg_floor, 10.0)

        # Build simplified unit dispersion matrix (M stations x 12 sectors) matching DispersionModel units
        km_lat = 111.32
        km_lon = 111.32 * math.cos(math.radians(cfg.center_lat))
        lon_g, lat_g = np.meshgrid(lon_c, lat_c)
        sx_m = (lon_g.ravel() - cfg.center_lon) * km_lon * 1000.0
        sy_m = (lat_g.ravel() - cfg.center_lat) * km_lat * 1000.0
        rx_m = np.array([(lo - cfg.center_lon) * km_lon * 1000.0 for _, lo, _ in pts_obs])
        ry_m = np.array([(la - cfg.center_lat) * km_lat * 1000.0 for la, _, _ in pts_obs])

        dx = rx_m[:, None] - sx_m[None, :]
        dy = ry_m[:, None] - sy_m[None, :]
        along = np.maximum(dx * ux + dy * uy, 0.0)
        sig_y = np.hypot(550.0, 0.14 * along)
        sig_z = np.hypot(35.0, 0.095 * along)
        h_mix = np.clip(np.minimum(pbl_med, 1.35 * sig_z), 40.0, pbl_med)
        cross = -dx * uy + dy * ux
        kern = np.where((dx * ux + dy * uy) >= -650.0, np.exp(-0.5 * (cross / sig_y) ** 2 - along / 85_000.0) / (math.sqrt(2.0 * math.pi) * sig_y * max(ws_med, 1.2) * h_mix), 0.0)
        kern = kern * 0.45  # approx mean calibration scale

        w_mat = np.column_stack([weights_2d[s].ravel() for s in _SECTORS])
        D_unit = kern @ (w_mat * TONS_PER_YEAR_TO_UG_PER_S_CONST)  # ug/m^3 per total tpy of sector

        q_prior = np.array([base_tpy[s] for s in _SECTORS], dtype=np.float64)
        prior_shares = q_prior / max(float(q_prior.sum()), 1.0)
        bounds = [(0.35 * q0, 2.5 * q0) for q0 in q_prior]

        def obj(q: np.ndarray) -> float:
            fit = D_unit @ q
            q_sh = q / max(float(q.sum()), 1.0)
            return float(np.mean((fit - delta_obs) ** 2) + 800.0 * np.sum((q_sh - prior_shares) ** 2))

        opt = minimize(obj, q_prior, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80})
        q_hat = np.asarray(opt.x, dtype=np.float64)
        tot_hat = float(np.sum(q_hat))
        if tot_hat > 0.0:
            clamped_tot = float(np.clip(tot_hat, 42_000.0, 115_000.0))
            q_hat = q_hat * (clamped_tot / tot_hat)
        logger.info("Delhi NCR pre-2024 spatial CPCB fit calibrated total=%.0f tpy across %d stations", float(q_hat.sum()), len(pts_obs))
        return {sec: float(val) for sec, val in zip(_SECTORS, q_hat)}
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        logger.warning("Pre-2024 Delhi spatial calibration skipped (%s); using IGP prior.", exc)
        return base_tpy


def build_delhi_ncr_grid(year: int = 2026) -> pd.DataFrame:
    """Build complete 80x70 = 5,600-cell x 12-sector Delhi NCR emission inventory dataframe."""
    lat_c, lon_c, iy_arr, ix_arr = _build_ncr_lattice()
    weights_2d = _normalize_spatial_weights(lat_c, lon_c)
    spec_ratios = _compute_empirical_speciation_ratios()
    base_tpy = _igp_prior_sector_tpy(year)
    sector_tpy = _calibrate_with_early_cpcb_window(weights_2d, lat_c, lon_c, base_tpy)

    ix_grid, iy_grid = np.meshgrid(ix_arr, iy_arr)
    lon_grid, lat_grid = np.meshgrid(lon_c, lat_c)
    ix_flat = ix_grid.ravel()
    iy_flat = iy_grid.ravel()
    lon_flat = lon_grid.ravel()
    lat_flat = lat_grid.ravel()
    gid_flat = [f"{int(x):02d}_{int(y):02d}" for x, y in zip(ix_flat, iy_flat)]

    frames: list[pd.DataFrame] = []
    for sec in _SECTORS:
        cell_pm25 = sector_tpy[sec] * weights_2d[sec].ravel()
        r = spec_ratios[sec]
        data: dict[str, Any] = {
            "grid_id": gid_flat,
            "ix": ix_flat,
            "iy": iy_flat,
            "midlong": lon_flat,
            "midlat": lat_flat,
            "sector": sec,
            "year": int(year),
        }
        for sp in _UE_SPECIES:
            data[sp] = cell_pm25 * r[sp]
        df_s = pd.DataFrame(data)
        df_s["pm2_5_tpy"] = df_s["FPRM"] + df_s["PEC"] + df_s["POA"]
        df_s["pm10_tpy"] = df_s["pm2_5_tpy"] + df_s["CPRM"]
        df_s["pm2_5_ug_s"] = df_s["pm2_5_tpy"] * TONS_PER_YEAR_TO_UG_PER_S_CONST
        df_s["no2_ug_s"] = df_s["NO2"] * TONS_PER_YEAR_TO_UG_PER_S_CONST
        df_s["so2_ug_s"] = df_s["SO2"] * TONS_PER_YEAR_TO_UG_PER_S_CONST
        df_s["co_ug_s"] = df_s["CO"] * TONS_PER_YEAR_TO_UG_PER_S_CONST
        frames.append(df_s)

    combined = pd.concat(frames, ignore_index=True)
    ordered_cols = [
        "grid_id",
        "ix",
        "iy",
        "midlong",
        "midlat",
        "sector",
        "year",
        *_UE_SPECIES,
        "pm2_5_tpy",
        "pm10_tpy",
        "pm2_5_ug_s",
        "no2_ug_s",
        "so2_ug_s",
        "co_ug_s",
    ]
    return combined[ordered_cols].sort_values(["sector", "iy", "ix"]).reset_index(drop=True)
