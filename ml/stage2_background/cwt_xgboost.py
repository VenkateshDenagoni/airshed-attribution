"""Stage 2: CWT + XGBoost regional drift vs. local urban increment splitter."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import xgboost as xgb

from evaluation.metrics import chang_hanna_summary
from evaluation.splitters import rolling_origin_temporal_splits
from ml.config import get_airshed_config
from ml.ingestion.spatial_index import AirshedSpatialIndex, latlon_to_local_km
from ml.stage2_background.back_trajectory import CWTGrid, build_trajectory_features

logger = logging.getLogger(__name__)

SENSOR_COLS = {
    "PM10 (µg/m³)": "pm10",
    "NO2 (µg/m³)": "no2",
    "SO2 (µg/m³)": "so2",
    "CO (mg/m³)": "co",
    "Ozone (µg/m³)": "o3",
}

REGIONAL_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "pblh_filled",
    "pblh_is_missing",
    "ventilation_coeff",
    "rain_72h",
    "rain_7d",
    "pblh_mean_72h",
    "pblh_min_24h",
    "ws_mean_72h",
    "rh_mean_24h",
    "press_diff_24h",
    "u_wind",
    "v_wind",
    "traj_dist_48h_km",
    "traj_bearing_sin",
    "traj_bearing_cos",
    "traj_rain_48h",
    "traj_rain_12h",
    "traj_pblh_mean_24h",
    "traj_ws_mean_24h",
    "upwind_point_source_score",
    "cwt_mean_48h",
    "cwt_recent_12h",
    "cwt_max_48h",
    "cwt_in_domain_frac",
    "city_pm10_p20",
    "city_pm10_med",
    "city_no2",
    "city_so2",
    "city_co",
    "city_o3",
    "reg_lag24",
    "reg_lag48",
    "reg_lag72",
    "reg_roll7d_lag48",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
]

LOCAL_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "pblh_filled",
    "ventilation_coeff",
    "u_wind",
    "v_wind",
    "c_regional_pred",
    "station_pm25_lag24",
    "pm10",
    "no2",
    "so2",
    "co",
    "o3",
    "prior_cell_pm25",
    "prior_3km_pm25",
    "prior_3km_road",
    "prior_3km_ind",
    "prior_3km_dust",
    "prior_3km_waste",
    "upwind_3km_pm25",
    "latitude",
    "longitude",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
]


def _add_synoptic_and_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("timestamp_utc").copy()
    ts = pd.to_datetime(out["timestamp_utc"], utc=True)
    hour = ts.dt.hour.to_numpy(dtype=np.float64)
    doy = ts.dt.day_of_year.to_numpy(dtype=np.float64)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["is_weekend"] = (ts.dt.day_of_week >= 5).astype(np.float32)
    out["pblh_is_missing"] = out["pblh_is_missing"].astype(np.float32)
    out["ventilation_coeff"] = np.log1p(
        np.maximum(out["wind_speed_10m"].fillna(1.0), 0.1)
        * np.maximum(out["pblh_filled"].fillna(500.0), 20.0)
    )
    out["rain_72h"] = out["precipitation"].fillna(0.0).rolling(72, min_periods=1).sum()
    out["rain_7d"] = out["precipitation"].fillna(0.0).rolling(168, min_periods=1).sum()
    out["pblh_mean_72h"] = out["pblh_filled"].rolling(72, min_periods=1).mean()
    out["pblh_min_24h"] = out["pblh_filled"].rolling(24, min_periods=1).min()
    out["ws_mean_72h"] = out["wind_speed_10m"].rolling(72, min_periods=1).mean()
    out["rh_mean_24h"] = out["relative_humidity_2m"].rolling(24, min_periods=1).mean()
    out["press_diff_24h"] = out["surface_pressure"] - out["surface_pressure"].shift(24).bfill()
    return out


def _build_station_static_priors(
    stations_df: pd.DataFrame,
    grid_df: pd.DataFrame,
    city: str | None = None,
) -> pd.DataFrame:
    cfg = get_airshed_config(city)
    idx = AirshedSpatialIndex(grid_df, ref_lat=cfg.center_lat, ref_lon=cfg.center_lon)
    cell_totals = grid_df.groupby(["grid_id", "midlat", "midlong"], as_index=False)["pm2_5_tpy"].sum()
    sector_piv = grid_df.pivot_table(
        index="grid_id", columns="sector", values="pm2_5_tpy", aggfunc="sum", fill_value=0.0
    )

    rows = []
    for _, st in stations_df.iterrows():
        lat, lon = float(st["latitude"]), float(st["longitude"])
        nearest = idx.nearest_cell(lat, lon)
        ring = idx.cells_within_radius(lat, lon, radius_km=3.5)
        ring_ids = ring["grid_id"].tolist()
        ring_sec = sector_piv.reindex(ring_ids).fillna(0.0)
        cell_pm = float(cell_totals.loc[cell_totals["grid_id"] == nearest["grid_id"], "pm2_5_tpy"].sum())
        rows.append(
            {
                "station_id": st["station_id"],
                "prior_cell_pm25": cell_pm,
                "prior_3km_pm25": float(ring_sec.to_numpy().sum()),
                "prior_3km_road": float(ring_sec.get("road", pd.Series(0.0)).sum()),
                "prior_3km_ind": float(
                    ring_sec.get("indlight", pd.Series(0.0)).sum() + ring_sec.get("indheavy", pd.Series(0.0)).sum()
                ),
                "prior_3km_dust": float(
                    ring_sec.get("dust", pd.Series(0.0)).sum() + ring_sec.get("const", pd.Series(0.0)).sum()
                ),
                "prior_3km_waste": float(ring_sec.get("waste", pd.Series(0.0)).sum()),
            }
        )
    return pd.DataFrame(rows)


def _compute_upwind_3km_exposure(
    panel: pd.DataFrame,
    grid_df: pd.DataFrame,
    city: str | None = None,
) -> np.ndarray:
    """Compute instantaneous 3 km upwind-cone emission exposure per (station, hour)."""
    cfg = get_airshed_config(city)
    cell_tot = grid_df.groupby(["grid_id", "midlat", "midlong"], as_index=False)["pm2_5_tpy"].sum()
    cx, cy = latlon_to_local_km(
        cell_tot["midlat"].to_numpy(),
        cell_tot["midlong"].to_numpy(),
        ref_lat=cfg.center_lat,
        ref_lon=cfg.center_lon,
    )
    q = cell_tot["pm2_5_tpy"].to_numpy(dtype=np.float64)

    sx, sy = latlon_to_local_km(
        panel["latitude"].to_numpy(),
        panel["longitude"].to_numpy(),
        ref_lat=cfg.center_lat,
        ref_lon=cfg.center_lon,
    )
    u = panel["u_wind"].to_numpy(dtype=np.float64)
    v = panel["v_wind"].to_numpy(dtype=np.float64)
    spd = np.hypot(u, v)
    ux = np.where(spd > 0.2, -u / np.maximum(spd, 1e-6), 0.0)
    uy = np.where(spd > 0.2, -v / np.maximum(spd, 1e-6), 0.0)

    px = sx + 2.0 * ux
    py = sy + 2.0 * uy
    out = np.empty(len(panel), dtype=np.float32)
    cx32 = cx.astype(np.float32)[None, :]
    cy32 = cy.astype(np.float32)[None, :]
    q32 = q.astype(np.float32)
    px32 = px.astype(np.float32)
    py32 = py.astype(np.float32)
    inv_2sig2 = np.float32(-1.0 / (2.0 * 2.5**2))
    chunk = 16384
    for start in range(0, len(panel), chunk):
        end = min(len(panel), start + chunk)
        d2 = (px32[start:end, None] - cx32) ** 2 + (py32[start:end, None] - cy32) ** 2
        out[start:end] = np.exp(d2 * inv_2sig2) @ q32
    return np.log1p(out)


def train_and_evaluate_stage2(city: str | None = None) -> dict[str, object]:
    """Train Stage 2 CWT + XGBoost regional/local split and evaluate across seasonal CV folds."""
    cfg = get_airshed_config(city)
    panel = pd.read_parquet(cfg.processed_dir / "cleaned_stations.parquet")
    grid_df = pd.read_parquet(cfg.processed_dir / "airshed_grid.parquet")
    pts_path = cfg.processed_dir / "point_sources.parquet"
    pts_df = pd.read_parquet(pts_path) if pts_path.exists() else None

    panel["timestamp_utc"] = pd.to_datetime(panel["timestamp_utc"], utc=True)
    panel = panel.sort_values(["timestamp_utc", "station_id"]).reset_index(drop=True)

    # Rename station-level cleaned/co-pollutant columns and compute 24h prior lag per station
    for raw_col, short_col in SENSOR_COLS.items():
        panel[short_col] = pd.to_numeric(panel[raw_col], errors="coerce")
    panel["station_pm25_lag24"] = (
        panel.groupby("station_id")["pm2_5_cleaned"].shift(24).bfill().astype(np.float32)
    )

    meteo_cols = [
        "timestamp_utc",
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "surface_pressure",
        "wind_speed_10m",
        "wind_direction_10m",
        "pblh_filled",
        "pblh_is_missing",
    ]
    h_met = panel[meteo_cols].drop_duplicates("timestamp_utc").sort_values("timestamp_utc").set_index("timestamp_utc")

    # City-wide co-pollutant summaries from cleaned/observed sensors
    h_grp = panel.groupby("timestamp_utc")
    h_sen = pd.DataFrame(
        {
            "city_pm10_p20": h_grp["pm10"].quantile(0.20),
            "city_pm10_med": h_grp["pm10"].median(),
            "city_no2": h_grp["no2"].median(),
            "city_so2": h_grp["so2"].median(),
            "city_co": h_grp["co"].median(),
            "city_o3": h_grp["o3"].median(),
        }
    ).ffill().bfill()

    hourly_meteo = h_met.join(h_sen).reset_index()
    traj_df, traj_lats, traj_lons = build_trajectory_features(
        hourly_meteo, point_sources=pts_df, city=cfg.city_name, horizon_hours=48
    )
    hourly_base = hourly_meteo.merge(traj_df, on="timestamp_utc", how="inner")
    hourly_base = _add_synoptic_and_calendar_features(hourly_base)

    # Causal rolling 3h 15th-percentile regional background target (blended with outer-ring rural stations when available)
    piv_clean = (
        panel.pivot(index="timestamp_utc", columns="station_id", values="pm2_5_cleaned")
        .reindex(hourly_base["timestamp_utc"])
    )
    q15_series = piv_clean.quantile(0.15, axis=1)
    if "is_outer_ring" in panel.columns and panel["is_outer_ring"].any():
        outer_piv = (
            panel[panel["is_outer_ring"]]
            .pivot(index="timestamp_utc", columns="station_id", values="pm2_5_cleaned")
            .reindex(hourly_base["timestamp_utc"])
        )
        outer_med = outer_piv.median(axis=1).fillna(q15_series)
        c_reg_raw = 0.65 * q15_series + 0.35 * outer_med
    else:
        c_reg_raw = q15_series
    c_reg_obs = c_reg_raw.rolling(3, min_periods=1).median().to_numpy(dtype=np.float64)
    s_reg = pd.Series(c_reg_obs)
    hourly_base["c_regional_obs"] = c_reg_obs
    hourly_base["reg_lag24"] = s_reg.shift(24).bfill().to_numpy()
    hourly_base["reg_lag48"] = s_reg.shift(48).bfill().to_numpy()
    hourly_base["reg_lag72"] = s_reg.shift(72).bfill().to_numpy()
    hourly_base["reg_roll7d_lag48"] = s_reg.shift(48).rolling(168, min_periods=1).mean().bfill().to_numpy()

    stations_meta = panel[["station_id", "latitude", "longitude"]].drop_duplicates("station_id")
    st_priors = _build_station_static_priors(stations_meta, grid_df, city=cfg.city_name)

    # Evaluate across 3 seasonal rolling-origin folds (120 days each, 48h embargo)
    fold_reg_metrics = []
    fold_tot_metrics = []
    splits = list(rolling_origin_temporal_splits(hourly_base["timestamp_utc"], n_splits=3, test_days=120, embargo_hours=48))

    hourly_merge_cols = [
        "timestamp_utc",
        "c_regional_pred",
    ]
    static_hour_cols = [
        "timestamp_utc",
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "pblh_filled",
        "ventilation_coeff",
        "u_wind",
        "v_wind",
        "hour_sin",
        "hour_cos",
        "doy_sin",
        "doy_cos",
        "is_weekend",
        "c_regional_obs",
    ]
    panel_base = (
        panel[
            ["timestamp_utc", "station_id", "latitude", "longitude", "pm2_5_cleaned", "station_pm25_lag24", *SENSOR_COLS.values()]
        ]
        .merge(st_priors, on="station_id", how="left")
        .merge(hourly_base[static_hour_cols], on="timestamp_utc", how="inner")
    )
    panel_base["upwind_3km_pm25"] = _compute_upwind_3km_exposure(panel_base, grid_df, city=cfg.city_name)
    panel_base["delta_local_obs"] = np.maximum(panel_base["pm2_5_cleaned"] - panel_base["c_regional_obs"], 0.0)

    for tr_h, te_h, fold in splits:
        cwt = CWTGrid(center_lat=cfg.center_lat, center_lon=cfg.center_lon).fit(
            traj_lats[tr_h], traj_lons[tr_h], c_reg_obs[tr_h]
        )
        h_fold = pd.concat([hourly_base.reset_index(drop=True), cwt.transform(traj_lats, traj_lons)], axis=1)

        reg_model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=-1,
            random_state=42,
        )
        reg_model.fit(h_fold.loc[tr_h, REGIONAL_COLS], np.log1p(np.maximum(c_reg_obs[tr_h], 0.0)))
        reg_pred_all = np.expm1(np.maximum(reg_model.predict(h_fold[REGIONAL_COLS]), 0.0))
        h_fold["c_regional_pred"] = reg_pred_all

        reg_m = chang_hanna_summary(c_reg_obs[te_h], reg_pred_all[te_h])
        reg_m["fold"] = float(fold.fold)
        fold_reg_metrics.append(reg_m)

        p_fold = panel_base.merge(h_fold[hourly_merge_cols], on="timestamp_utc", how="inner")

        ts_train_set = set(h_fold.loc[tr_h, "timestamp_utc"])
        ts_test_set = set(h_fold.loc[te_h, "timestamp_utc"])
        p_tr = p_fold["timestamp_utc"].isin(ts_train_set).to_numpy()
        p_te = p_fold["timestamp_utc"].isin(ts_test_set).to_numpy()

        loc_model = xgb.XGBRegressor(
            n_estimators=280,
            max_depth=6,
            learning_rate=0.045,
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=-1,
            random_state=42,
        )
        loc_model.fit(p_fold.loc[p_tr, LOCAL_COLS], np.log1p(p_fold.loc[p_tr, "delta_local_obs"]))
        delta_pred_te = np.expm1(np.maximum(loc_model.predict(p_fold.loc[p_te, LOCAL_COLS]), 0.0))
        tot_pred_te = p_fold.loc[p_te, "c_regional_pred"].to_numpy() + delta_pred_te
        tot_m = chang_hanna_summary(p_fold.loc[p_te, "pm2_5_cleaned"].to_numpy(), tot_pred_te)
        tot_m["fold"] = float(fold.fold)
        fold_tot_metrics.append(tot_m)
        logger.info(
            "Stage 2 Fold %d (%s..%s): Regional [IOA=%.3f, FAC2=%.3f, FB=%.3f] | Total [IOA=%.3f, FAC2=%.3f, FB=%.3f]",
            fold.fold,
            fold.test_start.date(),
            fold.test_end.date(),
            reg_m["ioa"],
            reg_m["fac2"],
            reg_m["fb"],
            tot_m["ioa"],
            tot_m["fac2"],
            tot_m["fb"],
        )

    # Fit production Stage 2 models on full series
    prod_cwt = CWTGrid(center_lat=cfg.center_lat, center_lon=cfg.center_lon).fit(traj_lats, traj_lons, c_reg_obs)
    h_full = pd.concat([hourly_base.reset_index(drop=True), prod_cwt.transform(traj_lats, traj_lons)], axis=1)

    prod_reg = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        n_jobs=-1,
        random_state=101,
    )
    prod_reg.fit(h_full[REGIONAL_COLS], np.log1p(np.maximum(c_reg_obs, 0.0)))
    h_full["c_regional_pred"] = np.expm1(np.maximum(prod_reg.predict(h_full[REGIONAL_COLS]), 0.0))

    p_full = panel_base.merge(h_full[hourly_merge_cols], on="timestamp_utc", how="inner")

    prod_loc = xgb.XGBRegressor(
        n_estimators=280,
        max_depth=6,
        learning_rate=0.045,
        subsample=0.85,
        colsample_bytree=0.85,
        n_jobs=-1,
        random_state=101,
    )
    prod_loc.fit(p_full[LOCAL_COLS], np.log1p(p_full["delta_local_obs"]))
    p_full["delta_local_pred"] = np.expm1(np.maximum(prod_loc.predict(p_full[LOCAL_COLS]), 0.0))
    p_full["pm2_5_stage2_pred"] = p_full["c_regional_pred"] + p_full["delta_local_pred"]

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    reg_model_path = cfg.artifacts_dir / "stage2_regional_xgb.ubj"
    loc_model_path = cfg.artifacts_dir / "stage2_local_xgb.ubj"
    cwt_path = cfg.artifacts_dir / "stage2_cwt_grid.npz"
    out_parquet = cfg.processed_dir / "stage2_decomposed.parquet"

    prod_reg.save_model(reg_model_path)
    prod_loc.save_model(loc_model_path)
    np.savez(
        cwt_path,
        cwt_grid=prod_cwt.cwt_grid,
        lat_min=prod_cwt.lat_min,
        lat_max=prod_cwt.lat_max,
        lon_min=prod_cwt.lon_min,
        lon_max=prod_cwt.lon_max,
        cell_deg=prod_cwt.cell_deg,
        global_mean=prod_cwt.global_mean,
    )
    p_full.to_parquet(out_parquet, index=False)

    mean_reg = {k: float(np.mean([m[k] for m in fold_reg_metrics])) for k in ("ioa", "fac2", "abs_fb", "rmse", "r2")}
    mean_tot = {k: float(np.mean([m[k] for m in fold_tot_metrics])) for k in ("ioa", "fac2", "abs_fb", "rmse", "r2")}
    return {
        "decomposed_path": out_parquet,
        "regional_model": reg_model_path,
        "local_model": loc_model_path,
        "regional_cv_mean": mean_reg,
        "total_cv_mean": mean_tot,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--city", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = train_and_evaluate_stage2(city=args.city)
    print("Stage 2 CV summary:", summary)
