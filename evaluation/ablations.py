"""Week 6 Ablation Benchmarks: Naive OSM-Only vs. Prior-Only vs. Full 5-Stage Fusion."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from evaluation.metrics import chang_hanna_summary
from evaluation.splitters import leave_one_station_out_splits
from ml.config import ROOT_DIR, get_airshed_config
from ml.ingestion.spatial_index import latlon_to_local_km
from ml.stage3_physics_bayes.dispersion_kernel import VectorizedDispersionModel
from ml.stage3_physics_bayes.map_assimilator import (
    BayesianMAPAssimilator,
    SpatialResidualKriging,
)

logger = logging.getLogger(__name__)

PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "hyderabad"
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "hyderabad"


def _classify_regime(df: pd.DataFrame) -> pd.Series:
    """Tag timestamps into Monsoon Washout, Winter Inversion / Spike, or Normal regimes."""
    ts = pd.to_datetime(df["timestamp_utc"], utc=True)
    month = ts.dt.month
    rain = df["precipitation"].fillna(0.0)
    pblh = df["pblh_filled"].fillna(500.0)

    is_monsoon = month.isin([6, 7, 8, 9]) | (rain > 0.2)
    is_winter_spike = (~is_monsoon) & (month.isin([11, 12, 1, 2]) | (pblh < 280.0))
    return pd.Series(
        np.where(is_monsoon, "monsoon", np.where(is_winter_spike, "winter_inversion", "normal")),
        index=df.index,
    )


def _osm_feat_mat(d: pd.DataFrame) -> np.ndarray:
    road_proxy = np.log1p(d["prior_3km_road"].to_numpy(dtype=np.float64))
    inv_ws = 1.0 / np.maximum(d["wind_speed_10m"].to_numpy(dtype=np.float64), 0.6)
    hr_sin = d["hour_sin"].to_numpy(dtype=np.float64)
    hr_cos = d["hour_cos"].to_numpy(dtype=np.float64)
    return np.column_stack([np.ones(len(d)), road_proxy, inv_ws, hr_sin, hr_cos])


def _naive_osm_road_wind_predict(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> np.ndarray:
    """Naive road-density + wind OLS fit on raw (unrepaired) station data, no priors/CWT/MAP."""
    raw_col = "pm2_5_raw" if "pm2_5_raw" in train_df.columns else "pm2_5_cleaned"
    tr_y = pd.to_numeric(train_df[raw_col], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(tr_y)
    X_tr = _osm_feat_mat(train_df)[valid]
    beta, *_ = np.linalg.lstsq(X_tr, tr_y[valid], rcond=None)
    raw_pred = _osm_feat_mat(test_df) @ beta
    return np.clip(raw_pred, 2.0, 400.0)


def _naive_raw_idw_predict(
    sub: pd.DataFrame,
    held_out_station: str,
    target_ts: pd.Timestamp,
) -> float:
    """Inverse-distance weighted interpolation using raw (unrepaired) neighbor readings."""
    tr = sub[(sub["station_id"] != held_out_station) & (sub["timestamp_utc"] == target_ts)]
    te = sub[(sub["station_id"] == held_out_station) & (sub["timestamp_utc"] == target_ts)].iloc[0]
    raw_vals = pd.to_numeric(tr.get("pm2_5_raw", tr["pm2_5_cleaned"]), errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(raw_vals) & (raw_vals > 0.0)
    if not np.any(valid):
        return 25.0
    dx, dy = latlon_to_local_km(
        tr["latitude"].to_numpy(dtype=np.float64)[valid],
        tr["longitude"].to_numpy(dtype=np.float64)[valid],
        ref_lat=float(te["latitude"]),
        ref_lon=float(te["longitude"]),
    )
    w = 1.0 / np.maximum(dx * dx + dy * dy, 0.25)
    return float(np.sum(w * raw_vals[valid]) / np.sum(w))


def run_ablation_benchmarks(
    n_eval_timestamps: int = 90,
    window_hours: int = 12,
    stride: int = 2,
    seed: int = 2026,
    city: str | None = None,
) -> dict[str, object]:
    """Compare Naive OSM-only, Prior-only, and Full 5-Stage Fusion under LOSO CV."""
    cfg = get_airshed_config(city)
    proc_dir = cfg.processed_dir
    art_dir = cfg.artifacts_dir

    s2 = pd.read_parquet(proc_dir / "stage2_decomposed.parquet")
    s2["timestamp_utc"] = pd.to_datetime(s2["timestamp_utc"], utc=True)

    # Merge raw pm2_5_raw from cleaned_stations if available for realistic unrepaired naive IDW comparison
    cleaned_path = proc_dir / "cleaned_stations.parquet"
    if cleaned_path.exists():
        raw_df = pd.read_parquet(cleaned_path, columns=["timestamp_utc", "station_id", "pm2_5_raw"])
        raw_df["timestamp_utc"] = pd.to_datetime(raw_df["timestamp_utc"], utc=True)
        s2 = s2.merge(raw_df, on=["timestamp_utc", "station_id"], how="left")

    s2["regime"] = _classify_regime(s2)

    s3_npz = np.load(art_dir / "stage3_params.npz")
    calib = float(s3_npz["kernel_calibration"])
    krige_range = float(s3_npz["krige_range_km"]) if "krige_range_km" in s3_npz else 12.0
    krige_shrink = float(s3_npz["krige_shrinkage"]) if "krige_shrinkage" in s3_npz else 0.85
    tracer_baselines = (
        {
            "no2_ref": float(s3_npz["no2_ref"]),
            "so2_ref": float(s3_npz["so2_ref"]),
            "co_ref": float(s3_npz["co_ref"]),
            "pm_ratio_ref": float(s3_npz["pm_ratio_ref"]),
        }
        if "no2_ref" in s3_npz
        else None
    )
    dispersion = VectorizedDispersionModel.from_processed_dir(
        processed_dir=proc_dir, city=cfg.city_name, kernel_calibration=calib
    )
    assimilator = BayesianMAPAssimilator(
        dispersion,
        krige_range_km=krige_range,
        krige_shrinkage=krige_shrink,
        tracer_baselines=tracer_baselines,
    )
    city_reg_mean = float(s2["c_regional_pred"].mean()) if "c_regional_pred" in s2.columns else 20.6

    # Sample balanced timestamps across regimes from held-out final year (last 8,500 hours)
    ts_all = sorted(s2["timestamp_utc"].unique())
    recent_start = max(window_hours, len(ts_all) - 8500)
    recent_ts = ts_all[recent_start:]
    ts_regimes = (
        s2[s2["timestamp_utc"].isin(recent_ts)]
        .groupby("timestamp_utc")["regime"]
        .first()
        .reindex(recent_ts)
    )
    rng = np.random.default_rng(seed)
    chosen_ts: list[pd.Timestamp] = []
    per_regime = max(10, n_eval_timestamps // 3)
    for reg_name in ("normal", "monsoon", "winter_inversion"):
        pool = ts_regimes[ts_regimes == reg_name].index.to_list()
        pick = rng.choice(len(pool), size=min(per_regime, len(pool)), replace=False)
        chosen_ts.extend([pool[int(i)] for i in pick])

    ts_to_idx = {ts: i for i, ts in enumerate(ts_all)}
    cached_windows = []
    for target_ts in sorted(chosen_ts):
        idx = ts_to_idx[target_ts]
        start_idx = max(0, idx - (window_hours - stride))
        win_ts = ts_all[start_idx : idx + 1 : stride]
        if target_ts not in win_ts:
            win_ts = [*win_ts[:-1], target_ts]
        sub = s2[s2["timestamp_utc"].isin(win_ts)].sort_values(["timestamp_utc", "station_id"]).copy()
        d_blocks = []
        has_precip = "precipitation" in sub.columns
        for ts, grp in sub.groupby("timestamp_utc", sort=True):
            d_blocks.append(
                dispersion.transfer_matrix(
                    grp["latitude"].to_numpy(dtype=np.float64),
                    grp["longitude"].to_numpy(dtype=np.float64),
                    u_ms=float(grp["u_wind"].iloc[0]),
                    v_ms=float(grp["v_wind"].iloc[0]),
                    pblh_m=float(grp["pblh_filled"].iloc[0]),
                    timestamp_utc=pd.Timestamp(ts),
                    precip_mm_h=float(grp["precipitation"].iloc[0]) if has_precip else None,
                    target_ts_utc=pd.Timestamp(ts),
                )
            )
        cached_windows.append((target_ts, sub, np.vstack(d_blocks)))

    stations = np.asarray(sorted(s2["station_id"].unique().tolist()))
    records: list[dict[str, object]] = []
    # Fit naive OSM baseline strictly on earlier training slice via sufficient statistics (X^T X, X^T y)
    naive_train_df = s2[s2["timestamp_utc"] < ts_all[recent_start]]
    raw_col = "pm2_5_raw" if "pm2_5_raw" in naive_train_df.columns else "pm2_5_cleaned"
    tr_y_all = pd.to_numeric(naive_train_df[raw_col], errors="coerce").to_numpy(dtype=np.float64)
    valid_all = np.isfinite(tr_y_all)
    X_all_osm = _osm_feat_mat(naive_train_df)[valid_all]
    y_all_osm = tr_y_all[valid_all]
    st_all_osm = naive_train_df["station_id"].to_numpy()[valid_all]
    total_xtx = X_all_osm.T @ X_all_osm
    total_xty = X_all_osm.T @ y_all_osm

    for _, _, held_out in leave_one_station_out_splits(stations):
        m_ho = st_all_osm == held_out
        xtx_tr = total_xtx - (X_all_osm[m_ho].T @ X_all_osm[m_ho] if np.any(m_ho) else 0.0)
        xty_tr = total_xty - (X_all_osm[m_ho].T @ y_all_osm[m_ho] if np.any(m_ho) else 0.0)
        beta_osm = np.linalg.pinv(xtx_tr) @ xty_tr

        for target_ts, sub, D_all in cached_windows:
            is_tr = (sub["station_id"] != held_out).to_numpy()
            is_te = ((sub["station_id"] == held_out) & (sub["timestamp_utc"] == target_ts)).to_numpy()
            if not np.any(is_te):
                continue

            te_slice = sub.loc[is_te]
            te_row = te_slice.iloc[0]
            obs_val = float(te_row["pm2_5_cleaned"])

            # 1. Naive OSM-only (no priors, no DAE, no CWT, no Bayesian MAP)
            naive_osm_pred = float(np.clip((_osm_feat_mat(te_slice) @ beta_osm)[0], 2.0, 400.0))
            naive_idw_pred = _naive_raw_idw_predict(sub, held_out, target_ts)

            # 2. Prior-only forward transport (unit prior alpha=1 + static city mean regional background)
            prior_only_pred = float(D_all[is_te].sum() + city_reg_mean)

            # 3. Full 5-Stage Fusion (Stage 1 DAE + Stage 2 CWT/XGB + Stage 3 Bayesian MAP)
            sub_tr = sub.loc[is_tr]
            y_tr = sub_tr["pm2_5_cleaned"].to_numpy(dtype=np.float64)
            reg_tr = sub_tr["c_regional_pred"].to_numpy(dtype=np.float64)
            alpha_map, _ = assimilator.solve_map(D_all[is_tr], y_tr, reg_tr)
            full_pred = float(
                (D_all[is_te] @ alpha_map[:-1])[0] + alpha_map[-1] * float(te_row["c_regional_pred"])
            )

            # 4. Stage 3.5 Mass-Conserving Ordinary Residual Kriging (fit strictly on non-held-out stations)
            y_fit_tr = D_all[is_tr] @ alpha_map[:-1] + alpha_map[-1] * reg_tr
            kriger = SpatialResidualKriging.fit_from_window_predictions(
                station_ids=sub_tr["station_id"].astype(str).to_numpy(),
                lats=sub_tr["latitude"].to_numpy(dtype=np.float64),
                lons=sub_tr["longitude"].to_numpy(dtype=np.float64),
                timestamps=sub_tr["timestamp_utc"].to_numpy(),
                y_obs=y_tr,
                y_fit=y_fit_tr,
                target_ts=pd.Timestamp(target_ts),
                ref_lat=cfg.center_lat,
                ref_lon=cfg.center_lon,
                range_km=assimilator.krige_range_km,
                shrinkage=assimilator.krige_shrinkage,
            )
            e_hat, _ = kriger.predict(float(te_row["latitude"]), float(te_row["longitude"]))
            kriged_pred = float(max(0.5, full_pred + e_hat))

            records.append(
                {
                    "timestamp_utc": target_ts,
                    "station_id": held_out,
                    "regime": str(te_row["regime"]),
                    "obs": obs_val,
                    "naive_osm": naive_osm_pred,
                    "naive_raw_idw": naive_idw_pred,
                    "prior_only": prior_only_pred,
                    "full_5stage": full_pred,
                    "stage3_5_kriged": kriged_pred,
                }
            )

    res_df = pd.DataFrame(records)
    obs = res_df["obs"].to_numpy()
    models_all = ("naive_osm", "naive_raw_idw", "prior_only", "full_5stage", "stage3_5_kriged")
    overall = {model: chang_hanna_summary(obs, res_df[model].to_numpy()) for model in models_all}
    by_regime: dict[str, dict[str, dict[str, float]]] = {}
    for reg_name, grp in res_df.groupby("regime"):
        g_obs = grp["obs"].to_numpy()
        by_regime[str(reg_name)] = {
            model: chang_hanna_summary(g_obs, grp[model].to_numpy()) for model in models_all
        }

    fac2_gain_pts = (overall["full_5stage"]["fac2"] - overall["naive_osm"]["fac2"]) * 100.0
    rmse_drop_pct = (
        (overall["naive_osm"]["rmse"] - overall["full_5stage"]["rmse"])
        / max(overall["naive_osm"]["rmse"], 1e-6)
        * 100.0
    )

    proc_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_parquet(proc_dir / "ablation_predictions.parquet", index=False)

    return {
        "city": cfg.city_name,
        "overall": overall,
        "by_regime": by_regime,
        "full_vs_naive_osm_fac2_gain_pp": round(float(fac2_gain_pts), 2),
        "full_vs_naive_osm_rmse_drop_pct": round(float(rmse_drop_pct), 2),
        "n_loso_points": len(res_df),
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--city", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = run_ablation_benchmarks(city=args.city)
    print(json.dumps(out, indent=2))
