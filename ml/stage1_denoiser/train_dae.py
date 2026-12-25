"""Align station + meteorology panels, train Stage 1 Spatiotemporal Attention-DAE, and verify gates."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evaluation.metrics import rmse, spike_f1
from evaluation.splitters import rolling_origin_temporal_splits
from ml.config import ROOT_DIR, get_airshed_config
from ml.ingestion.spatial_index import bbox_mask, latlon_to_local_km
from ml.stage1_denoiser.dae_model import SensorAttentionDAE, detect_physical_faults

logger = logging.getLogger(__name__)

RAW_DIR = ROOT_DIR / "data" / "raw"

WINDOW_OFFSETS = (-24, -12, -6, -4, -2, -1, 0, 1, 2, 4, 6, 12, 24)
CENTER_IDX = 6
CO_POLLUTANTS = ("PM10 (µg/m³)", "NO2 (µg/m³)", "CO (mg/m³)")


def _load_station_coords(snapshot_path: Path) -> pd.DataFrame:
    if not snapshot_path.exists():
        return pd.DataFrame(columns=["station_id", "latitude", "longitude"])
    raw = json.loads(snapshot_path.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    for st in raw.get("country", []):
        for city in st.get("citiesInState", []):
            for s in city.get("stationsInCity", []):
                rows.append(
                    {
                        "station_id": s.get("siteId"),
                        "latitude": float(s["latitude"]),
                        "longitude": float(s["longitude"]),
                    }
                )
    return pd.DataFrame(rows).drop_duplicates("station_id")


def build_aligned_panel(city: str | None = None) -> pd.DataFrame:
    """Align raw CPCB hourly readings with Open-Meteo meteorology and station coordinates."""
    cfg = get_airshed_config(city)
    cpcb_path = RAW_DIR / "cpcb_openaq" / f"{cfg.ue_slug}_cpcb_hourly.parquet"
    meteo_path = RAW_DIR / "meteo" / f"{cfg.ue_slug}_openmeteo_hourly.parquet"
    snapshot_path = RAW_DIR / "cpcb_openaq" / "cpcb_live_snapshot.json"

    cpcb = pd.read_parquet(cpcb_path)
    meteo = pd.read_parquet(meteo_path)
    coords = _load_station_coords(snapshot_path)

    cpcb["timestamp_utc"] = pd.to_datetime(cpcb["Timestamp"], utc=True)
    meteo["timestamp_utc"] = pd.to_datetime(meteo["timestamp_utc"], utc=True)

    meteo = meteo.sort_values("timestamp_utc").copy()
    ts_m = meteo["timestamp_utc"]
    meteo["hour_utc"] = ts_m.dt.hour
    meteo["month"] = ts_m.dt.month
    pblh_valid = meteo["boundary_layer_height"].notna()
    if pblh_valid.sum() >= 500 and (~pblh_valid).any():
        pblh_feats = pd.DataFrame(
            {
                "temperature_2m": meteo["temperature_2m"],
                "relative_humidity_2m": meteo["relative_humidity_2m"],
                "precipitation": meteo["precipitation"],
                "surface_pressure": meteo["surface_pressure"],
                "wind_speed_10m": meteo["wind_speed_10m"],
                "hour_sin": np.sin(2.0 * np.pi * ts_m.dt.hour / 24.0),
                "hour_cos": np.cos(2.0 * np.pi * ts_m.dt.hour / 24.0),
                "doy_sin": np.sin(2.0 * np.pi * ts_m.dt.day_of_year / 365.25),
                "doy_cos": np.cos(2.0 * np.pi * ts_m.dt.day_of_year / 365.25),
            }
        )
        pblh_model = lgb.LGBMRegressor(
            n_estimators=120, learning_rate=0.06, num_leaves=31, random_state=42, n_jobs=4, verbose=-1
        )
        pblh_model.fit(pblh_feats[pblh_valid], meteo.loc[pblh_valid, "boundary_layer_height"])
        imputed_pblh = np.clip(pblh_model.predict(pblh_feats[~pblh_valid]), 40.0, 2600.0)
        meteo["pblh_filled"] = meteo["boundary_layer_height"].copy()
        meteo.loc[~pblh_valid, "pblh_filled"] = imputed_pblh
    else:
        pblh_med = meteo.groupby(["month", "hour_utc"])["boundary_layer_height"].transform("median")
        meteo["pblh_filled"] = meteo["boundary_layer_height"].fillna(pblh_med).fillna(600.0)

    merged = cpcb.merge(meteo, on="timestamp_utc", how="inner")
    merged = merged.rename(columns={"Station ID": "station_id", "Station Name": "station_name"})
    if not coords.empty:
        merged = merged.merge(coords, on="station_id", how="left")
    if "City" in merged.columns:
        missing_coords = merged["latitude"].isna()
        is_core_city = merged["City"].map(cfg.matches_city_station)
        merged = merged[~(missing_coords & (~is_core_city))].copy()
    merged["latitude"] = merged["latitude"].fillna(cfg.center_lat)
    merged["longitude"] = merged["longitude"].fillna(cfg.center_lon)
    merged["is_outer_ring"] = ~bbox_mask(cfg.city_bbox, merged, lon_col="longitude", lat_col="latitude")
    outer_st = merged[merged["is_outer_ring"]][["station_id", "latitude", "longitude"]].drop_duplicates("station_id")
    if len(outer_st) > 16:
        dx_o, dy_o = latlon_to_local_km(
            outer_st["latitude"].to_numpy(),
            outer_st["longitude"].to_numpy(),
            ref_lat=cfg.center_lat,
            ref_lon=cfg.center_lon,
        )
        outer_st = outer_st.assign(_dist=np.hypot(dx_o, dy_o)).sort_values("_dist")
        keep_outer = set(outer_st.head(16)["station_id"].astype(str))
        merged = merged[(~merged["is_outer_ring"]) | (merged["station_id"].astype(str).isin(keep_outer))].copy()

    merged = (
        merged.sort_values(["timestamp_utc", "station_id"])
        .drop_duplicates(["timestamp_utc", "station_id"], keep="last")
        .reset_index(drop=True)
    )
    out_dir = cfg.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "training_features.parquet"
    merged.to_parquet(out_path, index=False)
    return merged


def _linear_interp_matrix(mat: np.ndarray, obs_mask: np.ndarray) -> np.ndarray:
    out = np.empty_like(mat, dtype=np.float64)
    for j in range(mat.shape[1]):
        s = pd.Series(np.where(obs_mask[:, j], mat[:, j], np.nan))
        out[:, j] = s.interpolate(method="linear", limit_direction="both").to_numpy()
    return out


def _inject_realistic_outages_and_spikes(
    pm25_raw: np.ndarray,
    valid_mask: np.ndarray,
    rng: np.random.Generator,
    mask_prob: float = 0.15,
    spike_prob: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate realistic CPCB multi-hour block outages (mean ~10h) + 15% masking + spikes."""
    t_len, s_len = pm25_raw.shape
    artificial_mask = np.zeros((t_len, s_len), dtype=bool)
    # 90% in 4..16h contiguous outages (matching CPCB empirical distribution), 10% 1-2h drops
    block_rate = (mask_prob * 0.9) / 10.0
    block_starts = rng.random((t_len, s_len)) < block_rate
    for t_idx, s_idx in zip(*np.where(block_starts)):
        dur = int(rng.integers(4, 17))
        artificial_mask[t_idx : min(t_len, t_idx + dur), s_idx] = True
    artificial_mask |= rng.random((t_len, s_len)) < (mask_prob * 0.1)

    eval_mask = valid_mask & artificial_mask
    obs_after_drop = valid_mask & (~artificial_mask)

    pm25_corrupted = np.where(obs_after_drop, pm25_raw, np.nan)
    spike_mask = obs_after_drop & (rng.random((t_len, s_len)) < spike_prob)
    if np.any(spike_mask):
        spike_ug = rng.uniform(90.0, 350.0, size=int(np.sum(spike_mask)))
        pm25_corrupted[spike_mask] = pm25_corrupted[spike_mask] + spike_ug
    return pm25_corrupted, obs_after_drop, eval_mask, spike_mask


def _prepare_panel_matrices(
    panel: pd.DataFrame,
    stations: list[str],
    timestamps: pd.DatetimeIndex,
    train_time_mask: np.ndarray,
    city: str | None = None,
) -> dict[str, object]:
    """Build station-standardized pollutant matrices, spatial distance weights, and meteo matrix."""
    cfg = get_airshed_config(city)

    def piv(col: str) -> np.ndarray:
        return (
            panel.pivot(index="timestamp_utc", columns="station_id", values=col)
            .reindex(index=timestamps, columns=stations)
            .to_numpy(dtype=np.float64)
        )

    pm25_raw = piv("PM2.5 (µg/m³)")
    fault_mask = np.zeros_like(pm25_raw, dtype=bool)
    for j in range(len(stations)):
        fault_mask[:, j] = detect_physical_faults(pm25_raw[:, j])
    valid_mask = np.isfinite(pm25_raw) & (~fault_mask)

    # Fit station-level log1p mean/std strictly on valid training hours
    pm25_log = np.log1p(np.clip(np.nan_to_num(pm25_raw, nan=0.0), 0.0, 900.0))
    st_mean = np.zeros(len(stations), dtype=np.float64)
    st_std = np.ones(len(stations), dtype=np.float64)
    for j in range(len(stations)):
        m = valid_mask[:, j] & train_time_mask
        vals = pm25_log[m, j]
        st_mean[j] = float(np.mean(vals)) if len(vals) > 10 else 3.4
        st_std[j] = max(float(np.std(vals)) if len(vals) > 10 else 0.5, 0.15)

    # Station-to-station inverse-distance weights (excluding self) for concurrent peer proxy
    st_meta = panel.groupby("station_id")[["latitude", "longitude"]].first().reindex(stations)
    sx, sy = latlon_to_local_km(
        st_meta["latitude"].to_numpy(),
        st_meta["longitude"].to_numpy(),
        ref_lat=cfg.center_lat,
        ref_lon=cfg.center_lon,
    )
    dist_mat = np.hypot(sx[:, None] - sx[None, :], sy[:, None] - sy[None, :])
    inv_w = np.exp(-dist_mat / 10.0)
    np.fill_diagonal(inv_w, 0.0)

    co_z_list = []
    for col in CO_POLLUTANTS:
        arr = piv(col)
        arr_log = np.log1p(np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 900.0))
        valid_c = np.isfinite(arr)
        z_mat = np.zeros_like(arr, dtype=np.float32)
        for j in range(len(stations)):
            mc = valid_c[:, j] & train_time_mask
            mu = float(np.mean(arr_log[mc, j])) if np.any(mc) else 0.0
            sd = max(float(np.std(arr_log[mc, j])) if np.any(mc) else 1.0, 0.1)
            z_mat[:, j] = np.where(valid_c[:, j], np.clip((arr_log[:, j] - mu) / sd, -4.0, 4.0), 0.0)
        co_z_list.append(z_mat)

    meteo_h = (
        panel.groupby("timestamp_utc")[
            ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m", "wind_direction_10m", "pblh_filled"]
        ]
        .first()
        .reindex(timestamps)
    )
    wd = np.deg2rad(meteo_h["wind_direction_10m"].to_numpy(dtype=np.float64))
    ws = meteo_h["wind_speed_10m"].to_numpy(dtype=np.float64)
    u = np.nan_to_num(-ws * np.sin(wd) / 3.0, nan=0.0)
    v = np.nan_to_num(-ws * np.cos(wd) / 3.0, nan=0.0)
    temp_z = np.nan_to_num((meteo_h["temperature_2m"].to_numpy(dtype=np.float64) - 26.0) / 6.0, nan=0.0)
    rh_z = np.nan_to_num((meteo_h["relative_humidity_2m"].to_numpy(dtype=np.float64) - 60.0) / 20.0, nan=0.0)
    rain_z = np.nan_to_num(np.log1p(np.maximum(meteo_h["precipitation"].to_numpy(dtype=np.float64), 0.0)), nan=0.0)
    pblh_z = np.nan_to_num((np.log1p(np.maximum(meteo_h["pblh_filled"].to_numpy(dtype=np.float64), 10.0)) - 6.3) / 0.8, nan=0.0)
    hr = timestamps.hour.to_numpy(dtype=np.float64)
    meteo_mat = np.column_stack(
        [u, v, temp_z, rh_z, rain_z, pblh_z, np.sin(2.0 * np.pi * hr / 24.0), np.cos(2.0 * np.pi * hr / 24.0)]
    ).astype(np.float32)

    return {
        "pm25_raw": pm25_raw,
        "fault_mask": fault_mask,
        "valid_mask": valid_mask,
        "st_mean": st_mean,
        "st_std": st_std,
        "inv_w": inv_w,
        "co_z_list": co_z_list,
        "meteo_mat": meteo_mat,
    }


def _build_per_station_features(
    pm25_obs_raw: np.ndarray,
    obs_mask: np.ndarray,
    prep: dict[str, object],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (T, S, F_step) feature grid and standardized linear-interp anchor."""
    st_mean: np.ndarray = prep["st_mean"]  # type: ignore[assignment]
    st_std: np.ndarray = prep["st_std"]  # type: ignore[assignment]
    inv_w: np.ndarray = prep["inv_w"]  # type: ignore[assignment]
    co_z_list: list[np.ndarray] = prep["co_z_list"]  # type: ignore[assignment]
    meteo_mat: np.ndarray = prep["meteo_mat"]  # type: ignore[assignment]

    t_len, s_len = pm25_obs_raw.shape
    pm_log = np.log1p(np.clip(np.nan_to_num(pm25_obs_raw, nan=0.0), 0.0, 900.0))
    pm_z_obs = np.where(obs_mask, (pm_log - st_mean[None, :]) / st_std[None, :], 0.0).astype(np.float32)

    # Linear interpolation baseline strictly from unmasked PM2.5 -> standardized z anchor
    lin_raw = _linear_interp_matrix(pm25_obs_raw, obs_mask)
    lin_log = np.log1p(np.clip(np.nan_to_num(lin_raw, nan=30.0), 0.0, 900.0))
    lin_z = ((lin_log - st_mean[None, :]) / st_std[None, :]).astype(np.float32)

    # Spatial peer statistics excluding self (weighted nearest peers + city-wide median z)
    num = np.where(obs_mask, pm_z_obs, 0.0) @ inv_w.T
    den = obs_mask.astype(np.float64) @ inv_w.T
    peer_idw_z = np.divide(num, np.maximum(den, 1e-6), out=np.zeros_like(num), where=den > 1e-6).astype(np.float32)

    masked_z = np.where(obs_mask, pm_z_obs, np.nan)
    city_med_z = np.nan_to_num(np.nanmedian(masked_z, axis=1), nan=0.0).astype(np.float32)
    city_med_grid = np.broadcast_to(city_med_z[:, None], (t_len, s_len))

    # Mask co-pollutants whenever PM2.5 was dropped so full station outages stay realistic
    co_masked = [np.where(obs_mask, cz, 0.0).astype(np.float32) for cz in co_z_list]
    meteo_bcast = np.broadcast_to(meteo_mat[:, None, :], (t_len, s_len, meteo_mat.shape[1]))

    step_feats = np.stack(
        [
            pm_z_obs,
            obs_mask.astype(np.float32),
            lin_z,
            peer_idw_z,
            city_med_grid,
            *co_masked,
        ],
        axis=-1,
    )
    return np.concatenate([step_feats, meteo_bcast], axis=-1).astype(np.float32), lin_raw, lin_z


def _gather_windows(
    step_feats: np.ndarray,
    t_indices: np.ndarray,
    s_indices: np.ndarray,
) -> np.ndarray:
    """Gather (N, len(WINDOW_OFFSETS), F) temporal context windows cleanly with boundary clamping."""
    t_max = step_feats.shape[0] - 1
    offsets = np.asarray(WINDOW_OFFSETS, dtype=np.int64)
    tt = np.clip(t_indices[:, None] + offsets[None, :], 0, t_max)
    ss = s_indices[:, None]
    return step_feats[tt, ss]


def _train_stage1_model(
    prep: dict[str, object],
    time_mask: np.ndarray,
    epochs: int = 12,
    samples_per_epoch: int = 80_000,
    batch_size: int = 512,
    seed: int = 42,
) -> SensorAttentionDAE:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    pm25_raw: np.ndarray = prep["pm25_raw"]  # type: ignore[assignment]
    valid_mask: np.ndarray = prep["valid_mask"]  # type: ignore[assignment]
    st_mean: np.ndarray = prep["st_mean"]  # type: ignore[assignment]
    st_std: np.ndarray = prep["st_std"]  # type: ignore[assignment]

    pm_log_clean = np.log1p(np.clip(np.nan_to_num(pm25_raw, nan=0.0), 0.0, 900.0))
    y_z_clean = ((pm_log_clean - st_mean[None, :]) / st_std[None, :]).astype(np.float32)

    valid_train_mask = valid_mask & time_mask[:, None]
    valid_t, valid_s = np.where(valid_train_mask)

    probe_feats, _, _ = _build_per_station_features(pm25_raw, valid_mask, prep)
    in_features = probe_feats.shape[-1]

    model = SensorAttentionDAE(
        in_features=in_features,
        n_stations=pm25_raw.shape[1],
        n_tokens=len(WINDOW_OFFSETS),
        center_idx=CENTER_IDX,
        d_model=40,
        n_heads=4,
        d_ff=80,
        dropout=0.1,
    )
    assert model.parameter_count() < 50_000, f"Exceeded 50K params: {model.parameter_count()}"

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    huber = nn.SmoothL1Loss(reduction="none", beta=0.3)
    bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([8.0]))

    for epoch in range(epochs):
        corrupted_raw, obs_after_drop, eval_mask, spike_mask = _inject_realistic_outages_and_spikes(
            pm25_raw, valid_mask, rng=rng, mask_prob=0.15, spike_prob=0.05
        )
        step_feats, _, lin_z = _build_per_station_features(corrupted_raw, obs_after_drop, prep)

        # Sample balanced set focusing on masked gaps, injected spikes, and valid observed points
        gap_t, gap_s = np.where(eval_mask & time_mask[:, None])
        spk_t, spk_s = np.where(spike_mask & time_mask[:, None])
        n_keep = min(len(valid_t), samples_per_epoch // 2)
        pick_v = rng.choice(len(valid_t), size=n_keep, replace=False)

        sel_t = np.concatenate([gap_t, spk_t, valid_t[pick_v]])
        sel_s = np.concatenate([gap_s, spk_s, valid_s[pick_v]])
        perm = rng.permutation(len(sel_t))
        sel_t, sel_s = sel_t[perm], sel_s[perm]

        x_win = _gather_windows(step_feats, sel_t, sel_s)
        y_tgt = y_z_clean[sel_t, sel_s]
        lin_anc = lin_z[sel_t, sel_s]
        is_spk = spike_mask[sel_t, sel_s].astype(np.float32)
        is_obs = obs_after_drop[sel_t, sel_s].astype(np.float32)
        w_recon = (1.0 + 1.5 * eval_mask[sel_t, sel_s] + 1.5 * spike_mask[sel_t, sel_s]).astype(np.float32)

        ds = TensorDataset(
            torch.from_numpy(x_win),
            torch.from_numpy(sel_s.astype(np.int64)),
            torch.from_numpy(lin_anc),
            torch.from_numpy(y_tgt),
            torch.from_numpy(is_spk),
            torch.from_numpy(is_obs),
            torch.from_numpy(w_recon),
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
        model.train()
        total_loss = 0.0
        for bx, bs, banc, by, bspk, bobs, bw in loader:
            optimizer.zero_grad()
            z_hat, slogit = model(bx, bs, banc)
            l_rec = (huber(z_hat, by) * bw).sum() / bw.sum().clamp_min(1.0)
            l_spk = (bce(slogit, bspk) * bobs).sum() / bobs.sum().clamp_min(1.0)
            loss = l_rec + 0.35 * l_spk
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
        scheduler.step()
        if (epoch + 1) % 4 == 0 or epoch == 0:
            logger.info("Stage 1 Epoch %02d/%d | loss=%.4f", epoch + 1, epochs, total_loss / max(len(ds), 1))
    return model


def _predict_full_grid(
    model: SensorAttentionDAE,
    step_feats: np.ndarray,
    lin_z: np.ndarray,
    st_mean: np.ndarray,
    st_std: np.ndarray,
    eval_indices: tuple[np.ndarray, np.ndarray] | None = None,
    batch_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict reconstructed ug/m^3 and spike probabilities cleanly in batches."""
    t_len, s_len, _ = step_feats.shape
    model.eval()
    if eval_indices is None:
        tt, ss = np.meshgrid(np.arange(t_len), np.arange(s_len), indexing="ij")
        tt_flat = tt.ravel()
        ss_flat = ss.ravel()
    else:
        tt_flat, ss_flat = eval_indices

    z_preds = np.empty(len(tt_flat), dtype=np.float32)
    s_probs = np.empty(len(tt_flat), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(tt_flat), batch_size):
            end = min(len(tt_flat), start + batch_size)
            bt = tt_flat[start:end]
            bs = ss_flat[start:end]
            bx = torch.from_numpy(_gather_windows(step_feats, bt, bs))
            bst = torch.from_numpy(bs.astype(np.int64))
            banc = torch.from_numpy(lin_z[bt, bs])
            z_hat, slogit = model(bx, bst, banc)
            z_preds[start:end] = z_hat.numpy()
            s_probs[start:end] = torch.sigmoid(slogit).numpy()

    log_hat = np.clip(st_mean[ss_flat] + st_std[ss_flat] * z_preds, 0.0, np.log1p(900.0))
    ug_hat = np.expm1(log_hat)
    if eval_indices is None:
        return ug_hat.reshape(t_len, s_len), s_probs.reshape(t_len, s_len)
    return ug_hat, s_probs


def train_and_evaluate_stage1(city: str | None = None, epochs: int = 12) -> dict[str, object]:
    """Train Spatiotemporal Attention-DAE, evaluate vs linear interpolation, and save repaired Parquet."""
    cfg = get_airshed_config(city)
    panel = build_aligned_panel(city=cfg.city_name)
    stations = sorted(panel["station_id"].unique().tolist())
    timestamps = pd.DatetimeIndex(sorted(panel["timestamp_utc"].unique()))

    splits = list(rolling_origin_temporal_splits(timestamps, n_splits=3, test_days=45, embargo_hours=48))
    train_time_mask, test_time_mask, last_fold = splits[-1]

    prep_val = _prepare_panel_matrices(panel, stations, timestamps, train_time_mask=train_time_mask, city=cfg.city_name)
    val_model = _train_stage1_model(prep_val, time_mask=train_time_mask, epochs=epochs, seed=42)

    rng_eval = np.random.default_rng(2026)
    pm25_raw: np.ndarray = prep_val["pm25_raw"]  # type: ignore[assignment]
    valid_mask: np.ndarray = prep_val["valid_mask"]  # type: ignore[assignment]
    corrupted, obs_after_drop, eval_mask, spike_mask = _inject_realistic_outages_and_spikes(
        pm25_raw, valid_mask, rng=rng_eval, mask_prob=0.15, spike_prob=0.05
    )
    step_feats_val, lin_raw, lin_z = _build_per_station_features(corrupted, obs_after_drop, prep_val)

    eval_te = eval_mask & test_time_mask[:, None]
    et, es = np.where(eval_te)
    dae_ug_eval, _ = _predict_full_grid(
        val_model,
        step_feats_val,
        lin_z,
        prep_val["st_mean"],  # type: ignore[arg-type]
        prep_val["st_std"],  # type: ignore[arg-type]
        eval_indices=(et, es),
    )
    dae_rmse = rmse(pm25_raw[et, es], dae_ug_eval)
    lin_rmse = rmse(pm25_raw[et, es], lin_raw[et, es])
    rmse_reduction = (lin_rmse - dae_rmse) / max(lin_rmse, 1e-6)

    obs_te = obs_after_drop & test_time_mask[:, None]
    ot, os_idx = np.where(obs_te)
    _, spk_probs = _predict_full_grid(
        val_model,
        step_feats_val,
        lin_z,
        prep_val["st_mean"],  # type: ignore[arg-type]
        prep_val["st_std"],  # type: ignore[arg-type]
        eval_indices=(ot, os_idx),
    )
    s_f1 = spike_f1(spike_mask[ot, os_idx], spk_probs >= 0.5)

    logger.info(
        "Stage 1 Gate Check (fold %s..%s): DAE RMSE=%.2f vs Linear RMSE=%.2f (reduction=%.1f%%) | Spike F1=%.3f | Params=%d",
        last_fold.test_start.date(),
        last_fold.test_end.date(),
        dae_rmse,
        lin_rmse,
        100.0 * rmse_reduction,
        s_f1,
        val_model.parameter_count(),
    )

    # Train final production model on all valid observations and repair the full station panel
    all_time_mask = np.ones(len(timestamps), dtype=bool)
    prep_full = _prepare_panel_matrices(panel, stations, timestamps, train_time_mask=all_time_mask, city=cfg.city_name)
    prod_model = _train_stage1_model(prep_full, time_mask=all_time_mask, epochs=epochs, seed=101)

    full_clean_in = np.where(prep_full["valid_mask"], prep_full["pm25_raw"], np.nan)  # type: ignore[arg-type]
    step_full, _, lin_z_full = _build_per_station_features(
        full_clean_in,
        prep_full["valid_mask"],  # type: ignore[arg-type]
        prep_full,
    )
    full_hat_ug, full_spk_prob = _predict_full_grid(
        prod_model,
        step_full,
        lin_z_full,
        prep_full["st_mean"],  # type: ignore[arg-type]
        prep_full["st_std"],  # type: ignore[arg-type]
    )

    fault_mask: np.ndarray = prep_full["fault_mask"]  # type: ignore[assignment]
    pm25_raw_full: np.ndarray = prep_full["pm25_raw"]  # type: ignore[assignment]
    anomaly_score = np.where(fault_mask, 1.0, full_spk_prob)
    needs_repair = (~np.isfinite(pm25_raw_full)) | fault_mask | (full_spk_prob >= 0.65)
    pm25_cleaned = np.where(needs_repair, full_hat_ug, pm25_raw_full)

    idx_multi = pd.MultiIndex.from_product([timestamps, stations], names=["timestamp_utc", "station_id"])
    cleaned_long = pd.DataFrame(
        {
            "pm2_5_cleaned": pm25_cleaned.reshape(-1),
            "pm2_5_raw": pm25_raw_full.reshape(-1),
            "imputed_mask": needs_repair.reshape(-1),
            "anomaly_score": anomaly_score.reshape(-1),
        },
        index=idx_multi,
    ).reset_index()

    panel_out = panel.merge(cleaned_long, on=["timestamp_utc", "station_id"], how="left")
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)

    cleaned_path = cfg.processed_dir / "cleaned_stations.parquet"
    panel_out.to_parquet(cleaned_path, index=False)

    ckpt_path = cfg.artifacts_dir / "stage1_dae.pt"
    torch.save(
        {
            "state_dict": prod_model.state_dict(),
            "in_features": step_full.shape[-1],
            "stations": stations,
            "st_mean": prep_full["st_mean"],
            "st_std": prep_full["st_std"],
            "window_offsets": WINDOW_OFFSETS,
            "metrics": {
                "dae_rmse": dae_rmse,
                "linear_rmse": lin_rmse,
                "rmse_reduction": rmse_reduction,
                "spike_f1": s_f1,
                "param_count": prod_model.parameter_count(),
            },
        },
        ckpt_path,
    )
    return {
        "cleaned_path": cleaned_path,
        "checkpoint": ckpt_path,
        "dae_rmse": dae_rmse,
        "linear_rmse": lin_rmse,
        "rmse_reduction": rmse_reduction,
        "spike_f1": s_f1,
        "param_count": prod_model.parameter_count(),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--city", default=None)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    res = train_and_evaluate_stage1(city=args.city, epochs=args.epochs)
    print(res)
