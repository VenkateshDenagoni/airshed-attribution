# Airshed Fusion (`airshed-attribution`)

Prior-anchored 5-stage hybrid ML/physics engine for **urban air-pollution source attribution, policy simulation, and explainability** — running locally on a laptop CPU with open datasets (validated on the **Hyderabad 0.01° × 0.01° pilot airshed** and extensible across APnA/CPCB cities via `ml/config.py`).

- **Suggested GitHub name:** `airshed-attribution`
- **Suggested GitHub description:** `Prior-anchored 5-stage hybrid ML/physics engine for urban air-pollution source attribution, policy simulation, and explainability (Hyderabad 0.01° pilot airshed, extensible to other cities).`
- **Topics:** `air-quality`, `source-attribution`, `bayesian-inference`, `xgboost`, `pytorch`, `shap`, `fastapi`, `geospatial`, `environmental-ml`, `india`

---

## 5-Stage Pipeline Architecture

1. **Ingestion & Priors (`ml/ingestion/`, `ml/config.py`)**: Reconstructs $\text{PM}_{2.5} = \text{FPRM} + \text{PEC} + \text{POA}$ from UrbanEmissions 0.01° grids (12 sectors), fuses Climate TRACE India point sources and NASA FIRMS active fire detections, aligns CPCB/Open-Meteo hourly series, and caches live feeds in `data/cache.sqlite`.
2. **Stage 1 — Sensor Repair (`ml/stage1_denoiser/`)**: 3-layer spatiotemporal PyTorch Attention-DAE (`29,778` parameters) flagging flatlines/spikes and imputing multi-hour sensor outages (`data/processed/cleaned_stations.parquet`).
3. **Stage 2 — Background Split (`ml/stage2_background/`)**: 48 h kinematic upwind back-trajectories + train-only CWT grid + XGBoost splitting regional drift (`C_regional`) from local urban increment (`ΔC_local`).
4. **Stage 3 — Core Attribution (`ml/stage3_physics_bayes/`)**: Vectorized NumPy Gaussian-advection dispersion kernel + normalized IST diurnal curves + `L-BFGS-B` Bayesian MAP solver with Laplace posterior covariance.
5. **Stage 4 — Fast Surrogate (`ml/stage4_surrogate/`)**: Per-sector LightGBM surrogates calibrated to UrbanEmissions WRF-CAMx baselines (`APnA_50airsheds_PM25_Source_Apportionment_CAMxOutputs.csv`) + CPCB AQI mitigation simulator.
6. **Stage 5 — Explainability (`ml/stage5_explainability/`)**: Cached `shap.TreeExplainer` top-3 plain-English drivers + Monte Carlo / split-conformal 90% credible intervals attached to Sankey edges.
7. **Evaluation (`evaluation/`)**: Leak-free rolling-origin temporal CV (48 h embargo), 14-station Leave-One-Station-Out (LOSO) spatial CV, Chang & Hanna diagnostics, regime ablations, and parity/calibration plots.
8. **Application (`backend/`, `frontend/`)**: FastAPI serving `/api/attribute`, `/api/simulate`, and `/api/health` to a React/TypeScript UI with Leaflet (1 km heat layer, facility/station/fire pins, wind vector, upwind plume cone) and Apache ECharts (3-tier dynamic Sankey + SHAP hover tooltips + What-If sliders).

---

## Verified Benchmark Results (Hyderabad Pilot, Laptop CPU)

| Stage / Check | Evaluation Protocol | Observed Result |
| --- | --- | --- |
| **Stage 1 Attention-DAE** | Rolling-origin (`2026-11-01..2026-12-16`, 15% multi-hour outages + spikes) | **81.5% RMSE drop** vs. linear interpolation (`7.16` vs. `38.76 µg/m³`), Spike **F1 = 0.982**, `29,778` params |
| **Stage 2 Background Split** | 3 × 120-day seasonal rolling-origin folds (48 h embargo) | Regional **IOA = 0.882**, **FAC2 = 0.992**, **\|FB\| = 0.042**; Total **IOA = 0.879**, **FAC2 = 0.964** |
| **Stage 3 Physics + MAP** | 40 Synthetic Twin scenarios + 14-station LOSO CV | Synthetic sector **R² = 0.999** (multiplier R² = `0.907`), mass residual **0.71%**, LOSO **FAC2 = 0.859**, **39.6 ms** median |
| **Stage 4 Fast Surrogate** | 3 × 120-day seasonal rolling-origin folds vs. CAMx-calibrated CTM | Total **R² = 0.978**, **IOA = 0.994**, **NMSE = 0.0182**, **4.9–8.4 ms** query latency |
| **Stage 5 Uncertainty + SHAP** | Strict 3-way out-of-sample conformal calibration + TreeSHAP | Empirical 90% CI coverage = **89.01%** (`0.835`, `0.942`, `0.894`), SHAP median **16.4 ms** |
| **Week 6 LOSO Ablation** | `1,260` LOSO points across Normal / Monsoon / Winter-Inversion | Full 5-Stage **FAC2 = 0.870**, **R = 0.461**, **IOA = 0.629**, **\|FB\| = 0.0004**, **RMSE = 13.48** (vs. Naive OLS `FAC2 = 0.808`, `R = 0.152`, `IOA = 0.359`, `RMSE = 15.76`; Prior-Only `FAC2 = 0.795`, `RMSE = 25.46`) |
| **API + Test Suite** | FastAPI `TestClient` + unit/fallback suite | **25/25 tests passed**, `/api/attribute` & `/api/simulate` **< 500 ms** |

---

## Quickstart

### 1. Environment & Data Acquisition
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Download & verify open datasets (or switch city via $env:AIRSHED_CITY="Bengaluru")
python -m ml.ingestion.download_datasets
python -m ml.ingestion.load_priors
```

### 2. Run Full ML Pipeline & Benchmarks
```powershell
python -m ml.stage1_denoiser.train_dae
python -m ml.stage2_background.cwt_xgboost
python -m ml.stage3_physics_bayes.map_assimilator
python -m ml.stage4_surrogate.pmf_surrogate
python -m evaluation.benchmark_report
```

### 3. Launch API & Dashboard
```powershell
# Terminal 1: FastAPI backend (port 8000)
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2: React/TypeScript UI (port 5173, proxies /api -> :8000)
cd frontend
npm install
npm run dev
```

Or run `pytest -v` and `ruff check ml evaluation backend tests` to validate all modules.

---

## Dataset Citations & Provenance

- **UrbanEmissions.Info (2026):** *APnA Gridded Emission Inventories for Indian Cities (`v2026.3`, 0.01° × 0.01°)* & *50-City WRF-CAMx Source Apportionment Outputs* (`https://doi.org/10.5281/zenodo.6919069`).
- **Climate TRACE / HDX:** *India Greenhouse Gas and Air Pollutant Emissions (`ind_pm2_5_source.csv`)* (`https://data.humdata.org/dataset/ind-climate-trace`).
- **CPCB / TSPCB via `india-cpcb-aqi` & Live RSS Feed:** Continuous hourly monitoring records (`2022–2026 UTC`) across 14 Hyderabad stations (`https://github.com/Vonter/india-cpcb-aqi` & `https://airquality.cpcb.gov.in/caaqms/iit_rss_feed_with_coordinates`).
- **Open-Meteo Historical Weather & Forecast API:** Hourly ERA5/IFS surface meteorology and boundary-layer height (`https://archive-api.open-meteo.com/v1/archive`).
- **NASA LANCE FIRMS:** Active fire detections (VIIRS NOAA-20 C2 & MODIS C6.1 7-day South Asia NRT feeds, `https://firms.modaps.eosdis.nasa.gov/active_fire/`).
- **Zenodo Hyderabad Air Quality Archive (`18673989`):** Historical city-level CAMS archive (`https://doi.org/10.5281/zenodo.18673989`).

See [data/README.md](data/README.md) for verified SHA-256 checksums and audit notes.
