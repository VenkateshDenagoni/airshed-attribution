# Airshed Fusion (`airshed-attribution`)

Prior-anchored 5-stage hybrid ML/physics engine for **urban air-pollution source attribution, policy simulation, and explainability** across Indian cities — running locally on a laptop CPU with open datasets (**₹0 infrastructure cost · 0 API keys required**). Prebuilt and verified on **Hyderabad** and **Bengaluru** (`0.01° × 0.01°` airsheds), with an interactive **All-India Live Overview** (`~569+` CPCB monitoring stations across `~290` cities, Climate TRACE point sources, and NASA FIRMS VIIRS/MODIS fires).

- **Suggested GitHub name:** `airshed-attribution`
- **Suggested GitHub description:** `Prior-anchored 5-stage hybrid ML/physics engine for urban air-pollution source attribution, policy simulation, and explainability (Hyderabad 0.01° pilot airshed, extensible to other cities).`
- **Topics:** `air-quality`, `source-attribution`, `bayesian-inference`, `xgboost`, `pytorch`, `shap`, `fastapi`, `geospatial`, `environmental-ml`, `india`

---

## 5-Stage Pipeline Architecture

1. **Ingestion & Priors (`ml/ingestion/`, `ml/config.py`)**: Interpolates UrbanEmissions `0.01°` grids (`2018 -> 2030` to `2026`, 12 sectors, $\text{PM}_{2.5} = \text{FPRM} + \text{PEC} + \text{POA}$), fuses Climate TRACE India point sources and NASA FIRMS active fire detections, aligns CPCB city + outer-ring stations and Open-Meteo hourly/spatial meteorology, and caches live feeds in `data/cache.sqlite` (per-city isolation in `data/processed/{city}/` and `artifacts/{city}/`).
2. **Stage 1 — Sensor Repair (`ml/stage1_denoiser/`)**: LightGBM boundary-layer height (`pblh_filled`) imputer + 3-layer spatiotemporal PyTorch Attention-DAE flagging flatlines/spikes and imputing multi-hour sensor outages (`data/processed/{city}/cleaned_stations.parquet`).
3. **Stage 2 — Background Split (`ml/stage2_background/`)**: 48 h kinematic upwind back-trajectories + train-only CWT grid + XGBoost splitting regional drift (`C_regional`, anchored to city 15th percentile + upwind outer-ring stations) from local urban increment (`ΔC_local`).
4. **Stage 3 — Core Attribution (`ml/stage3_physics_bayes/`)**: Vectorized NumPy Gaussian-advection dispersion kernel + normalized IST diurnal curves + `L-BFGS-B` Bayesian MAP solver with NO₂/SO₂ chemical tracer soft-priors and Laplace posterior covariance.
5. **Stage 4 — Fast Surrogate (`ml/stage4_surrogate/`)**: Per-sector LightGBM surrogates calibrated to UrbanEmissions WRF-CAMx baselines (`APnA_50airsheds_PM25_Source_Apportionment_CAMxOutputs.csv`) + CPCB AQI mitigation simulator.
6. **Stage 5 — Explainability (`ml/stage5_explainability/`)**: Cached `shap.TreeExplainer` combined top-3 plain-English drivers + Monte Carlo Laplace covariance propagation & split-conformal 90% credible intervals attached to Sankey edges.
7. **Evaluation (`evaluation/`)**: Leak-free rolling-origin temporal CV (48 h embargo), Leave-One-Station-Out (LOSO) spatial CV, Chang & Hanna diagnostics, regime ablations, and parity/calibration plots.
8. **Application (`backend/`, `frontend/`)**: FastAPI serving `/api/india`, `/api/attribute`, `/api/simulate`, and `/api/health` to a React/TypeScript UI featuring an **All-India Live Map ↔ City 0.01° Airshed** toggle (Leaflet Canvas + dark-styled OpenStreetMap tiles, 1 km heat layer, facility/station/fire pins, directional wind vector, upwind plume cone) and tree-shaken Apache ECharts 3-tier dynamic Sankey + TreeSHAP tooltips + Stage 3-anchored Policy Sliders.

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
| **API + Test Suite** | FastAPI `TestClient` (`/api/india`, live cache, covariance bands) + unit/fallback suite | **28/28 tests passed**, `/api/attribute` & `/api/simulate` **< 500 ms** |

### Verified Multi-City Expansion: Bengaluru (`year=2026`, Laptop CPU)

| Stage / Check | Observed Result |
| --- | --- |
| **Stage 1 Attention-DAE** | **62.9% RMSE drop** vs. linear interpolation (`14.67` vs. `39.58 µg/m³`), Spike **F1 = 0.991**, `30,218` params |
| **Stage 2 Background Split** | Regional CV mean **IOA = 0.940**, **FAC2 = 1.000**, **\|FB\| = 0.058**, **RMSE = 2.62** |
| **Stage 3 Physics + MAP** | Synthetic sector **R² = 0.9998**, multiplier **R² = 0.968**, mass residual **0.223%**, LOSO **FAC2 = 0.817** |
| **Stage 4 Fast Surrogate** | Total CV mean **R² = 0.988**, **IOA = 0.997**, **NMSE = 0.0197**, **FAC2 = 0.997** |
| **Stage 5 Uncertainty** | Held-out conformal 90% CI fold coverages: **89.6%**, **91.4%**, **86.5%** |
| **Week 6 LOSO Ablation** | Full 5-Stage (`2,250` points): **FAC2 = 0.812**, **R = 0.435**, **RMSE = 16.76** (vs. Naive OSM **FAC2 = 0.764**, **RMSE = 18.68**; Prior-Only **FAC2 = 0.686**, **RMSE = 29.59**) |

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

### 2. Run Full ML Pipeline & Benchmarks (Single Command per City)
```powershell
# Builds downloads -> 2026 priors -> Stages 1..5 -> Week 6 Chang & Hanna diagnostics
python -m ml.pipeline --city Hyderabad --epochs 12
python -m ml.pipeline --city Bengaluru --epochs 10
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
