# Airshed Fusion (`airshed-attribution`)

Prior-anchored 5-stage hybrid ML/physics engine for **urban air-pollution source attribution, policy simulation, and explainability** — running locally on a laptop CPU with open datasets (validated on the **Hyderabad 0.01° × 0.01° pilot airshed** and extensible across APnA/CPCB cities).

- **Suggested GitHub name:** `airshed-fusion` (or `airshed-attribution`)
- **Suggested GitHub description:** `Prior-anchored 5-stage hybrid ML/physics engine for urban air-pollution source attribution, policy simulation, and explainability (Hyderabad 0.01° pilot airshed, extensible to other cities).`
- **Topics:** `air-quality`, `source-attribution`, `bayesian-inference`, `xgboost`, `pytorch`, `shap`, `fastapi`, `geospatial`, `environmental-ml`, `india`

## Architecture Overview

1. **Ingestion & Priors (`ml/ingestion/`)**: Reconstructs $\text{PM}_{2.5} = \text{FPRM} + \text{PEC} + \text{POA}$ from UrbanEmissions 0.01° grids (12 sectors), fuses Climate TRACE India point sources and NASA FIRMS fire hotspots, and builds `data/processed/airshed_grid.parquet` plus hourly station/meteorology caches (`data/cache.sqlite`).
2. **Stage 1 — Sensor Repair (`ml/stage1_denoiser/`)**: 3-layer PyTorch Attention-DAE (<50K params) flagging stuck/drifting CPCB & OpenAQ feeds and imputing gaps.
3. **Stage 2 — Background Split (`ml/stage2_background/`)**: 48 h kinematic upwind back-trajectories + Concentration-Weighted Trajectory (CWT) + XGBoost separating regional drift from local urban increment.
4. **Stage 3 — Core Attribution (`ml/stage3_physics_bayes/`)**: Vectorized NumPy Gaussian/advection kernel + diurnal profiles + regularized L-BFGS-B Bayesian MAP solver for sector multipliers.
5. **Stage 4 — Fast Surrogate (`ml/stage4_surrogate/`)**: Per-sector XGBoost/LightGBM surrogates calibrated to WRF-CAMx / lab PMF baselines, powering interactive "what-if" policy sliders.
6. **Stage 5 — Explainability (`ml/stage5_explainability/`)**: `shap.TreeExplainer` top drivers + Laplace/bootstrap 90% credible intervals attached to Sankey links.
7. **Evaluation (`evaluation/`)**: Rolling-origin temporal splits, Leave-One-Station-Out (LOSO) spatial CV, Chang & Hanna metrics (FAC2, FB, NMSE, R, IOA, R²), and ablation benchmarks.
8. **Application (`backend/`, `frontend/`)**: FastAPI (`/api/attribute`, `/api/simulate`, `/api/health`) + React/TypeScript UI (Leaflet/Deck.gl + Apache ECharts Sankey).

## Quickstart (Week 1 Setup)

```powershell
# 1. Create and activate virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. Download pinned open datasets & build unified 1 km prior grid
python -m ml.ingestion.download_datasets
python -m ml.ingestion.load_priors
```

See [data/README.md](data/README.md) for exact dataset versions, citations, and SHA-256 checksums.
