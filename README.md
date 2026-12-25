# India Airshed PM2.5 Source Attribution & Atmospheric Intelligence Engine

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab.svg)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688.svg)](backend/main.py)
[![React TypeScript](https://img.shields.io/badge/React%20%2B%20TypeScript-Vite-61dafb.svg)](frontend/package.json)

A **₹0-infrastructure, zero-API-key** local atmospheric ML and physics engine for real-time & historical PM2.5 source attribution, pollutant visualization, plume propagation tracking, and "what-if" policy mitigation simulation across India.

---

## Architecture: Two-Tier Resolution Across All of India

Clicking any coordinate inside India triggers sub-second source attribution via one of two explicitly labeled inference paths:

1. **Trained `0.01°` High-Resolution Airshed Cities (`airshed_0.01deg` · 6 Metros)**
   - **Prebuilt & verified:** **Hyderabad, Bengaluru, Kolkata, Chennai, Mumbai, Delhi NCR** (`~1 km` 12-sector inventories — UrbanEmissions APnA for the 5 coastal/southern metros and OSM + Climate TRACE + NASA FIRMS + IGP APnA ridge prior for Delhi NCR — plus CPCB multi-year hourly panels and Open-Meteo ERA5/live feeds).
   - Runs all 5 stages end-to-end plus Stage 3.5 spatial residual kriging: **Stage 1** PyTorch Spatiotemporal Attention-DAE sensor repair → **Stage 2** CWT + XGBoost regional drift split → **Stage 3** Vectorized Gaussian dispersion (Briggs stability, wet scavenging, causal FIRMS, multi-tracer priors) + L-BFGS-B Bayesian MAP → **Stage 3.5** Mass-Conserving Ordinary Residual Kriging → **Stage 4** Per-sector LightGBM surrogate coupled policy simulation → **Stage 5** Real **TreeSHAP** drivers + analytical Laplace + conformal 90% confidence intervals.
2. **National Live Hybrid Fallback (`national_live_hybrid` · Click Anywhere in India)**
   - Covers every other Indian coordinate (e.g., Pune, Ahmedabad, Patna, Jaipur — all live CPCB stations India-wide converted from IND-AQI sub-indices to physical concentrations).
   - Uses nearest live/repaired CPCB stations, Open-Meteo CAMS + 8×8 wind/pollutant grid (`CO` aligned to `mg/m³`), Climate TRACE point sources, NASA FIRMS fire hotspots, a synthetic CAMS-anchored `4×4` dispersion kernel (`driver_mode="cams_weather_heuristic"`), and UI labels clearly distinguishing **Weather & CAMS Drivers (Heuristic)** from **TreeSHAP + 90% CI**.

> Full implementation transparency, per-city evaluation metrics, limitations, and Phase 2 specifications live in **[docs/AUDIT_AND_METHODOLOGY.md](docs/AUDIT_AND_METHODOLOGY.md)**.

---

## Verified 6-City Benchmark Summary

All benchmarks use strictly chronological rolling-origin temporal splits (`48 h` embargo) and deterministic leave-one-station-out (LOSO) spatial cross-validation on multi-year CPCB + Open-Meteo ERA5 datasets (`evaluation/` + `artifacts/*/benchmark_report.json`):

| City | `0.01°` Grid Cells | Stations (`n`) | Stage 1 DAE RMSE Drop | Stage 1 Spike F1 | Stage 4 Surrogate R² | Stage 5 90% CI Cov | Week 6 LOSO `full_5stage` RMSE | Week 6 LOSO `stage3_5_kriged` RMSE (vs `naive_raw_idw` / `naive_osm`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Hyderabad** | 3,600 (`60×60`) | 14 | **81.51%** (`38.76 → 7.16`) | 0.9820 | 0.9708 | 89.01% | **13.43** (`FAC2 0.871`) | `14.46` (vs `14.94` / `15.76`) |
| **Bengaluru** | 3,600 (`60×60`) | 25 | **62.95%** (`39.58 → 14.67`) | 0.9910 | 0.9859 | 89.16% | `16.73` (`FAC2 0.812`) | **`16.72`** (vs `17.83` / `18.68`) |
| **Kolkata** | 3,600 (`60×60`) | 23 | **71.83%** (`43.37 → 12.21`) | 0.9756 | 0.9709 | 90.59% | `18.25` (`FAC2 0.884`) | **`17.63`** (vs `17.44` / `33.02`) |
| **Chennai** | 2,500 (`50×50`) | 16 | **61.36%** (`45.15 → 17.45`) | 0.9820 | 0.8488 | 89.54% | **`22.99`** (`FAC2 0.788`) | `23.09` (vs `29.64` / `25.64`) |
| **Mumbai** | 6,400 (`80×80`) | 80 | **60.73%** (`48.50 → 19.05`) | 0.9385 | 0.8927 | 90.99% | `19.18` (`FAC2 0.801`) | **`17.35`** (vs `18.15` / `27.06`) |
| **Delhi NCR** | 5,600 (`80×70`) | 112 | **47.15%** (`63.45 → 33.53`) | 0.6963 | 0.9392 | 86.74% | `40.89` (`FAC2 0.844`) | **`37.78`** (vs `39.20` / `64.68`) |

*Methodology note: Stage 1 evaluates injected dropouts/spikes; Stage 4/5 metrics evaluate fidelity/calibration against the CAMx-rescaled physical prior targets (not independent chemical speciation measurements); Week 6 evaluates held-out CPCB station total PM2.5 (`Stage 3.5` kriging beats raw neighbor IDW overall in Bengaluru, Chennai, Mumbai, and Delhi NCR, and beats IDW in Kolkata during winter inversions: `25.28` vs `25.29` µg/m³). See [docs/AUDIT_AND_METHODOLOGY.md](docs/AUDIT_AND_METHODOLOGY.md).*

---

## Core UI & API Capabilities

- **Interactive India Map (`AirshedMap.tsx`)**: Continuous IDW + CAMS India-wide multi-pollutant explorer (`PM2.5 | PM10 | NO₂ | SO₂ | O₃ | CO`) clipped to `indiaBoundary.json`, pollutant-specific CPCB IND-AQI heatmap legends, animated 120-particle live wind streamlines, curved multi-hour upwind plume cone (`outer/mid/core`), CPCB stations with multi-pollutant popups, Climate TRACE point sources, NASA FIRMS causal fire hotspots (`0–96 h`), explicit `0.01° Prior (t/yr)` city glow toggle, and 24-hour historical timeline scrubber.
- **Dynamic Sankey & Inspector (`SankeyFlow.tsx`, `ShapTooltip.tsx`)**: `Regional + 7 Local Sectors → Primary Fine PM / Black Carbon / Organic PM / Secondary Aerosols → Total Area AQI`, with `90% CI (±%)` bands, upwind culprits, and explicit provenance labels (**TreeSHAP + 90% CI** vs **CAMS + Meteo · 90% CI**).
- **Policy Mitigation Simulator (`PolicySliders.tsx`)**: Real-time sliders for `Transport`, `Industry`, `Road & Soil Dust`, `Waste Burning`, `DG Sets`, `Residential`, and `Brick Kilns`, with stage4 LightGBM-coupled simulation on trained metros and fast non-linear secondary estimation nationwide.
- **Endpoints (`backend/main.py`)**: `GET /api/india`, `GET /api/health`, `GET /api/attribute`, `POST /api/simulate`.

---

## Quick Start (Local Development)

### 1. Backend & ML Environment (Python 3.11+)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend UI (React + TypeScript + Vite)
```powershell
Set-Location frontend
npm install
npm run dev
```
Open **`http://localhost:5173/`** in your browser (Vite proxies `/api/*` to `http://127.0.0.1:8000`).

### 3. Build / Re-train Any Trained City Pipeline
```powershell
.\.venv\Scripts\python.exe -m ml.pipeline --city Hyderabad
.\.venv\Scripts\python.exe -m ml.pipeline --city Bengaluru --year 2026
```

### 4. Tests & Linting
```powershell
.\.venv\Scripts\ruff.exe check ml evaluation backend tests
.\.venv\Scripts\pytest.exe -v
Set-Location frontend; npm run build
```

---

## Project Layout

- `ml/ingestion/` — dataset downloaders (`download_datasets.py`), prior loaders (`load_priors.py`), live CPCB / Open-Meteo / FIRMS fetchers & SQLite cache (`fetch_live.py`)
- `ml/stage1_denoiser/` — PyTorch Spatiotemporal Attention-DAE (`dae_model.py`, `train_dae.py`)
- `ml/stage2_background/` — 48 h kinematic back-trajectories (`back_trajectory.py`) & CWT + XGBoost (`cwt_xgboost.py`)
- `ml/stage3_physics_bayes/` — diurnal profiles (`diurnal_profiles.py`), vectorized Gaussian kernel (`dispersion_kernel.py`), L-BFGS-B Bayesian MAP assimilator (`map_assimilator.py`)
- `ml/stage4_surrogate/` — CAMx-rescaled LightGBM per-sector surrogate (`pmf_surrogate.py`) & policy scenario engine (`scenario_engine.py`)
- `ml/stage5_explainability/` — TreeSHAP explainer (`shap_explainer.py`) & Laplace + split-conformal intervals (`uncertainty.py`)
- `evaluation/` — temporal/LOSO splitters, Chang & Hanna metrics, multi-regime ablations, and `benchmark_report.py`
- `backend/` — FastAPI server (`main.py`, `schemas.py`, `engine.py`)
- `frontend/` — React + TypeScript + Leaflet + Apache ECharts SPA
- `docs/` — technical audits, scientific caveats, and Phase 2 specifications
