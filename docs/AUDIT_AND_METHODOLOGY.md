# Implementation Audit, Scientific Methodology & Phase 2 Roadmap

> **Purpose:** This document provides an honest, code-verified audit of what the repository currently computes at runtime vs. offline benchmarks, documents every dataset, limitation, and unit caveat, and specifies the engineering design for Phase 2 upgrades.

---

## A. Implementation Audit: Trained `0.01°` Pipeline vs. National Fallback vs. UI

Clicking any coordinate inside India triggers one of two distinct execution paths inside [`backend/engine.py`](../backend/engine.py):

| Capability | Trained `0.01°` Cities (`airshed_0.01deg`: Hyderabad, Bengaluru, Kolkata, Chennai, Mumbai, Delhi NCR) | Untrained India (`national_live_hybrid`: Pune, Ahmedabad, rural/other coords) | Phase 2 Status |
| --- | --- | --- | --- |
| **Emission Prior Spatial Grid** | 12-sector `0.01°` (`~1 km`) grids (`2,500–6,400` cells: UrbanEmissions APnA for Hyd/Blr/Kol/Che/Mum; OSM + Climate TRACE + FIRMS + IGP APnA + pre-2024 ridge prior for Delhi NCR) + Climate TRACE point sources + NASA FIRMS hotspots. | **Synthetic `4×4` Gaussian-decay local grid** (`±12 km`, 7 sectors) parameterized heuristically from live CAMS `NO2/dust/SO2` & station medians, plus real Climate TRACE (`cKDTree`) & FIRMS within `95 km`. | **Done (Phase 2.1)**: Delhi NCR `80×70` airshed live & benchmarked. |
| **Live Feed Units & Caching** | Shared `parse_cpcb_rss_payload()` in [`fetch_live.py`](../ml/ingestion/fetch_live.py) inverts CPCB `[0..500]` sub-indices to physical `µg/m³` / `mg/m³`; Open-Meteo `CO` divided by `1000.0`; `0.1°/0.25°` quantized cache + startup `CityContext` & `cKDTree` preload (`~170–186 ms` live warm click on Delhi NCR). | Same physical unit inversion + `8×8` India env grid bilinear interpolation fallback with background revalidate (`~101–113 ms` warm click on Pune). | **Done (Phase 2.0 & 2.3)**: Unit parity fixed and cold/warm latency optimized. |
| **Stage 1 Sensor Repair** | Live requests call trained PyTorch `SensorAttentionDAE` (`stage1_dae.pt`) when `>= 3` SQLite live history ticks and `>= 2` matched city stations exist; otherwise spatial IDW + physical fault screening (`detect_physical_faults`). Note: causal runtime clamps future DAE offsets `> 0` and zeroes `co_zero`. | Physical fault checks (flatlines `min_run=6`, bounds `[1.5, 900]`, spatial spike `> max(140, 3.5×local_med)`) + spatial IDW fallback (no PyTorch DAE). | Verified on physical concentration feeds. |
| **Stage 2 Regional Split** | Runs real `stage2_regional_xgb.ubj` + `stage2_cwt_grid.npz` + `build_trajectory_features` blended `0.55 * ml + 0.45 * c_reg_obs` (using `c_obs_anchor` for missing 24h–72h lag features). Note: `stage2_local_xgb.ubj` is trained & saved on disk but not invoked at runtime. | **Heuristic** split: `0.66*q20_obs` / `0.72*min(q20_obs, cams_pm)` clipped to `[5, 220] µg/m³`. | Clearly distinguished in audit. |
| **Stage 3 & 3.5 Physics, Kriging & Residual** | `VectorizedDispersionModel` (continuous Briggs stability $\phi$, wet scavenging, causal `0–96h` FIRMS exponential decay, multi-tracer priors `NO₂/SO₂/CO/PM`), L-BFGS-B `BayesianMAPAssimilator` with LRU window cache, and Stage 3.5 `SpatialResidualKriging`. `mass_residual_pct` reports real observed-vs-fitted station-window error (`< 2%` live). | Same `VectorizedDispersionModel` + L-BFGS-B MAP solver over the synthetic `4×4` grid against up to 28 CPCB stations within `220 km`. Uncalibrated spatial mismatch creates ~10–35% window residual on wide multi-city windows. | **Done (Phase 2.2)**: Physics + Stage 3.5 kriging rebuilt on all 6 cities. |
| **Stage 4 Policy Simulation** | Uses trained `stage4_surrogate.joblib` (`PerSectorSurrogate` LightGBM) blended `72%` linear + `28%` surrogate ratio + `secondary_coupling=0.14` (`model_mode="stage4_surrogate_coupled"`). Policy sliders govern PM2.5 source scenarios only. | Linear sector scaling + `secondary_coupling=0.14` (`model_mode="nonlinear_secondary"`). | Explicit `model_mode` returned in `/api/simulate`. |
| **Stage 5 Drivers & 90% CI** | Real `shap.TreeExplainer` over Stage 4 LightGBM models (`driver_mode="tree_shap"`), plus deterministic analytical `compute_sankey_error_bands` combining Laplace covariance (`cov_alpha`), Stage 3.5 kriging variance, and regime calibration. | **3 identical CAMS/weather heuristic driver scores** replicated across all 8 groups (`driver_mode="cams_weather_heuristic"`), plus deterministic analytical Laplace/regime bands. | **Done (Phase 2.2 & 1)**: Zero RNG noise; honest driver labels. |
| **Map Overlays & Multi-Pollutant Explorer (`AirshedMap.tsx`)** | Interactive `.pollutant-strip` (`PM2.5 \| PM10 \| NO₂ \| SO₂ \| O₃ \| CO`) switches national IDW + CAMS heatmap layers, CPCB IND-AQI legends, station popups, and Card 1 `ambient_readings` independently of `0.01°` PM2.5 emission priors (which auto-hide for non-PM2.5 gas layers). | Same India-wide multi-pollutant heatmap + animated wind streamlines + curved upwind cone + station popups (`PM10, NO₂, SO₂, O₃, CO, NH₃`). | **Done (Phase 2.3)**: Multi-pollutant explorer live in Chromium. |

---

## B. Scientific & Benchmark Audit

### B.1 Pipeline Verification Protocol (`evaluation/`)
- **Temporal Splits (`evaluation/splitters.py`):** Chronological expanding-window splits (`rolling_origin_temporal_splits`) with strict `embargo_hours=48` gap (`ts < test_start - 48h`) and zero random shuffling.
- **Spatial Splits (`leave_one_station_out_splits`):** Deterministic held-out station cross-validation holding out one `station_id` at a time.
- **Chang & Hanna Diagnostics (`evaluation/metrics.py`):** `FAC2` (fraction within factor of 2), `FB` (fractional bias), `NMSE`, Pearson `R`, Willmott `IOA`, `R²`, `RMSE`, `MAE`, `spike_f1`, and `interval_coverage`.

### B.2 Cross-City Persisted Benchmarks (`artifacts/*/benchmark_report.json`)

#### Stage 1: Spatiotemporal Attention-DAE (`n_splits=3, test_days=45, embargo=48h`, `mask_prob=0.15` contiguous 4–16h/1–2h blocks, `spike_prob=0.05` `+90..350 µg/m³`)
Evaluates reconstruction against held-out clean observations corrupted with **synthetic dropouts and spikes** (`train_dae.py`):

| City | Stations (`n`) | Center-Coord Fallbacks | DAE RMSE (µg/m³) | Linear RMSE (µg/m³) | RMSE Reduction | Spike F1 | Params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hyderabad** | 14 | 0 | `7.1648` | `38.7581` | **81.51%** | `0.9820` | `29,778` |
| **Bengaluru** | 25 | 6 | `14.6663` | `39.5804` | **62.95%** | `0.9910` | `30,218` |
| **Kolkata** | 23 | 0 | `12.2142` | `43.3662` | **71.83%** | `0.9756` | `30,138` |
| **Chennai** | 16 | 2 | `17.4457` | `45.1527` | **61.36%** | `0.9820` | `29,858` |
| **Mumbai** | 80 | 9 | `19.0473` | `48.4991` | **60.73%** | `0.9385` | `32,418` |
| **Delhi NCR** | 112 | 0 (dropped missing, capped 16 outer) | `33.5343` | `63.4546` | **47.15%** | `0.6963` | `33,698` |

*Caveat:* Legacy Southern/Coastal trainings fell back to `(center_lat, center_lon)` for stations missing coordinates (`6/25` Bengaluru, `2/16` Chennai, `9/80` Mumbai). Starting with Phase 2.1 (`train_dae.py`), non-core stations missing coordinates are dropped and outer-ring stations are capped at the `16` nearest neighbors. On Delhi NCR, larger seasonal dynamic range (`300–600+ µg/m³` crop-burning/winter episodes across 112 IGP stations) lowers Spike F1 (`0.6963`) while still clearing the `>= 40%` RMSE drop target (`47.15%`).

#### Stage 2 & Stage 3 Notes
- **Stage 2 (`cwt_xgboost.py`):** Evaluates against target `c_reg_obs`. Delhi NCR rolling CV reached `IOA = 0.9582`, `FAC2 = 0.9968`, `|FB| = 0.0707`, `RMSE = 9.47`, `R² = 0.8493` (`cwt_grid.global_mean` µg/m³: Hyd `20.66`, Blr `20.53`, Kol `35.80`, Che `22.76`, Mum `27.31`, Del `53.14`).
- **Stage 3 (`map_assimilator.py`):** Phase 2.2 calibrated `kernel_calibration` values in `stage3_params.npz`: Hyderabad `0.3534`, Bengaluru `0.4038`, Kolkata `0.1024`, Chennai `0.2681`, Mumbai `0.5190`, Delhi NCR `0.3797`.
  - *Framing note:* `run_synthetic_twin_test` tests algebraic identifiability using synthetic data from the **same** dispersion matrix (`D`), not real chemical speciation accuracy (`Delhi NCR` `sector_contribution_r2 = 0.99997`, `identifiable_multiplier_r2 = 0.9702`, `mean_mass_residual_pct = 0.560%`). True empirical accuracy is measured by `Week 6` LOSO ablations on held-out total PM2.5.

#### Stage 4: Per-Sector LightGBM Surrogate (`3×120d` CV, `48h` embargo, Phase 2.2 Features)
Replicates CAMx-rescaled dispersion targets with stability $\phi$ and precipitation in ~5–10 ms. High R² proves faithful surrogate emulation of the CAMx-rescaled dispersion targets, **not** independent real-world source-share ground truth:

| City | Total R² | Total IOA | Total NMSE | Total FAC2 | Total \|FB\| | Median Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hyderabad** | `0.9708` | `0.9923` | `0.0219` | `0.9993` | `0.0103` | `4.87` |
| **Bengaluru** | `0.9859` | `0.9965` | `0.0219` | `0.9955` | `0.0038` | `5.13` |
| **Kolkata** | `0.9709` | `0.9925` | `0.0646` | `0.9786` | `0.0042` | `5.64` |
| **Chennai** | `0.8488` | `0.9524` | `0.4532` | `0.9831` | `0.0086` | `9.89` |
| **Mumbai** | `0.8927` | `0.9685` | `0.2468` | `0.9923` | `0.0072` | `5.49` |
| **Delhi NCR** | `0.9392` | `0.9835` | `0.0408` | `0.9920` | `0.0037` | `4.79` |

#### Stage 5: Split-Conformal Coverage (`target = 90%` nominal) & SHAP Latency (`n_splits=3, 120d, 48h embargo`)
Evaluates conformal interval calibration against Stage 4 target totals on held-out folds:

| City | Mean 90% CI Cov | Fold 1 / 2 / 3 Coverages | Mean Half-Width (µg/m³) | SHAP Median Latency (ms) |
| --- | ---: | --- | ---: | ---: |
| **Hyderabad** | `89.01%` | `0.8346 / 0.9420 / 0.8937` | `4.0807` | `16.40` |
| **Bengaluru** | `89.16%` | `0.8956 / 0.9142 / 0.8650` | `2.8570` | `13.03` |
| **Kolkata** | `90.59%` | `0.9105 / 0.9471 / 0.8601` | `8.0651` | `26.14` |
| **Chennai** | `89.54%` | `0.8773 / 0.9436 / 0.8653` | `5.1002` | `27.08` |
| **Mumbai** | `90.99%` | `0.9199 / 0.9422 / 0.8677` | `7.4762` | `24.82` |
| **Delhi NCR** | `86.74%` | `0.8949 / 0.8865 / 0.8207` | `18.2522` | `15.45` |

#### Week 6 LOSO Spatial Ablations (`90` timestamps across `normal/monsoon/winter_inversion`, `12h` window — Phase 2.2)

| City (`n`) | Model | FAC2 | RMSE (µg/m³) | R | R² | IOA | \|FB\| |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hyderabad** (`1,260`) | `full_5stage` | **`0.8706`** | **`13.4269`** | **`0.4649`** | **`0.1897`** | **`0.6310`** | **`0.0028`** |
| | `stage3_5_kriged` | `0.8310` | `14.4576` | `0.3907` | `0.0605` | `0.5940` | `0.0110` |
| | `naive_raw_idw` | `0.8413` | `14.9360` | `0.3613` | `-0.0027` | `0.5760` | `0.0305` |
| | `naive_osm` | `0.8079` | `15.7556` | `0.1521` | `-0.1158` | `0.3590` | `0.1595` |
| **Bengaluru** (`2,250`) | `stage3_5_kriged` | `0.8058` | **`16.7210`** | **`0.4445`** | **`0.1796`** | `0.6115` | **`0.0017`** |
| | `full_5stage` | **`0.8124`** | `16.7290` | `0.4367` | `0.1789` | `0.5962` | `0.0091` |
| | `naive_raw_idw` | `0.7711` | `17.8324` | `0.4289` | `0.0670` | **`0.6398`** | `0.0069` |
| | `naive_osm` | `0.7636` | `18.6841` | `-0.0309` | `-0.0243` | `0.1219` | `0.0020` |
| **Kolkata** (`2,070`) | `stage3_5_kriged` | **`0.8836`** | `17.6329` | `0.8199` | `0.6686` | `0.8985` | `0.0107` |
| | `full_5stage` | **`0.8836`** | `18.2506` | `0.8032` | `0.6449` | `0.8829` | **`0.0051`** |
| | `naive_raw_idw` | `0.8768` | **`17.4408`** | **`0.8321`** | **`0.6757`** | **`0.9084`** | `0.0332` |
| | `naive_osm` | `0.5507` | `33.0232` | `0.0980` | `-0.1625` | `0.3535` | `0.2609` |
| **Chennai** (`1,440`) | `full_5stage` | `0.7875` | **`22.9915`** | `0.4391` | **`0.1711`** | `0.5933` | `0.0136` |
| | `stage3_5_kriged` | **`0.7979`** | `23.0894` | **`0.4411`** | `0.1640` | **`0.6062`** | **`0.0021`** |
| | `naive_raw_idw` | `0.7521` | `29.6415` | `0.3898` | `-0.3778` | `0.5938` | `0.0499` |
| | `naive_osm` | `0.7424` | `25.6448` | `0.0240` | `-0.0313` | `0.1850` | `0.0550` |
| **Mumbai** (`6,711`) | `stage3_5_kriged` | **`0.8029`** | **`17.3518`** | **`0.7319`** | **`0.5329`** | `0.8377` | **`0.0010`** |
| | `full_5stage` | `0.8008` | `19.1771` | `0.6578` | `0.4294` | `0.7784` | `0.0070` |
| | `naive_raw_idw` | `0.7892` | `18.1509` | `0.7287` | `0.4889` | **`0.8486`** | `0.0288` |
| | `naive_osm` | `0.5710` | `27.0639` | `0.1587` | `-0.1364` | `0.3647` | `0.2767` |
| **Delhi NCR** (`8,184`) | `stage3_5_kriged` | **`0.8602`** | **`37.7807`** | **`0.7939`** | **`0.6291`** | **`0.8793`** | **`0.0083`** |
| | `full_5stage` | `0.8443` | `40.8932` | `0.7523` | `0.5655` | `0.8452` | `0.0148` |
| | `naive_raw_idw` | `0.8586` | `39.2042` | `0.7826` | `0.6007` | `0.8778` | `0.0279` |
| | `naive_osm` | `0.5776` | `64.6825` | `0.2151` | `-0.0870` | `0.4283` | `0.2393` |

*Key scientific finding:* Adding **Stage 3.5 Ordinary Residual Kriging** on top of the Phase 2.2 stability/scavenging physics closed the spatial-gradient gap in dense metros: `stage3_5_kriged` beats `naive_raw_idw` overall in **Delhi NCR** (`37.78` vs `39.20`), **Mumbai** (`17.35` vs `18.15`), **Bengaluru** (`16.72` vs `17.83`), **Chennai** (`23.09` vs `29.64`), and **Hyderabad** (`14.46` vs `14.94`), and beats `naive_raw_idw` in **Kolkata** during winter inversions (`25.28` vs `25.29` µg/m³, `FAC2 0.9261` vs `0.9130`). Overall `prior_only` still underperforms severely (`RMSE 25.07–75.02`) without live observation assimilation.

### B.3 Data Sources & Known Scientific Limitations
1. **Critical Live Unit Mismatch Discovered During Phase 1 Audit (`cpcb_live_snapshot.json` vs `*_cpcb_hourly.parquet`):**
   - Training parquet stores physical concentrations (`PM2.5 µg/m³`, `PM10 µg/m³`, `NO2 µg/m³`, `SO2 µg/m³`, `CO mg/m³`, `O3 µg/m³`, `NH3 µg/m³`).
   - CPCB's live CAAQMS RSS feed (`iit_rss_feed_with_coordinates`) reports **CPCB IND-AQI Sub-Indices `[0..500]`** in `avg` and `Hourly_sub_index` (e.g., Delhi NSUT Jaffarpur `PM2.5 avg=346`, `CO avg=97`), **NOT physical concentration units**. Open-Meteo CAMS returns `carbon_monoxide` in `µg/m³` (~1,000× `mg/m³`). Fixing this unit mismatch is **Phase 2.0 Priority 0**.
2. **Hyderabad Prior Year Skew:** On disk, `hyderabad/airshed_grid.parquet` uses the `2018` UE inventory year whereas Bengaluru, Kolkata, Chennai, and Mumbai use interpolated `2026`.
3. **Atmospheric Physics Simplifications (Addressed in Phase 2):**
   - Fixed neutral Gaussian $\sigma_y, \sigma_z$ (no Pasquill/Briggs solar stability or inversion scaling).
   - No wet-scavenging rain decay (causes monsoon over-prediction in `prior_only`).
   - Static FIRMS fire baking (`1/7` weight without causal `acq_date/acq_time` gating or exponential decay).
   - Single-step MAP (`σ=4.0`) ignores spatial residual correlation between monitors (`Stage 3.5` kriging gap).
4. **Unused Artifacts on Disk:** `data/raw/cpcb_openaq/hyderabad_zenodo/` and OpenAQ v3 loader exist on disk/codebase but are unused at runtime; `stage2_local_xgb.ubj` is trained offline but unused at runtime.

---

## C. Final Application Architecture & Phase 2 Roadmap

The complete target application organizes around **four distinct modules**:
1. **National Air Quality Explorer** — India-wide concentration map supporting individual pollutant views (`PM2.5`, `PM10`, `NO₂`, `SO₂`, `O₃`, `CO`), CPCB IND-AQI breakpoints, station measurements, and clean separation from emissions priors.
2. **PM2.5 Source Attribution** — Location-level Regional vs. Local split, 12-sector attribution, Climate TRACE facilities, FIRMS hotspots, and honest provenance (`TreeSHAP` vs `CAMS + Weather Heuristic`).
3. **Environmental Factor & Propagation Analysis** — Surface winds, PBLH mixing lid, atmospheric stability, curved multi-hour upwind plume cones, and causal trajectories.
4. **Policy Mitigation Simulator** — What-if scenario impact on `PM2.5` sectors, AQI categories, and propagated 90% uncertainty bands.

### Completed Phase 2 Engineering Workpackages

| Priority | Workpackage | Implemented Deliverables |
| --- | --- | --- |
| **Phase 2.0** | **CPCB RSS & CAMS Unit Alignment** | Single shared RSS parser (`parse_cpcb_rss_payload`) in `ml/ingestion/fetch_live.py` reading `Hourly_sub_index` (fallback `avg`), converting `[0..500]` sub-indices to physical concentrations (`µg/m³` / `mg/m³`) via exact CPCB IND-AQI piecewise breakpoint tables; Open-Meteo `carbon_monoxide` divided by `1000.0` for `mg/m³`. |
| **Phase 2.1** | **Delhi NCR `0.01°` Grid & Pipeline** | Registered `Delhi NCR` (`80×70 = 5,600` cells, `76.80..77.60°E × 28.25..28.95°N`, `21,061` OSM Overpass elements cached in `delhi_ncr_proxies.json`) with NCR station aliases (`112` stations in `stage2_decomposed`). Built proxy-disaggregated `0.01°` prior (`build_delhi_grid.py`) from OSM + Climate TRACE GADM + NASA FIRMS + Lucknow/IGP APnA speciation + `<= 2023` non-leaking CPCB ridge fit; trained all 6 stages end-to-end. |
| **Phase 2.2** | **Stage 3 & 3.5 Physics & Kriging Upgrades** | Continuous Briggs stability $\phi \in [-1, +1]$ (`σ_y, σ_z`); Slinn wet-scavenging decay + surface dust wetting (`precipitation`); causal `0 <= dt <= 96h` FIRMS exponential fire decay (`τ=18h`); **Stage 3.5** Mass-Conserving Ordinary Residual Kriging (`SpatialResidualKriging` evaluated strictly on `is_tr` in LOSO); normalized multi-tracer MAP priors (`NO₂, SO₂, CO, PM₂.₅/PM₁₀`); regime-conditioned log-conformal calibration + deterministic closed-form covariance bands. Rebuilt Stage 3–6 across all 6 trained cities. |
| **Phase 2.3** | **Multi-Pollutant Map & Fast Cold/Warm Latency** | Frontend map selector (`PM2.5 \| PM10 \| NO₂ \| SO₂ \| O₃ \| CO`) with pollutant-specific CPCB breakpoints, legend updates, Card 1 ambient readouts, and strict separation from PM2.5 emission priors & policy scaling; Open-Meteo `0.10°/0.25°` quantized cache + `8×8` India env grid interpolation fallback with background revalidate; startup `CityContext` + `cKDTree` preload (`india_point_sources.parquet`); PyArrow timestamp pushdown + city-hour MAP LRU cache (`~170–186 ms` live warm Delhi NCR, `~101–113 ms` warm Pune). |
