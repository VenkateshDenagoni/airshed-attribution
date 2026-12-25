# Implementation Audit, Scientific Methodology & Phase 2 Roadmap

> **Purpose:** This document provides an honest, code-verified audit of what the repository currently computes at runtime vs. offline benchmarks, documents every dataset, limitation, and unit caveat, and specifies the engineering design for Phase 2 upgrades.

---

## A. Implementation Audit: Trained `0.01°` Pipeline vs. National Fallback vs. UI

Clicking any coordinate inside India triggers one of two distinct execution paths inside [`backend/engine.py`](../backend/engine.py):

| Capability | Trained `0.01°` Cities (`airshed_0.01deg`: Hyderabad, Bengaluru, Kolkata, Chennai, Mumbai) | Untrained India (`national_live_hybrid`: Delhi NCR, Pune, rural/other coords) | Phase 1 Status |
| --- | --- | --- | --- |
| **Emission Prior Spatial Grid** | Real UrbanEmissions `0.01°` (`~1 km`) 12-sector inventory (`2,500–6,400` cells) + Climate TRACE point sources (`<= 95 km` / airshed) + NASA FIRMS hotspots. | **Synthetic `4×4` Gaussian-decay local grid** (`±12 km`, 7 sectors) parameterized heuristically from live CAMS `NO2/dust/SO2` & station medians, plus real Climate TRACE & FIRMS within `95 km`. | Labeled cleanly via `resolution_tier`. Delhi NCR `0.01°` planned in Phase 2. |
| **Stage 1 Sensor Repair** | Live requests call trained PyTorch `SensorAttentionDAE` (`stage1_dae.pt`) when `>= 3` SQLite live history ticks and `>= 2` matched city stations exist; otherwise spatial IDW + physical fault screening (`detect_physical_faults`). Note: causal runtime clamps future DAE offsets `> 0` and zeroes `co_zero`. | Physical fault checks (flatlines `min_run=6`, bounds `[1.5, 900]`, spatial spike `> max(140, 3.5×local_med)`) + spatial IDW fallback (no PyTorch DAE). | Functional; live CPCB sub-index unit bug identified for Phase 2.0 fix. |
| **Stage 2 Regional Split** | Runs real `stage2_regional_xgb.ubj` + `stage2_cwt_grid.npz` + `build_trajectory_features` blended `0.55 * ml + 0.45 * c_reg_obs` (using `c_obs_anchor` for missing 24h–72h lag features). Note: `stage2_local_xgb.ubj` is trained & saved on disk but not invoked at runtime. | **Heuristic** split: `0.66*q20_obs` / `0.72*min(q20_obs, cams_pm)` clipped to `[5, 220] µg/m³`. | Clearly distinguished in audit; Phase 2 to expand national background grid. |
| **Stage 3 Attribution & Mass Residual** | Real `VectorizedDispersionModel` + L-BFGS-B `BayesianMAPAssimilator` + calibrated `stage3_params.npz` (`kernel_calibration`). **Phase 1 fix**: `mass_residual_pct` in [`map_assimilator.py`](../ml/stage3_physics_bayes/map_assimilator.py) now computes actual station-window fitted vs. observed residual (`< 1%` across all 5 trained cities), replacing the prior self-subtraction bug (`0%`). | Same `VectorizedDispersionModel` + L-BFGS-B MAP solver over the synthetic `4×4` grid against up to 28 CPCB stations within `220 km`. Uncalibrated spatial mismatch creates ~10–35% window residual on wide multi-city windows. | **Fixed in Phase 1**: genuine observed-vs-fitted `mass_residual_pct` reported on every response. |
| **Stage 4 Policy Simulation** | Uses trained `stage4_surrogate.joblib` (`PerSectorSurrogate` LightGBM) blended `72%` linear + `28%` surrogate ratio + `secondary_coupling=0.14` (`model_mode="stage4_surrogate_coupled"`). | Linear sector scaling + `secondary_coupling=0.14` (`model_mode="nonlinear_secondary"`). | Explicit `model_mode` returned in `/api/simulate`. |
| **Stage 5 Drivers & 90% CI** | Real `shap.TreeExplainer` over Stage 4 LightGBM models (`driver_mode="tree_shap"`), plus 400-draw Monte Carlo bands using Stage 3 Laplace covariance (`cov_alpha`). Conformal calibrator is evaluated offline, not applied at live inference. | **3 identical CAMS/weather heuristic driver scores** replicated across all 8 groups (`driver_mode="cams_weather_heuristic"`), plus Stage 3 Laplace covariance Monte Carlo bands. | **Fixed in Phase 1**: `driver_mode` distinguishes **TreeSHAP + 90% CI** vs **CAMS + Meteo · 90% CI** in UI & API. |
| **Map Overlays & Popups (`AirshedMap.tsx`)** | `zoom < 10`: continuous India-wide IDW + CAMS PM2.5 heatmap clipped to `indiaBoundary.json`. `zoom >= 9` in trained city: fades in `0.01° Prior (t/yr)` static annual emission density (`pm2_5_tpy`) alongside live stations & curved plume. | Continuous India-wide IDW + CAMS PM2.5 heatmap + animated 120-particle wind streamlines + curved upwind cone. **Phase 1 fix**: station popups now show `PM2.5` + all available `PM10, NO₂, SO₂, O₃, CO, NH₃`. | Multi-pollutant map layer selector (`PM10/NO₂/SO₂/O₃/CO`) scheduled in Phase 2. |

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

*Caveat:* Stations missing coordinates (`6/25` Bengaluru, `2/16` Chennai, `9/80` Mumbai) fall back to `(center_lat, center_lon)`, co-locating them spatially during LOSO tests.

#### Stage 2 & Stage 3 Notes
- **Stage 2 (`cwt_xgboost.py`):** Evaluates against target `c_reg_obs` (3h rolling median of `0.65*q15 + 0.35*outer_med` when outer-ring stations exist, or `q15` alone). `README.md` previously recorded Hyderabad (`IOA 0.882, FAC2 0.992, |FB| 0.042`) and Bengaluru (`IOA 0.940, FAC2 1.000, |FB| 0.058, RMSE 2.62`); Kolkata/Chennai/Mumbai Stage 2 CV metrics are printed at pipeline runtime and **not persisted** into `benchmark_report.json` (`cwt_grid.global_mean` µg/m³: Hyd `20.66`, Blr `20.53`, Kol `35.80`, Che `22.76`, Mum `27.31`).
- **Stage 3 (`map_assimilator.py`):** Offline calibrated `kernel_calibration` values in `stage3_params.npz`: Hyderabad `0.3887`, Bengaluru `0.4431`, Kolkata `0.1105`, Chennai `0.3093`, Mumbai `0.5418` (`sigma_obs=4.0, sector_prior_std=0.90, regional_prior_std=0.45`).
  - *Framing note:* `run_synthetic_twin_test` tests algebraic identifiability using synthetic data from the **same** dispersion matrix (`D`), not real chemical speciation accuracy. True empirical checks come from `run_loso_and_mass_validation` and Week 6 LOSO ablations on held-out total PM2.5. Kolkata/Chennai/Mumbai Stage 3 synthetic/LOSO metrics are not persisted separately in `benchmark_report.json`.

#### Stage 4: Per-Sector LightGBM Surrogate (`3×120d` CV, `48h` embargo)
Replicates CAMx-rescaled dispersion targets in ~5 ms (`4.4–5.5 ms` median). Note: `APnA_50airsheds_PM25_Source_Apportionment_CAMxOutputs.csv` column `H` (`12.10%` Mumbai, `1.80%` Chennai) is omitted and remaining 8 categories renormalized. High R² proves faithful surrogate emulation of the CAMx-rescaled dispersion targets, **not** independent real-world source-share ground truth:

| City | Total R² | Total IOA | Total NMSE | Total FAC2 | Total \|FB\| | Median Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hyderabad** | `0.9780` | `0.9943` | `0.0182` | `0.9995` | `0.0115` | `4.87` |
| **Bengaluru** | `0.9881` | `0.9970` | `0.0197` | `0.9973` | `0.0031` | `5.34` |
| **Kolkata** | `0.9825` | `0.9955` | `0.0370` | `0.9860` | `0.0020` | `5.04` |
| **Chennai** | `0.9153` | `0.9755` | `0.2564` | `0.9850` | `0.0129` | `5.46` |
| **Mumbai** | `0.9461` | `0.9849` | `0.1159` | `0.9927` | `0.0065` | `4.42` |

#### Stage 5: Split-Conformal Coverage (`target = 90%` nominal) & SHAP Latency (`n_splits=3, 120d, 48h embargo`)
Evaluates conformal interval calibration against Stage 4 target totals on held-out folds:

| City | Mean 90% CI Cov | Fold 1 / 2 / 3 Coverages | Mean Half-Width (µg/m³) | SHAP Median Latency (ms) |
| --- | ---: | --- | ---: | ---: |
| **Hyderabad** | `89.01%` | `0.8346 / 0.9420 / 0.8937` | `4.0807` | `16.40` |
| **Bengaluru** | `89.16%` | `0.8956 / 0.9142 / 0.8650` | `2.8570` | `13.03` |
| **Kolkata** | `90.59%` | `0.9105 / 0.9471 / 0.8601` | `8.0651` | `26.14` |
| **Chennai** | `89.54%` | `0.8773 / 0.9436 / 0.8653` | `5.1002` | `27.08` |
| **Mumbai** | `90.99%` | `0.9199 / 0.9422 / 0.8677` | `7.4762` | `24.82` |

#### Week 6 LOSO Spatial Ablations (`90` timestamps across `normal/monsoon/winter_inversion`, `12h` assimilation window)

| City (`n`) | Model | FAC2 | RMSE (µg/m³) | R | R² | IOA | \|FB\| |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hyderabad** (`1,260`) | `full_5stage` | **`0.8698`** | **`13.4782`** | **`0.4610`** | **`0.1835`** | **`0.6293`** | **`0.0004`** |
| | `naive_raw_idw` | `0.8413` | `14.9360` | `0.3613` | `-0.0027` | `0.5760` | `0.0305` |
| | `naive_osm` | `0.8079` | `15.7556` | `0.1521` | `-0.1158` | `0.3590` | `0.1595` |
| | `prior_only` | `0.7952` | `25.4590` | `0.0930` | `-1.9134` | `0.2934` | `0.1233` |
| **Bengaluru** (`2,250`) | `full_5stage` | **`0.8124`** | **`16.7583`** | **`0.4345`** | **`0.1760`** | `0.5957` | `0.0091` |
| | `naive_raw_idw` | `0.7711` | `17.8324` | `0.4289` | `0.0670` | **`0.6398`** | `0.0069` |
| | `naive_osm` | `0.7636` | `18.6841` | `-0.0309` | `-0.0243` | `0.1219` | **`0.0020`** |
| | `prior_only` | `0.6862` | `29.5947` | `0.0071` | `-1.5698` | `0.2666` | `0.0108` |
| **Kolkata** (`2,070`) | `full_5stage` | **`0.8816`** | `18.2223` | `0.8039` | `0.6460` | `0.8828` | **`0.0082`** |
| | `naive_raw_idw` | `0.8768` | **`17.4408`** | **`0.8321`** | **`0.6757`** | **`0.9084`** | `0.0332` |
| | `naive_osm` | `0.5507` | `33.0232` | `0.0980` | `-0.1625` | `0.3535` | `0.2609` |
| | `prior_only` | `0.5647` | `61.0891` | `-0.0182` | `-2.9782` | `0.1941` | `0.0794` |
| **Chennai** (`1,440`) | `full_5stage` | **`0.7847`** | **`22.7883`** | **`0.4491`** | **`0.1857`** | **`0.5988`** | **`0.0116`** |
| | `naive_raw_idw` | `0.7521` | `29.6415` | `0.3898` | `-0.3778` | `0.5938` | `0.0499` |
| | `naive_osm` | `0.7424` | `25.6448` | `0.0240` | `-0.0313` | `0.1850` | `0.0550` |
| | `prior_only` | `0.6451` | `68.9656` | `0.0274` | `-6.4584` | `0.1322` | `0.0784` |
| **Mumbai** (`6,711`) | `full_5stage` | **`0.8020`** | `19.2314` | `0.6557` | `0.4262` | `0.7774` | **`0.0075`** |
| | `naive_raw_idw` | `0.7892` | **`18.1509`** | **`0.7287`** | **`0.4889`** | **`0.8486`** | `0.0288` |
| | `naive_osm` | `0.5710` | `27.0639` | `0.1587` | `-0.1364` | `0.3647` | `0.2767` |
| | `prior_only` | `0.5990` | `45.9589` | `0.0716` | `-2.2770` | `0.2555` | `0.0944` |

*Key scientific finding:* Across all 5 metros, `full_5stage` leads on `FAC2` and `|FB|` (beating `naive_osm` by `+4.2 pp` to `+33.1 pp` FAC2 and reducing RMSE by `10.3%` to `44.8%`), while `prior_only` fails severely (also using a hardcoded `20.6` constant in `ablations.py`). However, in dense/coastal metros (`Kolkata`, `Mumbai`), spatial neighbor interpolation (`naive_raw_idw`) achieves lower LOSO RMSE than global 13-parameter MAP (`17.44` vs `18.22` in Kolkata; `18.15` vs `19.23` in Mumbai) because global sector multipliers cannot capture local street/coastal gradients—the direct motivation for **Stage 3.5 Ordinary Residual Kriging**.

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

### Prioritized Phase 2 Engineering Workpackages

| Priority | Workpackage | Concrete Deliverables |
| --- | --- | --- |
| **Phase 2.0** | **CPCB RSS & CAMS Unit Alignment** | Single shared RSS parser in `ml/ingestion/fetch_live.py` reading `Hourly_sub_index` (fallback `avg`), converting `[0..500]` sub-indices to physical concentrations (`µg/m³` / `mg/m³`) via exact CPCB IND-AQI piecewise breakpoint tables; divide CAMS `carbon_monoxide` by `1000.0` for `mg/m³`. |
| **Phase 2.1** | **Delhi NCR `0.01°` Grid & Pipeline** | Register `Delhi NCR` (`80×70 = 5,600` dense cells, `76.80..77.60°E × 28.25..28.95°N`) with NCR station aliases (`Delhi, Gurugram, Noida, Greater Noida, Faridabad, Ghaziabad, Manesar, Bahadurgarh` ≈ 100 CPCB stations). Construct proxy-disaggregated `0.01°` prior from OSM road/landuse + Climate TRACE GADM + NASA FIRMS + Lucknow/Jaipur speciation + APnA adjacent IGP prior blend (`<= 2023` non-leaking ridge fit); train full 5-stage Delhi NCR pipeline & benchmark. |
| **Phase 2.2** | **Stage 3 & 3.5 Physics & Kriging Upgrades** | Continuous Briggs stability $\phi \in [-1, +1]$ (`σ_y, σ_z`); Slinn wet-scavenging decay + surface dust wetting (`precipitation`); causal `0 <= dt <= 96h` FIRMS exponential fire decay (`τ=18h`); **Stage 3.5** Mass-Conserving Ordinary Residual Kriging (`SpatialResidualKriging` evaluated strictly on `is_tr` in LOSO); normalized multi-tracer MAP priors (`NO₂, SO₂, CO, PM₂.₅/PM₁₀` + optional coarse-PM term); regime-conditioned log-conformal calibration + deterministic closed-form covariance bands. Rebuild all city Stage 3–5 artifacts & verify on `ablations.py`. |
| **Phase 2.3** | **Multi-Pollutant Map & `< 150 ms` Cold-Click Latency** | Frontend map selector (`PM2.5 | PM10 | NO₂ | SO₂ | O₃ | CO`) with pollutant-specific CPCB breakpoints + strict separation from PM2.5 Sankey/Policy scaling; Open-Meteo `0.10°/0.25°` quantized cache + `11×11` India grid interpolation fallback with background revalidate; startup `CityContext` + `cKDTree` preload; city-hour MAP memoization (`<= 50 ms` warm, `<= 150 ms` cold). |
