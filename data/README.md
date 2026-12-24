# Hyderabad Airshed Data Provenance & Version Pinning

All datasets used by `airshed-attribution` are open-access and locally cached in `data/raw/` (gitignored) and materialized into compact Parquet tables inside `data/processed/`.

## Pinned Dataset Sources

| Dataset | Release / Version | Coverage | Primary URL / DOI | Local Target |
| --- | --- | --- | --- | --- |
| **UrbanEmissions Hyderabad 0.01° Gridded Inventory** | `v2026.3` (2018 & 2030 projections, 12 sectors) | 60 × 60 cells (`78.155–78.745° E`, `17.155–17.745° N`, `EPSG:4326`) | `https://urbanemissions.info/wp-content/uploads/emissioninventories/ueinfo_hyderabad_2018emi_v2026.3.rar` | `data/raw/urbanemissions/` |
| **UrbanEmissions APnA WRF-CAMx 50-City Source Apportionment** | Zenodo `6919069` | Hyderabad sector shares (`A`–`I`, 2019 baseline) | `https://doi.org/10.5281/zenodo.6919069` | `data/raw/urbanemissions/APnA_50airsheds_PM25_Source_Apportionment_CAMxOutputs.csv` |
| **Climate TRACE India PM₂.₅ Sources** | HDX `ind-climate-trace` | 2024–2026 point sources + district aggregates (clipped to `77.0–80.0° E`, `16.0–19.0° N`) | `https://data.humdata.org/dataset/ind-climate-trace` | `data/raw/climate_trace/ind_pm2_5_source.csv` |
| **CPCB / TSPCB Hourly Station Archive** | `Vonter/india-cpcb-aqi` (`cpcb-hourly-air-quality.parquet`) | Hyderabad stations (2022–2026 UTC) | `https://github.com/Vonter/india-cpcb-aqi/releases/tag/dataset` | `data/raw/cpcb_openaq/hyderabad_cpcb_hourly.parquet` |
| **CPCB Live Station Feed** | Official CPCB CAAQMS RSS JSON | 14 live Hyderabad/TSPCB stations with coordinates | `https://airquality.cpcb.gov.in/caaqms/iit_rss_feed_with_coordinates` | `data/cache.sqlite` + `cpcb_live_snapshot.json` |
| **Zenodo Hyderabad Air Quality Archive** | Record `18673989` (Open-Meteo CAMS global city series) | 2022-08-01 to 2026-02-18 (daily city indicators) | `https://doi.org/10.5281/zenodo.18673989` | `data/raw/cpcb_openaq/hyderabad-in-1269843.zip` |
| **Open-Meteo Historical Weather + PBLH** | ERA5 / IFS Archive (`archive-api.open-meteo.com`) | 2022-08-01 to 2026-12-23 UTC (`17.45° N, 78.45° E`) | `https://archive-api.open-meteo.com/v1/archive` | `data/raw/meteo/hyderabad_openmeteo_hourly.parquet` |
| **NASA FIRMS South Asia Active Fires** | VIIRS NOAA-20 C2 & MODIS C6.1 7-day NRT | Rolling 7-day active fire detections (`frp`, `confidence`) | `https://firms.modaps.eosdis.nasa.gov/active_fire/` | `data/raw/firms_sat/` |

## Data Quality Audit Notes

- **UrbanEmissions Grid Alignment:** Hyderabad's 0.01° inventory covers `60 × 60 = 3,600` cells × 12 sectors = `43,200` rows (`PM₂.₅ = FPRM + PEC + POA`), in tons/year per cell. Note that CPCB live station `site_5597` (`IITH Kandi`, `78.1262° E`) lies ~0.029° west of the `78.155° E` grid edge and snaps to its nearest western boundary cell via `AirshedSpatialIndex`.
- **Open-Meteo PBLH Audit:** `boundary_layer_height` has 0 nulls across `2022-08..2023-12` and `2024-07..2026-12`, and `4,368` missing hours across `2024-01-01` to `2024-06-30` (`pblh_is_missing = True`). Downstream dispersion/training splits track `pblh_is_missing` explicitly.
## Verified SHA-256 Checksums

```text
2649fa99dade346a57009f8217608862aeb963f2c67e73b0c8c85e37f4a66b9d  data/raw/urbanemissions/ueinfo_hyderabad_2018emi_v2026.3.rar
8089b6d47985ce68c5ee1e561534c25f4a326664af5fc1277aed662658b39f2f  data/raw/urbanemissions/ueinfo_hyderabad_2030emi_v2026.3.rar
c3222ffb4c41f1c31d8a6da55c0ea800af3e7fdd7088f8059c17a86717381dcf  data/raw/urbanemissions/APnA_50airsheds_PM25_Source_Apportionment_CAMxOutputs.csv
54ce7ee286cbcf48578ace0ed9c58e23a7fdb24530f5716d566384358a3904b3  data/raw/climate_trace/ind_pm2_5_source.csv
74c24a2a8f195026dd270d4f7f53d09fb2b9db305c33fc9c765389c1fbde5396  data/raw/cpcb_openaq/hyderabad-in-1269843.zip
abe83fb96a097d5cfa1fe36d1847843eb863cb36437fa353e63da6827cb0a206  data/raw/cpcb_openaq/hyderabad_cpcb_hourly.parquet
09b38f0fcb431b111bea9033372015a1deb3d9703b555b1ac784a3e83b5b5017  data/raw/cpcb_openaq/cpcb_live_snapshot.json
fc10160a5b05dfee40b025f66840a3fcb81fe490370f369e53fd330788ab1c5e  data/raw/meteo/hyderabad_openmeteo_hourly.parquet
32b8ec28433205ff1d004c225a6bed7dea9ea9033fbc2e266df800ff7121a5f1  data/raw/firms_sat/J1_VIIRS_C2_South_Asia_7d.csv
6abc3d511707b94782c9d9d5ea71011b71cb745fc8e8aa8d5d864e3dcbed09ea  data/raw/firms_sat/MODIS_C6_1_South_Asia_7d.csv
```

Run `python -m ml.ingestion.download_datasets` to reproduce or refresh all downloads and extracts.
