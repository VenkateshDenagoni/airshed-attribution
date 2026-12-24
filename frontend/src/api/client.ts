export interface DriverItem {
  feature: string;
  label: string;
  shap_value: number;
  feature_value: number;
  direction: "up" | "down" | string;
  explanation: string;
}

export interface ErrorBand {
  mean_ug: number;
  ci_low_ug: number;
  ci_high_ug: number;
  plus_minus_pct: number;
}

export interface SankeyNode {
  name: string;
  category: string;
  value: number;
  plus_minus_pct?: number | null;
  ci_low_ug?: number | null;
  ci_high_ug?: number | null;
}

export interface SankeyLink {
  source: string;
  target: string;
  value: number;
  source_key?: string | null;
  plus_minus_pct: number;
  ci_low_ug: number;
  ci_high_ug: number;
  drivers: DriverItem[];
}

export interface AttributionResponse {
  city: string;
  timestamp_utc: string;
  lat: number;
  lon: number;
  nearest_grid_id: string;
  data_mode: string;
  total_pm25_ug: number;
  regional_pm25_ug: number;
  local_pm25_ug: number;
  aqi: number;
  aqi_category: string;
  mass_residual_pct: number;
  inference_ms: number;
  wind_speed_ms: number;
  wind_direction_deg: number;
  u_wind: number;
  v_wind: number;
  pblh_m: number;
  sector_shares_ug: Record<string, number>;
  sector_shares_pct: Record<string, number>;
  error_bands: Record<string, ErrorBand>;
  shap_drivers: Record<string, DriverItem[]>;
  sankey_nodes: SankeyNode[];
  sankey_links: SankeyLink[];
  upwind_plume_geojson: GeoJSON.Feature;
}

export interface SimulateResponse {
  city: string;
  timestamp_utc: string;
  lat: number;
  lon: number;
  baseline_pm25: number;
  simulated_pm25: number;
  delta_pm25: number;
  delta_pct: number;
  baseline_aqi: number;
  baseline_category: string;
  simulated_aqi: number;
  simulated_category: string;
  delta_aqi: number;
  baseline_sectors_ug: Record<string, number>;
  simulated_sectors_ug: Record<string, number>;
  sankey_nodes: SankeyNode[];
  sankey_links: SankeyLink[];
  inference_ms: number;
}

export interface HealthResponse {
  status: string;
  city: string;
  center_lat: number;
  center_lon: number;
  grid_cells: number;
  station_count: number;
  repaired_fraction: number;
  data_freshness_utc: string;
  artifacts_loaded: Record<string, boolean>;
  grid_heatmap: Array<{ midlong: number; midlat: number; pm2_5_tpy: number }>;
  stations: Array<{
    station_id: string;
    latitude: number;
    longitude: number;
    pm2_5_cleaned: number;
    c_regional_pred: number;
  }>;
  point_sources: Array<{
    id: string | number;
    name: string;
    sector: string;
    subsector: string;
    longitude: number;
    latitude: number;
    emissions_tpy: number;
    in_city_grid: boolean;
  }>;
  firms_fires: Array<{
    latitude: number;
    longitude: number;
    frp: number;
    acq_date: string;
  }>;
}

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error(`/api/health failed (${res.status})`);
  return res.json();
}

export async function fetchAttribution(
  lat: number,
  lon: number,
  timestamp?: string
): Promise<AttributionResponse> {
  const params = new URLSearchParams({
    lat: lat.toFixed(6),
    lon: lon.toFixed(6),
  });
  if (timestamp) params.set("timestamp", timestamp);
  const res = await fetch(`${API_BASE}/api/attribute?${params.toString()}`);
  if (!res.ok) throw new Error(`/api/attribute failed (${res.status})`);
  return res.json();
}

export async function postSimulate(
  lat: number,
  lon: number,
  multipliers: Record<string, number>,
  timestamp?: string
): Promise<SimulateResponse> {
  const res = await fetch(`${API_BASE}/api/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lat, lon, timestamp_utc: timestamp ?? null, multipliers }),
  });
  if (!res.ok) throw new Error(`/api/simulate failed (${res.status})`);
  return res.json();
}
