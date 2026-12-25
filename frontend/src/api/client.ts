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

export type PollutantKey = "pm2_5" | "pm10" | "no2" | "so2" | "o3" | "co";

export interface UpwindCulprit {
  name: string;
  kind: "factory" | "fire" | string;
  sector: string;
  distance_km: number;
  bearing: string;
  inside_plume: boolean;
  intensity_label: string;
  latitude: number;
  longitude: number;
}

export interface AttributionResponse {
  city: string;
  resolution_tier?: "airshed_0.01deg" | "national_live_hybrid" | string;
  driver_mode?: "tree_shap" | "cams_weather_heuristic" | string;
  hours_ago?: number;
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
  repaired_stations_count?: number;
  ambient_readings?: Record<string, number | null>;
  advisory?: {
    health_impact?: string;
    recommended_action?: string;
  };
  upwind_culprits?: UpwindCulprit[];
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
  model_mode?: string;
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
  configured_cities: string[];
  trained_cities: string[];
  available_timestamps: string[];
  live_cache_enabled: boolean;
  artifacts_loaded: Record<string, boolean>;
  grid_heatmap: Array<{
    midlong: number;
    midlat: number;
    pm2_5_tpy: number;
    pm10_tpy?: number;
    no2_tpy?: number;
    so2_tpy?: number;
    co_tpy?: number;
  }>;
  stations: Array<{
    station_id: string;
    latitude: number;
    longitude: number;
    pm2_5_cleaned: number;
    c_regional_pred: number;
    status?: "live" | "repaired" | string;
    pm10?: number | null;
    no2?: number | null;
    so2?: number | null;
    co?: number | null;
    ozone?: number | null;
    nh3?: number | null;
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

export interface IndiaStation {
  station_id: string | null;
  station_name: string | null;
  city: string;
  state: string | null;
  latitude: number;
  longitude: number;
  pm2_5: number | null;
  pm2_5_repaired?: number | null;
  status?: "live" | "repaired" | string;
  pm10: number | null;
  no2: number | null;
  so2: number | null;
  co?: number | null;
  ozone?: number | null;
  nh3?: number | null;
  aqi: number | null;
  aqi_category: string;
  timestamp_utc: string | null;
}

export interface IndiaCitySummary {
  city: string;
  slug: string;
  center_lat: number;
  center_lon: number;
  trained: boolean;
  api_key_required: boolean;
  station_count: number;
  mean_pm25: number | null;
  max_pm25: number | null;
  aqi: number | null;
  aqi_category: string;
}

export interface IndiaOverviewResponse {
  status: string;
  api_key_required: boolean;
  source_note: string;
  hours_ago?: number;
  total_stations: number;
  total_cities: number;
  data_freshness_utc: string | null;
  repaired_station_ids?: string[];
  wind_grid?: {
    lats?: number[];
    lons?: number[];
    u?: number[];
    v?: number[];
  };
  cams_points?: Array<{
    lat: number;
    lon: number;
    pm2_5: number;
    dust: number;
    pm10?: number;
    no2?: number;
    so2?: number;
    o3?: number;
    co?: number;
  }>;
  cities: IndiaCitySummary[];
  stations: IndiaStation[];
  point_sources: Array<{
    id: string | number;
    name: string;
    sector: string;
    subsector: string;
    longitude: number;
    latitude: number;
    emissions_tpy: number;
  }>;
  firms_fires: Array<{
    latitude: number;
    longitude: number;
    frp: number;
    acq_date: string;
  }>;
}

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

export async function fetchHealth(city?: string): Promise<HealthResponse> {
  const params = new URLSearchParams();
  if (city) params.set("city", city);
  const qs = params.toString();
  const res = await fetch(`${API_BASE}/api/health${qs ? `?${qs}` : ""}`);
  if (!res.ok) throw new Error(`/api/health failed (${res.status})`);
  return res.json();
}

export async function fetchAttribution(
  lat: number,
  lon: number,
  options?: {
    city?: string;
    timestamp?: string;
    hours_ago?: number;
    mode?: "auto" | "live" | "historical";
    signal?: AbortSignal;
  }
): Promise<AttributionResponse> {
  const params = new URLSearchParams({
    lat: lat.toFixed(6),
    lon: lon.toFixed(6),
  });
  if (options?.city) params.set("city", options.city);
  if (options?.timestamp) params.set("timestamp", options.timestamp);
  if (options?.hours_ago != null && options.hours_ago > 0) {
    params.set("hours_ago", String(options.hours_ago));
  }
  if (options?.mode) params.set("mode", options.mode);
  const res = await fetch(`${API_BASE}/api/attribute?${params.toString()}`, {
    signal: options?.signal,
  });
  if (!res.ok) throw new Error(`/api/attribute failed (${res.status})`);
  return res.json();
}

export async function postSimulate(
  lat: number,
  lon: number,
  multipliers: Record<string, number>,
  options?: {
    city?: string;
    timestamp?: string;
    signal?: AbortSignal;
  }
): Promise<SimulateResponse> {
  const res = await fetch(`${API_BASE}/api/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: options?.signal,
    body: JSON.stringify({
      lat,
      lon,
      city: options?.city ?? null,
      timestamp_utc: options?.timestamp ?? null,
      multipliers,
    }),
  });
  if (!res.ok) throw new Error(`/api/simulate failed (${res.status})`);
  return res.json();
}

export async function fetchIndiaOverview(
  refresh = false,
  hoursAgo = 0
): Promise<IndiaOverviewResponse> {
  const params = new URLSearchParams();
  if (refresh) params.set("refresh", "true");
  if (hoursAgo > 0) params.set("hours_ago", String(hoursAgo));
  const qs = params.toString();
  const res = await fetch(`${API_BASE}/api/india${qs ? `?${qs}` : ""}`);
  if (!res.ok) throw new Error(`/api/india failed (${res.status})`);
  return res.json();
}
