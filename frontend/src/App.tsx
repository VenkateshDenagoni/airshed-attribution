import { useCallback, useEffect, useMemo, useState } from "react";
import {
  fetchAttribution,
  fetchHealth,
  fetchIndiaOverview,
  postSimulate,
  type AttributionResponse,
  type HealthResponse,
  type IndiaOverviewResponse,
  type SankeyLink,
  type SimulateResponse,
} from "./api/client";
import { AirshedMap } from "./components/AirshedMap";
import { PolicySliders } from "./components/PolicySliders";
import { SankeyFlow } from "./components/SankeyFlow";
import { ShapTooltip } from "./components/ShapTooltip";

const DEFAULT_MULTIPLIERS: Record<string, number> = {
  transport: 1.0,
  dust: 1.0,
  waste: 1.0,
  industry: 1.0,
  dgset: 1.0,
  residential: 1.0,
  bricks: 1.0,
  regional: 1.0,
};

function formatUtcShort(iso: string): string {
  return iso.replace("T", " ").slice(5, 16) + " UTC";
}

function aqiBadgeClass(aqi?: number | null): string {
  if (aqi == null) return "aqi-neutral";
  if (aqi <= 50) return "aqi-good";
  if (aqi <= 100) return "aqi-satisfactory";
  if (aqi <= 200) return "aqi-moderate";
  if (aqi <= 300) return "aqi-poor";
  return "aqi-severe";
}

function mixingLabel(pblhM?: number): string {
  if (pblhM == null) return "Mixing";
  if (pblhM < 300) return "Trapping Lid";
  if (pblhM < 750) return "Moderate Mixing";
  return "Deep Ventilation";
}

export function App() {
  const [viewMode, setViewMode] = useState<"city" | "india">("city");
  const [selectedCity, setSelectedCity] = useState<string>("Hyderabad");
  const [dataMode, setDataMode] = useState<"auto" | "live" | "historical">("auto");
  const [selectedTimestamp, setSelectedTimestamp] = useState<string>("");
  const [indiaSearch, setIndiaSearch] = useState<string>("");
  const [focusIndiaTarget, setFocusIndiaTarget] = useState<{
    lat: number;
    lon: number;
    label: string;
  } | null>(null);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [indiaOverview, setIndiaOverview] = useState<IndiaOverviewResponse | null>(null);
  const [indiaError, setIndiaError] = useState<string | null>(null);
  const [coords, setCoords] = useState<{ lat: number; lon: number }>({
    lat: 17.45,
    lon: 78.45,
  });
  const [attribution, setAttribution] = useState<AttributionResponse | null>(null);
  const [simulation, setSimulation] = useState<SimulateResponse | null>(null);
  const [multipliers, setMultipliers] = useState<Record<string, number>>(DEFAULT_MULTIPLIERS);
  const [selectedLink, setSelectedLink] = useState<SankeyLink | null>(null);
  const [isLoadingAttr, setIsLoadingAttr] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    fetchIndiaOverview(false)
      .then((res) => {
        setIndiaOverview(res);
        setIndiaError(null);
      })
      .catch((err: unknown) => {
        setIndiaError(String(err));
      });
  }, []);

  useEffect(() => {
    let active = true;
    fetchHealth(selectedCity)
      .then((h) => {
        if (!active) return;
        setHealth(h);
        setCoords({ lat: h.center_lat, lon: h.center_lon });
        setSelectedTimestamp("");
        setMultipliers(DEFAULT_MULTIPLIERS);
      })
      .catch((err: unknown) => {
        if (active) setErrorMsg(String(err));
      });
    return () => {
      active = false;
    };
  }, [selectedCity]);

  useEffect(() => {
    if (!health || health.city.toLowerCase() !== selectedCity.toLowerCase()) return;
    let active = true;
    setIsLoadingAttr(true);
    fetchAttribution(coords.lat, coords.lon, {
      city: selectedCity,
      mode: dataMode,
      timestamp: dataMode === "historical" && selectedTimestamp ? selectedTimestamp : undefined,
    })
      .then((res) => {
        if (!active) return;
        setAttribution(res);
        setSelectedLink(null);
        setErrorMsg(null);
        setIsLoadingAttr(false);
      })
      .catch((err: unknown) => {
        if (active) {
          setErrorMsg(String(err));
          setIsLoadingAttr(false);
        }
      });
    return () => {
      active = false;
    };
  }, [health, coords.lat, coords.lon, selectedCity, dataMode, selectedTimestamp]);

  useEffect(() => {
    if (!health || health.city.toLowerCase() !== selectedCity.toLowerCase()) return;
    if (!attribution || attribution.city.toLowerCase() !== selectedCity.toLowerCase()) return;
    let active = true;
    postSimulate(attribution.lat, attribution.lon, multipliers, {
      city: attribution.city,
      timestamp: attribution.timestamp_utc,
    })
      .then((res) => {
        if (active) setSimulation(res);
      })
      .catch(() => {
        /* keep previous simulation if request canceled */
      });
    return () => {
      active = false;
    };
  }, [health, selectedCity, attribution, multipliers]);

  const handleSelectCoord = useCallback((lat: number, lon: number) => {
    setCoords({ lat, lon });
  }, []);

  const handleSelectIndiaCity = useCallback((city: string) => {
    setSelectedCity(city);
    setViewMode("city");
  }, []);

  const handleSelectLink = useCallback((link: SankeyLink) => {
    setSelectedLink(link);
  }, []);

  const handleMultiplierChange = useCallback((key: string, value: number) => {
    setMultipliers((prev) => ({ ...prev, [key]: value }));
  }, []);

  const handleEpisodeSelect = (val: string) => {
    if (val === "LIVE") {
      setDataMode("live");
      setSelectedTimestamp("");
    } else if (val === "AUTO") {
      setDataMode("auto");
      setSelectedTimestamp("");
    } else {
      setDataMode("historical");
      setSelectedTimestamp(val);
    }
  };

  // Search across all ~292 live Indian cities when user types in All-India Explorer
  const filteredIndiaCities = useMemo(() => {
    if (!indiaOverview) return [];
    const q = indiaSearch.trim().toLowerCase();
    if (!q) return indiaOverview.cities;

    const trainedSet = new Set(indiaOverview.cities.filter((c) => c.trained).map((c) => c.city.toLowerCase()));
    const byCity = new Map<
      string,
      {
        city: string;
        slug: string;
        center_lat: number;
        center_lon: number;
        trained: boolean;
        station_count: number;
        pms: number[];
        aqis: number[];
      }
    >();

    for (const st of indiaOverview.stations) {
      if (!st.city.toLowerCase().includes(q) && !(st.state ?? "").toLowerCase().includes(q)) continue;
      const key = st.city;
      const cur = byCity.get(key) ?? {
        city: st.city,
        slug: st.city.toLowerCase(),
        center_lat: st.latitude,
        center_lon: st.longitude,
        trained: trainedSet.has(st.city.toLowerCase()),
        station_count: 0,
        pms: [],
        aqis: [],
      };
      cur.station_count += 1;
      if (st.pm2_5 != null) cur.pms.push(st.pm2_5);
      if (st.aqi != null) cur.aqis.push(st.aqi);
      byCity.set(key, cur);
    }

    return Array.from(byCity.values())
      .map((entry) => {
        const meanPm =
          entry.pms.length > 0
            ? Math.round((entry.pms.reduce((a, b) => a + b, 0) / entry.pms.length) * 10) / 10
            : null;
        const meanAqi =
          entry.aqis.length > 0
            ? Math.round(entry.aqis.reduce((a, b) => a + b, 0) / entry.aqis.length)
            : null;
        return {
          city: entry.city,
          slug: entry.slug,
          center_lat: entry.center_lat,
          center_lon: entry.center_lon,
          trained: entry.trained,
          api_key_required: false,
          station_count: entry.station_count,
          mean_pm25: meanPm,
          max_pm25: null,
          aqi: meanAqi,
          aqi_category: meanAqi == null ? "Live Feed" : meanAqi <= 50 ? "Good" : meanAqi <= 100 ? "Satisfactory" : meanAqi <= 200 ? "Moderate" : meanAqi <= 300 ? "Poor" : "Very Poor",
        };
      })
      .sort((a, b) => Number(b.trained) - Number(a.trained) || b.station_count - a.station_count)
      .slice(0, 30);
  }, [indiaOverview, indiaSearch]);

  const isPolicyActive = Object.values(multipliers).some((v) => Math.abs(v - 1.0) > 1e-3);
  const activeNodes =
    isPolicyActive && simulation ? simulation.sankey_nodes : attribution?.sankey_nodes ?? [];
  const activeLinks =
    isPolicyActive && simulation ? simulation.sankey_links : attribution?.sankey_links ?? [];

  const episodeValue =
    dataMode === "live"
      ? "LIVE"
      : dataMode === "historical" && selectedTimestamp
        ? selectedTimestamp
        : "AUTO";

  const pm25Num = isPolicyActive && simulation ? simulation.simulated_pm25 : attribution?.total_pm25_ug;
  const aqiNum = isPolicyActive && simulation ? simulation.simulated_aqi : attribution?.aqi;
  const aqiCat = isPolicyActive && simulation ? simulation.simulated_category : attribution?.aqi_category;

  const regUg = attribution?.regional_pm25_ug ?? 0;
  const locUg = attribution?.local_pm25_ug ?? 0;
  const totSplit = Math.max(regUg + locUg, 1e-6);
  const regSharePct = Math.round((regUg / totSplit) * 100);
  const locSharePct = 100 - regSharePct;

  const liveFallbackNote =
    !isLoadingAttr && dataMode === "live" && attribution && attribution.data_mode !== "live"
      ? "Live CPCB/Open-Meteo feed unavailable or <2 active stations right now — showing latest archived CPCB episode."
      : null;

  return (
    <div className="app-shell">
      <header className="navbar">
        <div className="brand">
          <span className="brand-dot" />
          <div>
            <h1>
              Airshed Fusion ·{" "}
              {viewMode === "india" ? "All-India Overview" : health?.city ?? selectedCity}
            </h1>
            <p>5-Stage Physics + ML Attribution · Zero API Keys (CPCB · Open-Meteo · Climate TRACE · FIRMS)</p>
          </div>
        </div>

        <div className="controls-bar">
          <div className="segmented">
            <button
              type="button"
              className={`seg-btn ${viewMode === "india" ? "active" : ""}`}
              onClick={() => setViewMode("india")}
            >
              All-India Map ({indiaOverview ? indiaOverview.total_stations : 573})
            </button>
            <button
              type="button"
              className={`seg-btn ${viewMode === "city" ? "active" : ""}`}
              onClick={() => setViewMode("city")}
            >
              City 0.01° Airshed
            </button>
          </div>

          <label className="control-field">
            <span>City</span>
            <select
              value={selectedCity}
              onChange={(e) => {
                setSelectedCity(e.target.value);
                setViewMode("city");
              }}
            >
              {(health?.trained_cities ?? ["Hyderabad"]).map((c) => (
                <option key={c} value={c}>
                  {c} (5-Stage Ready)
                </option>
              ))}
            </select>
          </label>

          <label className="control-field">
            <span>Feed</span>
            <select value={episodeValue} onChange={(e) => handleEpisodeSelect(e.target.value)}>
              <option value="AUTO">Latest Cached Episode (Fast)</option>
              <option value="LIVE">Live Real-Time (0 API Keys)</option>
              {(health?.available_timestamps ?? [])
                .slice(-24)
                .reverse()
                .map((ts) => (
                  <option key={ts} value={ts}>
                    Archive: {formatUtcShort(ts)}
                  </option>
                ))}
            </select>
          </label>
        </div>
      </header>

      <section className="telemetry-ribbon">
        <div className="metric-card">
          <div className="metric-label">
            <span>{isPolicyActive ? "Scenario PM2.5" : "Receptor PM2.5"}</span>
            {aqiNum != null && (
              <span className={`aqi-chip ${aqiBadgeClass(aqiNum)}`}>
                AQI {aqiNum} · {aqiCat}
              </span>
            )}
          </div>
          <div className="metric-value">
            {pm25Num != null ? `${pm25Num.toFixed(1)} µg/m³` : "Loading…"}
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-label">
            <span>Regional vs. Local</span>
            <span className="metric-sub">
              {attribution ? `${regSharePct}% Reg · ${locSharePct}% Local` : "—"}
            </span>
          </div>
          <div className="metric-value-sm">
            {attribution ? `${regUg.toFixed(1)} / ${locUg.toFixed(1)} µg/m³` : "—"}
          </div>
          <div className="split-track">
            <div className="split-reg" style={{ width: `${regSharePct}%` }} />
            <div className="split-loc" style={{ width: `${locSharePct}%` }} />
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-label">
            <span>Dispersion &amp; Mixing Height</span>
            <span className="metric-sub">{mixingLabel(attribution?.pblh_m)}</span>
          </div>
          <div className="metric-value-sm">
            {attribution
              ? `Wind ${attribution.wind_speed_ms.toFixed(1)} m/s · ${attribution.pblh_m.toFixed(0)} m lid`
              : "—"}
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-label">
            <span>Telemetry Provenance</span>
            {attribution && (
              <span className="metric-sub">{attribution.inference_ms.toFixed(0)} ms</span>
            )}
          </div>
          <div className={`metric-value-sm ${attribution?.data_mode === "live" ? "text-live" : ""}`}>
            {attribution
              ? `${attribution.data_mode === "live" ? "LIVE" : "ARCHIVED"} · ${formatUtcShort(attribution.timestamp_utc)}`
              : "Loading…"}
          </div>
        </div>
      </section>

      {(errorMsg || liveFallbackNote) && (
        <div className={errorMsg ? "alert-bar alert-err" : "alert-bar alert-warn"}>
          {errorMsg ? `API Error: ${errorMsg}` : liveFallbackNote}
        </div>
      )}

      <main className="main-grid">
        <AirshedMap
          viewMode={viewMode}
          health={health}
          indiaOverview={indiaOverview}
          attribution={attribution}
          selectedLat={coords.lat}
          selectedLon={coords.lon}
          focusIndiaTarget={focusIndiaTarget}
          onSelectCoordinate={handleSelectCoord}
          onSelectIndiaCity={handleSelectIndiaCity}
        />

        <div className="right-col">
          {viewMode === "india" ? (
            indiaOverview ? (
              <div className="card">
                <div className="card-header">
                  <h2>India Live Coverage ({indiaOverview.total_cities} Cities · 0 API Keys)</h2>
                  <button
                    type="button"
                    className="btn-xs"
                    onClick={() =>
                      fetchIndiaOverview(true)
                        .then((r) => {
                          setIndiaOverview(r);
                          setIndiaError(null);
                        })
                        .catch((e: unknown) => setIndiaError(String(e)))
                    }
                  >
                    Refresh Feed
                  </button>
                </div>

                <input
                  type="search"
                  className="city-search"
                  placeholder="Search any of 292 Indian cities (e.g. Delhi, Patna, Mumbai, Jaipur)…"
                  value={indiaSearch}
                  onChange={(e) => setIndiaSearch(e.target.value)}
                />

                <div className="india-table-wrap">
                  <table className="india-table">
                    <thead>
                      <tr>
                        <th>City</th>
                        <th>Stns</th>
                        <th>PM2.5</th>
                        <th>CPCB AQI</th>
                        <th>Key?</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredIndiaCities.map((c) => (
                        <tr key={c.slug}>
                          <td>
                            <strong>{c.city}</strong>
                          </td>
                          <td>{c.station_count}</td>
                          <td>{c.mean_pm25 != null ? `${c.mean_pm25} µg/m³` : "—"}</td>
                          <td>
                            <span className={`aqi-chip ${aqiBadgeClass(c.aqi)}`}>
                              {c.aqi != null ? `${c.aqi} · ${c.aqi_category}` : c.aqi_category}
                            </span>
                          </td>
                          <td>
                            <span className="pill-free">None</span>
                          </td>
                          <td>
                            {c.trained ? (
                              <button
                                type="button"
                                className="btn-xs btn-primary"
                                onClick={() => handleSelectIndiaCity(c.city)}
                              >
                                Inspect 0.01°
                              </button>
                            ) : (
                              <button
                                type="button"
                                className="btn-xs"
                                onClick={() =>
                                  setFocusIndiaTarget({
                                    lat: c.center_lat,
                                    lon: c.center_lon,
                                    label: c.city,
                                  })
                                }
                              >
                                Locate
                              </button>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : (
              <div className="card">
                <div className="card-header">
                  <h2>All-India Feed Unavailable</h2>
                  <button
                    type="button"
                    className="btn-xs"
                    onClick={() =>
                      fetchIndiaOverview(true)
                        .then((r) => {
                          setIndiaOverview(r);
                          setIndiaError(null);
                        })
                        .catch((e: unknown) => setIndiaError(String(e)))
                    }
                  >
                    Retry /api/india
                  </button>
                </div>
                <p className="muted-empty">
                  {indiaError
                    ? `Failed to load /api/india (${indiaError}).`
                    : "Loading All-India CPCB stations…"}
                </p>
              </div>
            )
          ) : (
            <>
              <SankeyFlow
                nodes={activeNodes}
                links={activeLinks}
                titleSuffix={
                  isPolicyActive
                    ? "Policy Scenario"
                    : attribution?.data_mode === "live"
                      ? "Live"
                      : "Cached"
                }
                onSelectLink={handleSelectLink}
              />

              <ShapTooltip
                selectedLink={selectedLink}
                shapDrivers={attribution?.shap_drivers ?? {}}
                errorBands={attribution?.error_bands ?? {}}
              />

              <PolicySliders
                multipliers={multipliers}
                simulation={simulation}
                onChangeMultiplier={handleMultiplierChange}
                onApplyPreset={setMultipliers}
              />
            </>
          )}
        </div>
      </main>
    </div>
  );
}
