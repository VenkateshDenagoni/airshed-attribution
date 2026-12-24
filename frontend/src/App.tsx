import { useCallback, useEffect, useState } from "react";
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

export function App() {
  const [viewMode, setViewMode] = useState<"city" | "india">("city");
  const [selectedCity, setSelectedCity] = useState<string>("Hyderabad");
  const [dataMode, setDataMode] = useState<"auto" | "live" | "historical">("auto");
  const [selectedTimestamp, setSelectedTimestamp] = useState<string>("");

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
    let active = true;
    postSimulate(coords.lat, coords.lon, multipliers, {
      city: selectedCity,
      timestamp: attribution?.timestamp_utc,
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
  }, [health, coords.lat, coords.lon, multipliers, selectedCity, attribution?.timestamp_utc]);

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

  const displayPm25 =
    isPolicyActive && simulation
      ? `${simulation.simulated_pm25.toFixed(1)} µg/m³`
      : attribution
        ? `${attribution.total_pm25_ug.toFixed(1)} µg/m³`
        : "Loading…";

  const displayAqi =
    isPolicyActive && simulation
      ? `${simulation.simulated_aqi} · ${simulation.simulated_category}`
      : attribution
        ? `${attribution.aqi} · ${attribution.aqi_category}`
        : "Loading…";

  const liveFallbackNote =
    !isLoadingAttr && dataMode === "live" && attribution && attribution.data_mode !== "live"
      ? "Live CPCB/Open-Meteo feed unavailable or <2 active stations right now — showing latest archived CPCB episode."
      : null;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-title">
          <h1>
            Airshed Fusion ·{" "}
            {viewMode === "india" ? "All-India Live Overview" : `${health?.city ?? selectedCity} Airshed`}
          </h1>
          <p>
            Prior-Anchored 5-Stage Hybrid Engine · OpenStreetMap · CPCB · Open-Meteo · Climate TRACE · FIRMS (0 API Keys)
          </p>
        </div>

        <div className="controls-bar">
          <div className="view-toggle">
            <button
              type="button"
              className={`btn ${viewMode === "india" ? "btn-active" : ""}`}
              onClick={() => setViewMode("india")}
            >
              All-India Map ({indiaOverview ? `${indiaOverview.total_stations} stns` : "Live"})
            </button>
            <button
              type="button"
              className={`btn ${viewMode === "city" ? "btn-active" : ""}`}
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
            <span>Episode / Feed</span>
            <select value={episodeValue} onChange={(e) => handleEpisodeSelect(e.target.value)}>
              <option value="AUTO">Latest Cached Episode (Fast)</option>
              <option value="LIVE">Live Real-Time (CPCB + Open-Meteo · 0 API Keys)</option>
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

        <div className="kpi-strip">
          <div className="kpi-pill">
            <span>{isPolicyActive ? "Scenario PM2.5" : "Receptor PM2.5"}</span>
            <strong>{displayPm25}</strong>
          </div>
          <div className="kpi-pill">
            <span>Regional / Local</span>
            <strong>
              {attribution
                ? `${attribution.regional_pm25_ug.toFixed(1)} / ${attribution.local_pm25_ug.toFixed(1)}`
                : "—"}
            </strong>
          </div>
          <div className="kpi-pill">
            <span>{isPolicyActive ? "Scenario AQI" : "CPCB AQI"}</span>
            <strong>{displayAqi}</strong>
          </div>
          <div className="kpi-pill">
            <span>Wind / PBLH</span>
            <strong>
              {attribution
                ? `${attribution.wind_speed_ms.toFixed(1)} m/s · ${attribution.pblh_m.toFixed(0)} m`
                : "—"}
            </strong>
          </div>
          <div className="kpi-pill">
            <span>Feed &amp; Timestamp</span>
            <strong className={attribution?.data_mode === "live" ? "text-live" : ""}>
              {attribution
                ? `${attribution.data_mode === "live" ? "LIVE" : "ARCHIVED"} · ${formatUtcShort(attribution.timestamp_utc)}`
                : "Loading…"}
            </strong>
          </div>
        </div>
      </header>

      {(errorMsg || liveFallbackNote) && (
        <div
          style={{
            padding: "8px 20px",
            color: errorMsg ? "#fca5a5" : "#fde68a",
            fontSize: "0.84rem",
            background: errorMsg ? "rgba(239,68,68,0.1)" : "rgba(245,158,11,0.1)",
          }}
        >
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
          onSelectCoordinate={handleSelectCoord}
          onSelectIndiaCity={handleSelectIndiaCity}
        />

        <div className="right-col">
          {viewMode === "india" ? (
            indiaOverview ? (
              <div className="card">
                <div className="card-header">
                  <h2>India Live Coverage (0 API Keys)</h2>
                  <button
                    type="button"
                    className="btn"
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
                <p className="india-note">{indiaOverview.source_note}</p>
                <div className="india-table-wrap">
                  <table className="india-table">
                    <thead>
                      <tr>
                        <th>Airshed City</th>
                        <th>Live Stns</th>
                        <th>Mean PM2.5</th>
                        <th>CPCB AQI</th>
                        <th>API Key?</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {indiaOverview.cities.map((c) => (
                        <tr key={c.slug}>
                          <td>
                            <strong>{c.city}</strong>
                          </td>
                          <td>{c.station_count}</td>
                          <td>{c.mean_pm25 != null ? `${c.mean_pm25} µg/m³` : "—"}</td>
                          <td>{c.aqi != null ? `${c.aqi} (${c.aqi_category})` : c.aqi_category}</td>
                          <td>
                            <span className="pill-free">None Needed</span>
                          </td>
                          <td>
                            {c.trained ? (
                              <button
                                type="button"
                                className="btn btn-active"
                                onClick={() => handleSelectIndiaCity(c.city)}
                              >
                                Inspect 0.01° Grid
                              </button>
                            ) : (
                              <span className="badge">Live Data Ready</span>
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
                    className="btn"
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
                <p className="india-note">
                  {indiaError
                    ? `Failed to load /api/india (${indiaError}). Restart the backend server so it serves the latest routes.`
                    : "Loading All-India CPCB station data…"}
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
                      ? "Live Attribution"
                      : "Cached Attribution"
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
