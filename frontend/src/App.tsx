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

const QUICK_DESTINATIONS: Array<{ label: string; lat: number; lon: number; zoom: number; cityArg?: string }> = [
  { label: "All India", lat: 21.8, lon: 79.0, zoom: 5 },
  { label: "Hyderabad · 0.01°", lat: 17.45, lon: 78.45, zoom: 11, cityArg: "Hyderabad" },
  { label: "Bengaluru · 0.01°", lat: 12.97, lon: 77.59, zoom: 11, cityArg: "Bengaluru" },
  { label: "Delhi", lat: 28.6139, lon: 77.209, zoom: 10 },
  { label: "Mumbai", lat: 19.076, lon: 72.8777, zoom: 10 },
  { label: "Kolkata", lat: 22.5726, lon: 88.3639, zoom: 10 },
];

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
  const [dataMode, setDataMode] = useState<"live" | "historical">("live");
  const [hoursAgo, setHoursAgo] = useState<number>(0);
  const [cityQuery, setCityQuery] = useState<string>("");
  const [showSearchMenu, setShowSearchMenu] = useState<boolean>(false);
  const [isIndiaOverviewView, setIsIndiaOverviewView] = useState<boolean>(true);

  const [coords, setCoords] = useState<{ lat: number; lon: number }>({
    lat: 17.45,
    lon: 78.45,
  });
  const [flyTarget, setFlyTarget] = useState<{
    lat: number;
    lon: number;
    zoom: number;
    nonce: number;
  } | null>(null);

  const [healthCache, setHealthCache] = useState<Record<string, HealthResponse>>({});
  const [indiaOverview, setIndiaOverview] = useState<IndiaOverviewResponse | null>(null);
  const [attribution, setAttribution] = useState<AttributionResponse | null>(null);
  const [simulation, setSimulation] = useState<SimulateResponse | null>(null);
  const [multipliers, setMultipliers] = useState<Record<string, number>>(DEFAULT_MULTIPLIERS);
  const [selectedLink, setSelectedLink] = useState<SankeyLink | null>(null);
  const [isLoadingAttr, setIsLoadingAttr] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Load All-India live stations + wind grid + CAMS points immediately and pre-cache trained cities
  useEffect(() => {
    fetchIndiaOverview(false)
      .then(setIndiaOverview)
      .catch(() => {
        /* non-fatal if /api/india initially warming up */
      });
    for (const c of ["Hyderabad", "Bengaluru"]) {
      fetchHealth(c)
        .then((h) => setHealthCache((prev) => ({ ...prev, [h.city.toLowerCase()]: h })))
        .catch(() => {});
    }
  }, []);

  // Recompute attribution automatically whenever receptor coordinates, feed mode, or timeline change
  useEffect(() => {
    let active = true;
    setIsLoadingAttr(true);
    setSimulation(null);
    fetchAttribution(coords.lat, coords.lon, {
      city: "auto",
      mode: dataMode,
      hours_ago: hoursAgo,
    })
      .then((res) => {
        if (!active) return;
        setAttribution(res);
        setSelectedLink(null);
        setErrorMsg(null);
        setIsLoadingAttr(false);
        if (res.resolution_tier === "airshed_0.01deg" && !healthCache[res.city.toLowerCase()]) {
          fetchHealth(res.city)
            .then((h) => setHealthCache((prev) => ({ ...prev, [h.city.toLowerCase()]: h })))
            .catch(() => {});
        }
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
  }, [coords.lat, coords.lon, dataMode, hoursAgo]);

  // Synchronize Policy Simulator strictly behind resolved attribution for exact baseline parity
  useEffect(() => {
    if (!attribution) return;
    if (
      Math.abs(attribution.lat - coords.lat) > 0.002 ||
      Math.abs(attribution.lon - coords.lon) > 0.002
    ) {
      return;
    }
    let active = true;
    postSimulate(attribution.lat, attribution.lon, multipliers, {
      city: attribution.resolution_tier === "airshed_0.01deg" ? attribution.city : undefined,
      timestamp: attribution.timestamp_utc,
    })
      .then((res) => {
        if (active) setSimulation(res);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [attribution?.lat, attribution?.lon, attribution?.total_pm25_ug, attribution?.timestamp_utc, coords.lat, coords.lon, multipliers]);

  const searchMatches = useMemo(() => {
    if (!indiaOverview) return [];
    const q = cityQuery.trim().toLowerCase();
    const trainedSet = new Set(
      indiaOverview.cities.filter((c) => c.trained).map((c) => c.city.toLowerCase())
    );
    const byCity = new Map<
      string,
      { city: string; state: string; lat: number; lon: number; aqi: number | null; count: number; trained: boolean }
    >();

    for (const st of indiaOverview.stations) {
      if (q && !st.city.toLowerCase().includes(q) && !(st.state ?? "").toLowerCase().includes(q)) {
        continue;
      }
      const cur = byCity.get(st.city) ?? {
        city: st.city,
        state: st.state ?? "",
        lat: st.latitude,
        lon: st.longitude,
        aqi: st.aqi,
        count: 0,
        trained: trainedSet.has(st.city.toLowerCase()),
      };
      cur.count += 1;
      if (cur.aqi == null && st.aqi != null) cur.aqi = st.aqi;
      byCity.set(st.city, cur);
    }

    return Array.from(byCity.values())
      .sort((a, b) => Number(b.trained) - Number(a.trained) || b.count - a.count)
      .slice(0, 12);
  }, [indiaOverview, cityQuery]);

  const handleSelectCoord = useCallback((lat: number, lon: number, autoZoom = false) => {
    setCoords({ lat, lon });
    if (autoZoom) {
      setIsIndiaOverviewView(false);
      setFlyTarget({ lat, lon, zoom: 11, nonce: Date.now() });
    }
  }, []);

  const handleQuickJump = (dest: (typeof QUICK_DESTINATIONS)[number]) => {
    setCityQuery("");
    setFlyTarget({ lat: dest.lat, lon: dest.lon, zoom: dest.zoom, nonce: Date.now() });
    if (dest.zoom >= 9) {
      setIsIndiaOverviewView(false);
      setCoords({ lat: dest.lat, lon: dest.lon });
    } else {
      setIsIndiaOverviewView(true);
    }
  };

  const handleSearchPick = (item: { city: string; lat: number; lon: number; trained: boolean }) => {
    setCityQuery(item.city);
    setShowSearchMenu(false);
    setIsIndiaOverviewView(false);
    setCoords({ lat: item.lat, lon: item.lon });
    setFlyTarget({
      lat: item.lat,
      lon: item.lon,
      zoom: item.trained ? 11 : 10,
      nonce: Date.now(),
    });
  };

  const handleSelectLink = useCallback((link: SankeyLink) => {
    setSelectedLink(link);
  }, []);

  const handleMultiplierChange = useCallback((key: string, value: number) => {
    setMultipliers((prev) => ({ ...prev, [key]: value }));
  }, []);

  const activeHealth = useMemo(() => {
    if (!attribution || attribution.resolution_tier !== "airshed_0.01deg") return null;
    return healthCache[attribution.city.toLowerCase()] ?? null;
  }, [attribution, healthCache]);

  const isPolicyActive = Object.values(multipliers).some((v) => Math.abs(v - 1.0) > 1e-3);
  const activeNodes =
    isPolicyActive && simulation ? simulation.sankey_nodes : attribution?.sankey_nodes ?? [];
  const activeLinks =
    isPolicyActive && simulation ? simulation.sankey_links : attribution?.sankey_links ?? [];

  const pm25Num = isPolicyActive && simulation ? simulation.simulated_pm25 : attribution?.total_pm25_ug;
  const aqiNum = isPolicyActive && simulation ? simulation.simulated_aqi : attribution?.aqi;
  const aqiCat = isPolicyActive && simulation ? simulation.simulated_category : attribution?.aqi_category;

  const regUg = attribution?.regional_pm25_ug ?? 0;
  const locUg = attribution?.local_pm25_ug ?? 0;
  const totSplit = Math.max(regUg + locUg, 1e-6);
  const regSharePct = Math.round((regUg / totSplit) * 100);
  const locSharePct = 100 - regSharePct;

  const tierLabel =
    attribution?.resolution_tier === "airshed_0.01deg"
      ? "0.01° City Airshed"
      : "National Live Hybrid";

  return (
    <div className="app-shell">
      <header className="navbar">
        <div className="brand">
          <span className="brand-dot" />
          <div>
            <h1>
              Airshed Fusion ·{" "}
              {isIndiaOverviewView ? "All-India Overview" : attribution ? attribution.city : "All-India Live"}
              <span className="tier-pill">{tierLabel}</span>
            </h1>
            <p>
              Always-Live All-India Source Attribution · Zero API Keys (CPCB · Open-Meteo CAMS · Climate TRACE · FIRMS)
            </p>
          </div>
        </div>

        <div className="controls-bar">
          <div className="search-wrap">
            <input
              type="search"
              className="city-search-nav"
              placeholder="Search any Indian city…"
              value={cityQuery}
              onFocus={() => setShowSearchMenu(true)}
              onBlur={() => window.setTimeout(() => setShowSearchMenu(false), 180)}
              onChange={(e) => {
                setCityQuery(e.target.value);
                setShowSearchMenu(true);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && searchMatches.length > 0) {
                  handleSearchPick(searchMatches[0]);
                }
              }}
            />
            {showSearchMenu && searchMatches.length > 0 && (
              <div className="search-dropdown">
                {searchMatches.map((m) => (
                  <button
                    key={m.city}
                    type="button"
                    className="search-item"
                    onMouseDown={() => handleSearchPick(m)}
                  >
                    <span>
                      <strong>{m.city}</strong>
                      {m.state ? <small> · {m.state}</small> : null}
                    </span>
                    <span className="search-meta">
                      {m.trained && <span className="tier-pill-sm">0.01°</span>}
                      {m.aqi != null && (
                        <span className={`aqi-chip ${aqiBadgeClass(m.aqi)}`}>AQI {m.aqi}</span>
                      )}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="quick-pills">
            {QUICK_DESTINATIONS.map((dest) => {
              const isActivePill =
                (dest.zoom < 9 && isIndiaOverviewView) ||
                (!isIndiaOverviewView &&
                  Math.abs(coords.lat - dest.lat) < 0.08 &&
                  Math.abs(coords.lon - dest.lon) < 0.08);
              return (
                <button
                  key={dest.label}
                  type="button"
                  className={`btn-xs ${isActivePill ? "btn-primary" : ""}`}
                  onClick={() => handleQuickJump(dest)}
                >
                  {dest.label}
                </button>
              );
            })}
          </div>

          <div className="segmented">
            <button
              type="button"
              className={`seg-btn ${dataMode === "live" ? "active" : ""}`}
              onClick={() => {
                setDataMode("live");
                setHoursAgo(0);
              }}
            >
              Live
            </button>
            <button
              type="button"
              className={`seg-btn ${dataMode === "historical" ? "active" : ""}`}
              onClick={() => setDataMode("historical")}
            >
              Archive
            </button>
          </div>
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
            {pm25Num != null ? `${pm25Num.toFixed(1)} µg/m³` : isLoadingAttr ? "Syncing live…" : "—"}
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
            <span>Feed Provenance</span>
            {attribution && (
              <span className="metric-sub">{attribution.inference_ms.toFixed(0)} ms</span>
            )}
          </div>
          <div className={`metric-value-sm ${attribution?.data_mode === "live" ? "text-live" : ""}`}>
            {attribution
              ? `${attribution.data_mode === "live" ? "LIVE" : "CACHED"}${
                  hoursAgo > 0 ? ` (-${hoursAgo}h)` : ""
                } · ${formatUtcShort(attribution.timestamp_utc)}`
              : "Syncing live…"}
          </div>
        </div>
      </section>

      {errorMsg && <div className="alert-bar alert-err">API Error: {errorMsg}</div>}

      <main className="main-grid">
        <AirshedMap
          health={activeHealth}
          indiaOverview={indiaOverview}
          attribution={attribution}
          selectedLat={coords.lat}
          selectedLon={coords.lon}
          hoursAgo={hoursAgo}
          flyTarget={flyTarget}
          onSelectCoordinate={handleSelectCoord}
          onChangeHoursAgo={setHoursAgo}
        />

        <div className="right-col">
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
            upwindCulprits={attribution?.upwind_culprits ?? []}
            advisory={attribution?.advisory}
            repairedCount={attribution?.repaired_stations_count ?? 0}
          />

          <PolicySliders
            multipliers={multipliers}
            simulation={simulation}
            onChangeMultiplier={handleMultiplierChange}
            onApplyPreset={setMultipliers}
          />
        </div>
      </main>
    </div>
  );
}
