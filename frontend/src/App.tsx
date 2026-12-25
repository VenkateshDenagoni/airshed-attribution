import { useCallback, useEffect, useMemo, useState } from "react";
import {
  fetchAttribution,
  fetchHealth,
  fetchIndiaOverview,
  postSimulate,
  type AttributionResponse,
  type HealthResponse,
  type IndiaOverviewResponse,
  type PollutantKey,
  type SankeyLink,
  type SimulateResponse,
} from "./api/client";
import { AirshedMap } from "./components/AirshedMap";
import { PolicySliders } from "./components/PolicySliders";
import { SankeyFlow } from "./components/SankeyFlow";
import { ShapTooltip } from "./components/ShapTooltip";
import indiaPlacesData from "./data/indiaPlaces.json";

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

const QUICK_DESTINATIONS: Array<{
  label: string;
  cityKey?: string;
  lat: number;
  lon: number;
  zoom: number;
}> = [
  { label: "All India", lat: 21.8, lon: 79.0, zoom: 5 },
  { label: "Hyderabad", cityKey: "hyderabad", lat: 17.45, lon: 78.45, zoom: 11 },
  { label: "Bengaluru", cityKey: "bengaluru", lat: 12.97, lon: 77.59, zoom: 11 },
  { label: "Chennai", cityKey: "chennai", lat: 13.0827, lon: 80.2707, zoom: 11 },
  { label: "Kolkata", cityKey: "kolkata", lat: 22.5726, lon: 88.3639, zoom: 10 },
  { label: "Mumbai", cityKey: "mumbai", lat: 19.076, lon: 72.8777, zoom: 10 },
  { label: "Delhi", cityKey: "delhi ncr", lat: 28.6139, lon: 77.209, zoom: 10 },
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
  const [mapPollutant, setMapPollutant] = useState<PollutantKey>("pm2_5");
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
  const [remotePlaces, setRemotePlaces] = useState<
    Array<{ city: string; state: string; lat: number; lon: number }>
  >([]);

  // Load All-India live stations + wind grid + CAMS points and pre-cache trained cities
  useEffect(() => {
    fetchIndiaOverview(false, 0)
      .then((ind) => {
        setIndiaOverview(ind);
        for (const c of ind.cities.filter((ct) => ct.trained)) {
          fetchHealth(c.city)
            .then((h) => setHealthCache((prev) => ({ ...prev, [h.city.toLowerCase()]: h })))
            .catch(() => {});
        }
      })
      .catch(() => {
        /* non-fatal if /api/india initially warming up */
      });
  }, []);

  // Sync All-India station colors, heatmap, and wind grid smoothly across timeline scrubber hours
  useEffect(() => {
    const timer = window.setTimeout(
      () => {
        fetchIndiaOverview(false, hoursAgo)
          .then(setIndiaOverview)
          .catch(() => {});
      },
      hoursAgo === 0 ? 0 : 150
    );
    return () => window.clearTimeout(timer);
  }, [hoursAgo]);

  // Free Open-Meteo geocoder fallback when searching smaller Indian towns or districts (>=3 chars)
  useEffect(() => {
    const q = cityQuery.trim();
    if (q.length < 3) {
      setRemotePlaces([]);
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      fetch(
        `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(q)}&count=6&countryCode=IN&language=en&format=json`,
        { signal: controller.signal }
      )
        .then((r) => (r.ok ? r.json() : null))
        .then((data: { results?: Array<{ name?: string; admin1?: string; latitude?: number; longitude?: number }> } | null) => {
          const rows = (data?.results ?? [])
            .filter((x) => x.name && x.latitude != null && x.longitude != null)
            .map((x) => ({
              city: String(x.name),
              state: String(x.admin1 ?? ""),
              lat: Number(x.latitude),
              lon: Number(x.longitude),
            }));
          setRemotePlaces(rows);
        })
        .catch(() => {});
    }, 240);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [cityQuery]);

  // Fetch spatial attribution for current coordinate & mode/time (abort stale rapid clicks)
  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    setIsLoadingAttr(true);
    setSimulation(null);
    fetchAttribution(coords.lat, coords.lon, {
      city: "auto",
      mode: dataMode,
      hours_ago: hoursAgo,
      signal: controller.signal,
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
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (active) {
          setErrorMsg(String(err));
          setIsLoadingAttr(false);
        }
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [coords.lat, coords.lon, dataMode, hoursAgo]);

  const isPolicyActive = Object.values(multipliers).some((v) => Math.abs(v - 1.0) > 1e-3);

  // Only hit /api/simulate when policy sliders are actively modified from 100% baseline
  useEffect(() => {
    if (!attribution) return;
    if (
      Math.abs(attribution.lat - coords.lat) > 0.002 ||
      Math.abs(attribution.lon - coords.lon) > 0.002
    ) {
      return;
    }
    if (!isPolicyActive) {
      setSimulation(null);
      return;
    }
    const controller = new AbortController();
    let active = true;
    postSimulate(attribution.lat, attribution.lon, multipliers, {
      city: attribution.resolution_tier === "airshed_0.01deg" ? attribution.city : undefined,
      timestamp: attribution.timestamp_utc,
      signal: controller.signal,
    })
      .then((res) => {
        if (active) setSimulation(res);
      })
      .catch(() => {});
    return () => {
      active = false;
      controller.abort();
    };
  }, [
    attribution?.lat,
    attribution?.lon,
    attribution?.total_pm25_ug,
    attribution?.timestamp_utc,
    coords.lat,
    coords.lon,
    isPolicyActive,
    multipliers,
  ]);

  const trainedSet = useMemo(() => {
    const s = new Set(
      (indiaOverview?.cities ?? [])
        .filter((c) => c.trained)
        .map((c) => c.city.toLowerCase())
    );
    if (s.has("delhi ncr")) s.add("delhi");
    return s;
  }, [indiaOverview]);

  const searchMatches = useMemo(() => {
    const q = cityQuery.trim().toLowerCase();
    const byCity = new Map<
      string,
      { city: string; state: string; lat: number; lon: number; aqi: number | null; count: number; trained: boolean }
    >();

    for (const st of indiaOverview?.stations ?? []) {
      if (q && !st.city.toLowerCase().includes(q) && !(st.state ?? "").toLowerCase().includes(q)) {
        continue;
      }
      const key = st.city.toLowerCase();
      const cur = byCity.get(key) ?? {
        city: st.city,
        state: st.state ?? "",
        lat: st.latitude,
        lon: st.longitude,
        aqi: st.aqi,
        count: 0,
        trained: trainedSet.has(key),
      };
      cur.count += 1;
      if (cur.aqi == null && st.aqi != null) cur.aqi = st.aqi;
      byCity.set(key, cur);
    }

    for (const pl of indiaPlacesData as Array<{ city: string; state: string; lat: number; lon: number }>) {
      if (q && !pl.city.toLowerCase().includes(q) && !pl.state.toLowerCase().includes(q)) {
        continue;
      }
      const key = pl.city.toLowerCase();
      if (!byCity.has(key)) {
        byCity.set(key, {
          city: pl.city,
          state: pl.state,
          lat: pl.lat,
          lon: pl.lon,
          aqi: null,
          count: 0,
          trained: trainedSet.has(key),
        });
      }
    }

    for (const rp of remotePlaces) {
      if (q && !rp.city.toLowerCase().includes(q) && !rp.state.toLowerCase().includes(q)) {
        continue;
      }
      const key = rp.city.toLowerCase();
      if (!byCity.has(key)) {
        byCity.set(key, {
          city: rp.city,
          state: rp.state,
          lat: rp.lat,
          lon: rp.lon,
          aqi: null,
          count: 0,
          trained: trainedSet.has(key),
        });
      }
    }

    return Array.from(byCity.values())
      .sort((a, b) => Number(b.trained) - Number(a.trained) || b.count - a.count)
      .slice(0, 12);
  }, [indiaOverview, cityQuery, trainedSet, remotePlaces]);

  const handleSelectCoord = useCallback((lat: number, lon: number, autoZoom = false) => {
    setCoords({ lat, lon });
    if (autoZoom) {
      setIsIndiaOverviewView(false);
      setFlyTarget({ lat, lon, zoom: 11, nonce: Date.now() });
    }
  }, []);

  const handleQuickJump = (dest: (typeof QUICK_DESTINATIONS)[number]) => {
    setCityQuery("");
    const zoomTarget = dest.cityKey && trainedSet.has(dest.cityKey) ? 11 : dest.zoom;
    setFlyTarget({ lat: dest.lat, lon: dest.lon, zoom: zoomTarget, nonce: Date.now() });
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
              {isIndiaOverviewView && attribution && (
                <span className="tier-pill-muted">Pinned: {attribution.city}</span>
              )}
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
              const isTrainedDest = Boolean(dest.cityKey && trainedSet.has(dest.cityKey));
              const pillLabel = isTrainedDest ? `${dest.label} · 0.01°` : dest.label;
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
                  {pillLabel}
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
            <span>
              {isPolicyActive
                ? `Scenario PM2.5${isIndiaOverviewView && attribution ? ` · ${attribution.city}` : ""}`
                : `PM2.5 Attribution${isIndiaOverviewView && attribution ? ` · ${attribution.city}` : ""}`}
            </span>
            {aqiNum != null && (
              <span className={`aqi-chip ${aqiBadgeClass(aqiNum)}`}>
                AQI {aqiNum} · {aqiCat}
              </span>
            )}
          </div>
          <div className="metric-value">
            {pm25Num != null ? `${pm25Num.toFixed(1)} µg/m³` : isLoadingAttr ? "Syncing live…" : "—"}
          </div>
          {mapPollutant !== "pm2_5" && attribution?.ambient_readings?.[mapPollutant] != null ? (
            <div className="metric-sub">
              Map Ambient {mapPollutant.toUpperCase()}:{" "}
              {Number(attribution.ambient_readings[mapPollutant]).toFixed(mapPollutant === "co" ? 2 : 1)}{" "}
              {mapPollutant === "co" ? "mg/m³" : "µg/m³"}
            </div>
          ) : attribution?.ambient_readings ? (
            <div className="metric-sub">
              {[
                attribution.ambient_readings.pm10 != null ? `PM10 ${Math.round(attribution.ambient_readings.pm10)}` : null,
                attribution.ambient_readings.no2 != null ? `NO₂ ${Math.round(attribution.ambient_readings.no2)}` : null,
                attribution.ambient_readings.so2 != null ? `SO₂ ${Math.round(attribution.ambient_readings.so2)}` : null,
                attribution.ambient_readings.co != null ? `CO ${Number(attribution.ambient_readings.co).toFixed(1)}` : null,
              ]
                .filter(Boolean)
                .join(" · ")}
            </div>
          ) : null}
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
          pollutant={mapPollutant}
          scenarioDeltaPct={isPolicyActive && simulation ? simulation.delta_pct : 0}
          flyTarget={flyTarget}
          onSelectCoordinate={handleSelectCoord}
          onChangeHoursAgo={setHoursAgo}
          onChangePollutant={setMapPollutant}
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
            driverMode={attribution?.driver_mode}
            onSelectLink={handleSelectLink}
          />

          <ShapTooltip
            selectedLink={selectedLink}
            shapDrivers={attribution?.shap_drivers ?? {}}
            errorBands={attribution?.error_bands ?? {}}
            upwindCulprits={attribution?.upwind_culprits ?? []}
            advisory={attribution?.advisory}
            repairedCount={attribution?.repaired_stations_count ?? 0}
            driverMode={attribution?.driver_mode}
          />

          <PolicySliders
            multipliers={multipliers}
            simulation={simulation}
            baselinePm25={attribution?.total_pm25_ug}
            baselineAqi={attribution?.aqi}
            baselineCategory={attribution?.aqi_category}
            onChangeMultiplier={handleMultiplierChange}
            onApplyPreset={setMultipliers}
          />
        </div>
      </main>
    </div>
  );
}
