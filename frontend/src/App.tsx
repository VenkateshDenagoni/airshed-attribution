import { useCallback, useEffect, useState } from "react";
import {
  fetchAttribution,
  fetchHealth,
  postSimulate,
  type AttributionResponse,
  type HealthResponse,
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

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [coords, setCoords] = useState<{ lat: number; lon: number }>({
    lat: 17.45,
    lon: 78.45,
  });
  const [attribution, setAttribution] = useState<AttributionResponse | null>(null);
  const [simulation, setSimulation] = useState<SimulateResponse | null>(null);
  const [multipliers, setMultipliers] = useState<Record<string, number>>(DEFAULT_MULTIPLIERS);
  const [selectedLink, setSelectedLink] = useState<SankeyLink | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setHealth(h);
        setCoords({ lat: h.center_lat, lon: h.center_lon });
      })
      .catch((err: unknown) => setErrorMsg(String(err)));
  }, []);

  useEffect(() => {
    let active = true;
    fetchAttribution(coords.lat, coords.lon)
      .then((res) => {
        if (!active) return;
        setAttribution(res);
        setSelectedLink(null);
        setErrorMsg(null);
      })
      .catch((err: unknown) => {
        if (active) setErrorMsg(String(err));
      });
    return () => {
      active = false;
    };
  }, [coords.lat, coords.lon]);

  useEffect(() => {
    let active = true;
    postSimulate(coords.lat, coords.lon, multipliers, attribution?.timestamp_utc)
      .then((res) => {
        if (active) setSimulation(res);
      })
      .catch(() => {
        /* keep previous simulation if request canceled */
      });
    return () => {
      active = false;
    };
  }, [coords.lat, coords.lon, multipliers, attribution?.timestamp_utc]);

  const handleSelectCoord = useCallback((lat: number, lon: number) => {
    setCoords({ lat, lon });
  }, []);

  const handleSelectLink = useCallback((link: SankeyLink) => {
    setSelectedLink(link);
  }, []);

  const handleMultiplierChange = useCallback((key: string, value: number) => {
    setMultipliers((prev) => ({ ...prev, [key]: value }));
  }, []);

  const isPolicyActive = Object.values(multipliers).some((v) => Math.abs(v - 1.0) > 1e-3);
  const activeNodes =
    isPolicyActive && simulation ? simulation.sankey_nodes : attribution?.sankey_nodes ?? [];
  const activeLinks =
    isPolicyActive && simulation ? simulation.sankey_links : attribution?.sankey_links ?? [];

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-title">
          <h1>
            Airshed Fusion · {health?.city ?? "Pilot"} Source Attribution
          </h1>
          <p>
            Prior-Anchored 5-Stage Hybrid Engine (DAE Repair · CWT Split · Bayesian MAP · Surrogate · TreeSHAP)
          </p>
        </div>
        <div className="kpi-strip">
          <div className="kpi-pill">
            <span>Receptor PM2.5</span>
            <strong>
              {attribution ? `${attribution.total_pm25_ug.toFixed(1)} µg/m³` : "—"}
            </strong>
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
            <span>CPCB AQI</span>
            <strong>
              {attribution ? `${attribution.aqi} · ${attribution.aqi_category}` : "—"}
            </strong>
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
            <span>Stage 1 Repaired</span>
            <strong>
              {health ? `${(health.repaired_fraction * 100).toFixed(1)}%` : "—"}
            </strong>
          </div>
        </div>
      </header>

      {errorMsg && (
        <div style={{ padding: "8px 20px", color: "#fca5a5", fontSize: "0.85rem" }}>
          API Error: {errorMsg}
        </div>
      )}

      <main className="main-grid">
        <AirshedMap
          health={health}
          attribution={attribution}
          selectedLat={coords.lat}
          selectedLon={coords.lon}
          onSelectCoordinate={handleSelectCoord}
        />

        <div className="right-col">
          <SankeyFlow
            nodes={activeNodes}
            links={activeLinks}
            titleSuffix={isPolicyActive ? "Policy Scenario" : "Live Attribution"}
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
        </div>
      </main>
    </div>
  );
}
