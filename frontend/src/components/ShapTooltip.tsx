import type { DriverItem, ErrorBand, SankeyLink, UpwindCulprit } from "../api/client";

interface ShapTooltipProps {
  selectedLink: SankeyLink | null;
  shapDrivers: Record<string, DriverItem[]>;
  errorBands: Record<string, ErrorBand>;
  upwindCulprits: UpwindCulprit[];
  advisory?: { health_impact?: string; recommended_action?: string };
  repairedCount?: number;
  driverMode?: string;
}

export function ShapTooltip({
  selectedLink,
  shapDrivers,
  errorBands,
  upwindCulprits,
  advisory,
  repairedCount = 0,
  driverMode,
}: ShapTooltipProps) {
  const activeKey =
    selectedLink?.source_key && shapDrivers[selectedLink.source_key]
      ? selectedLink.source_key
      : Object.keys(shapDrivers)[0] ?? "regional";

  const drivers = selectedLink?.drivers?.length
    ? selectedLink.drivers
    : shapDrivers[activeKey] ?? [];
  const band = errorBands[activeKey];

  const title = selectedLink
    ? `${selectedLink.source} → ${selectedLink.target}`
    : `Drivers & Upwind Culprits · ${activeKey}`;

  return (
    <div className="card shap-card">
      <div className="card-header">
        <h2>{title}</h2>
        <div className="preset-row">
          {repairedCount > 0 && (
            <span className="badge badge-warn">{repairedCount} sensor repaired</span>
          )}
          {band && (
            <span className="badge">
              90% CI: {band.ci_low_ug.toFixed(1)}–{band.ci_high_ug.toFixed(1)} µg/m³ (±
              {band.plus_minus_pct.toFixed(0)}%)
            </span>
          )}
        </div>
      </div>

      <div className="inspector-split">
        <div className="inspector-pane">
          <div className="subhead">
            {driverMode === "cams_weather_heuristic"
              ? "Weather & CAMS Drivers (Heuristic)"
              : "Top TreeSHAP & Weather Drivers"}
          </div>
          {drivers.length > 0 ? (
            <ul className="driver-list">
              {drivers.slice(0, 3).map((d) => (
                <li key={`${activeKey}-${d.feature}`} className="driver-row">
                  <span className={d.direction === "up" ? "drv-up" : "drv-down"}>
                    {d.direction === "up" ? "▲" : "▼"}
                  </span>
                  <span>{d.explanation}</span>
                </li>
              ))}
            </ul>
          ) : (
            <div className="muted-empty">Hover Sankey ribbons to inspect drivers.</div>
          )}
        </div>

        <div className="inspector-pane">
          <div className="subhead">Top Upwind Sources &amp; Health</div>
          {upwindCulprits.length > 0 ? (
            <ul className="driver-list">
              {upwindCulprits.slice(0, 2).map((c, idx) => (
                <li key={`${c.name}-${idx}`} className="driver-row">
                  <span className={c.inside_plume ? "drv-up" : "muted-dot"}>
                    {c.kind === "fire" ? "●" : "◆"}
                  </span>
                  <span>
                    <strong>{c.name}</strong> ({c.distance_km}km {c.bearing} · {c.intensity_label}
                    {c.inside_plume ? ", upwind" : ""})
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <div className="muted-empty">No large industrial/fire hotspots within 55 km.</div>
          )}
          {advisory?.recommended_action && (
            <div className="advisory-line">{advisory.recommended_action}</div>
          )}
        </div>
      </div>
    </div>
  );
}
