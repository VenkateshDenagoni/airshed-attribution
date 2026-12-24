import type { DriverItem, ErrorBand, SankeyLink } from "../api/client";

interface ShapTooltipProps {
  selectedLink: SankeyLink | null;
  shapDrivers: Record<string, DriverItem[]>;
  errorBands: Record<string, ErrorBand>;
}

export function ShapTooltip({ selectedLink, shapDrivers, errorBands }: ShapTooltipProps) {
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
    : `Top Drivers · ${activeKey}`;

  return (
    <div className="card shap-card">
      <div className="card-header">
        <h2>{title}</h2>
        {band && (
          <span className="badge">
            90% CI: {band.ci_low_ug.toFixed(1)}–{band.ci_high_ug.toFixed(1)} µg/m³ (±
            {band.plus_minus_pct.toFixed(0)}%)
          </span>
        )}
      </div>
      {drivers.length > 0 ? (
        <ul className="driver-list">
          {drivers.map((d) => (
            <li key={`${activeKey}-${d.feature}`} className="driver-row">
              <span className={d.direction === "up" ? "drv-up" : "drv-down"}>
                {d.direction === "up" ? "▲" : "▼"}
              </span>
              <span>{d.explanation}</span>
            </li>
          ))}
        </ul>
      ) : (
        <div className="muted-empty">Hover or click any Sankey ribbon to inspect TreeSHAP drivers.</div>
      )}
    </div>
  );
}
