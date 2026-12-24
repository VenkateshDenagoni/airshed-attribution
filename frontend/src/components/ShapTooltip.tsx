import type { DriverItem, ErrorBand, SankeyLink } from "../api/client";

interface ShapTooltipProps {
  selectedLink: SankeyLink | null;
  shapDrivers: Record<string, DriverItem[]>;
  errorBands: Record<string, ErrorBand>;
}

export function ShapTooltip({ selectedLink, shapDrivers, errorBands }: ShapTooltipProps) {
  const activeKey = selectedLink?.source_key && shapDrivers[selectedLink.source_key]
    ? selectedLink.source_key
    : Object.keys(shapDrivers)[0] ?? "regional";

  const drivers = selectedLink?.drivers?.length
    ? selectedLink.drivers
    : shapDrivers[activeKey] ?? [];
  const band = errorBands[activeKey];

  const title = selectedLink
    ? `${selectedLink.source} → ${selectedLink.target} (${selectedLink.value.toFixed(2)} µg/m³ ± ${selectedLink.plus_minus_pct.toFixed(1)}%)`
    : `Top Attribution Drivers · ${activeKey}`;

  return (
    <div className="shap-box">
      <h3>{title}</h3>
      {band && (
        <div style={{ color: "#94a3b8", marginBottom: "6px", fontSize: "0.78rem" }}>
          90% Credible Interval: <strong>{band.ci_low_ug.toFixed(2)}</strong> –{" "}
          <strong>{band.ci_high_ug.toFixed(2)} µg/m³</strong> (±{band.plus_minus_pct.toFixed(1)}%)
        </div>
      )}
      {drivers.length > 0 ? (
        <ul className="driver-list">
          {drivers.map((d) => (
            <li key={`${activeKey}-${d.feature}`}>
              <span style={{ color: d.direction === "up" ? "#fbbf24" : "#34d399" }}>
                {d.direction === "up" ? "▲" : "▼"}
              </span>{" "}
              {d.explanation}
            </li>
          ))}
        </ul>
      ) : (
        <div style={{ color: "#94a3b8" }}>Hover or click any Sankey link to inspect TreeSHAP drivers.</div>
      )}
    </div>
  );
}
