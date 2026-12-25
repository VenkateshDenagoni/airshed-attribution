import type { SimulateResponse } from "../api/client";

const SLIDER_DEFS: Array<{ key: string; label: string }> = [
  { key: "transport", label: "Transport (EV / Odd-Even)" },
  { key: "dust", label: "Dust & Construction" },
  { key: "waste", label: "Open Waste Burning" },
  { key: "industry", label: "Industrial Stacks" },
  { key: "dgset", label: "DG Sets" },
  { key: "residential", label: "Residential Cooking" },
  { key: "bricks", label: "Brick Kilns" },
  { key: "regional", label: "Regional Drift" },
];

interface PolicySlidersProps {
  multipliers: Record<string, number>;
  simulation: SimulateResponse | null;
  baselinePm25?: number;
  baselineAqi?: number;
  baselineCategory?: string;
  onChangeMultiplier: (key: string, value: number) => void;
  onApplyPreset: (preset: Record<string, number>) => void;
}

export function PolicySliders({
  multipliers,
  simulation,
  baselinePm25,
  baselineAqi,
  baselineCategory,
  onChangeMultiplier,
  onApplyPreset,
}: PolicySlidersProps) {
  return (
    <div className="card policy-card">
      <div className="card-header">
        <h2>Policy What-If Simulator</h2>
        <div className="preset-row">
          <button
            type="button"
            className="btn-xs"
            onClick={() =>
              onApplyPreset({
                transport: 0.65,
                dust: 0.55,
                waste: 0.25,
                industry: 0.75,
                dgset: 0.4,
                residential: 0.8,
                bricks: 0.5,
                regional: 1.0,
              })
            }
          >
            Clean Air Plan
          </button>
          <button
            type="button"
            className="btn-xs"
            onClick={() =>
              onApplyPreset({
                transport: 0.5,
                dust: 0.5,
                waste: 1.0,
                industry: 1.0,
                dgset: 0.7,
                residential: 1.0,
                bricks: 1.0,
                regional: 1.0,
              })
            }
          >
            Traffic + Dust Blitz
          </button>
          <button
            type="button"
            className="btn-xs"
            onClick={() =>
              onApplyPreset({
                transport: 1.0,
                dust: 1.0,
                waste: 1.0,
                industry: 1.0,
                dgset: 1.0,
                residential: 1.0,
                bricks: 1.0,
                regional: 1.0,
              })
            }
          >
            Reset
          </button>
          <span className="badge">
            {simulation
              ? `${simulation.inference_ms.toFixed(1)} ms${simulation.model_mode === "stage4_surrogate_coupled" ? " · Stage 4 ML" : ""}`
              : "Ready"}
          </span>
        </div>
      </div>

      {simulation ? (
        <div className="delta-banner">
          <span className="delta-pill">
            Baseline <strong>{simulation.baseline_pm25.toFixed(1)}</strong> (AQI{" "}
            {simulation.baseline_aqi})
          </span>
          <span className="delta-pill">
            <span className="delta-arrow">→</span> Simulated{" "}
            <strong>{simulation.simulated_pm25.toFixed(1)} µg/m³</strong> (AQI{" "}
            {simulation.simulated_aqi} · {simulation.simulated_category})
          </span>
          <span className={`delta-pill ${simulation.delta_pm25 <= 0 ? "delta-good" : "delta-bad"}`}>
            {simulation.delta_pm25 >= 0 ? "+" : ""}
            {simulation.delta_pm25.toFixed(1)} µg/m³ ({simulation.delta_pct >= 0 ? "+" : ""}
            {simulation.delta_pct.toFixed(1)}%, AQI {simulation.delta_aqi >= 0 ? "+" : ""}
            {simulation.delta_aqi})
          </span>
          {(simulation.baseline_sectors_ug.regional ?? 0) / Math.max(simulation.baseline_pm25, 1) > 0.72 &&
            Math.abs(simulation.delta_pct) > 0 &&
            Math.abs(simulation.delta_pct) < 5 && (
              <span className="drift-hint">
                {Math.round(
                  ((simulation.baseline_sectors_ug.regional ?? 0) / Math.max(simulation.baseline_pm25, 1)) * 100
                )}
                % is Regional Drift — tune Regional slider for larger impact
              </span>
            )}
        </div>
      ) : (
        baselinePm25 != null &&
        baselineAqi != null && (
          <div className="delta-banner">
            <span className="delta-pill">
              Baseline <strong>{baselinePm25.toFixed(1)} µg/m³</strong> (AQI {baselineAqi}
              {baselineCategory ? ` · ${baselineCategory}` : ""})
            </span>
            <span className="delta-pill">Adjust sliders or pick a preset to simulate</span>
          </div>
        )
      )}

      <div className="sliders-grid">
        {SLIDER_DEFS.map(({ key, label }) => {
          const val = multipliers[key] ?? 1.0;
          const pctDiff = Math.round((val - 1.0) * 100);
          const pctCls =
            pctDiff < 0 ? "val-good" : pctDiff > 0 ? "val-bad" : "val-neutral";
          return (
            <label key={key} className="slider-item">
              <div className="slider-top">
                <span>{label}</span>
                <strong className={pctCls}>
                  {Math.round(val * 100)}%
                  {pctDiff !== 0 ? ` (${pctDiff > 0 ? `+${pctDiff}` : pctDiff}%)` : ""}
                </strong>
              </div>
              <input
                type="range"
                min={0}
                max={1.5}
                step={0.05}
                value={val}
                onChange={(e) => onChangeMultiplier(key, parseFloat(e.target.value))}
              />
            </label>
          );
        })}
      </div>
    </div>
  );
}
