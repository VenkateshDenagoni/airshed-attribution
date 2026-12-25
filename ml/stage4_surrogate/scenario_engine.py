"""Stage 4 Policy Scenario Engine: real-time what-if mitigation sliders & Indian AQI conversion."""

from __future__ import annotations

from dataclasses import dataclass

from ml.stage4_surrogate.pmf_surrogate import POLICY_GROUPS

# Indian CPCB National AQI breakpoints for 24h PM2.5 (ug/m^3 -> AQI)
_CPCB_PM25_BREAKPOINTS: tuple[tuple[float, float, int, int, str], ...] = (
    (0.0, 30.0, 0, 50, "Good"),
    (30.0, 60.0, 51, 100, "Satisfactory"),
    (60.0, 90.0, 101, 200, "Moderate"),
    (90.0, 120.0, 201, 300, "Poor"),
    (120.0, 250.0, 301, 400, "Very Poor"),
    (250.0, 500.0, 401, 500, "Severe"),
)


def compute_cpcb_pm25_aqi(pm25_ug_m3: float) -> tuple[int, str]:
    """Convert PM2.5 concentration (ug/m^3) to Indian CPCB sub-index and category."""
    c = max(0.0, float(pm25_ug_m3))
    for c_lo, c_hi, i_lo, i_hi, label in _CPCB_PM25_BREAKPOINTS:
        if c <= c_hi:
            span_c = max(c_hi - c_lo, 1e-6)
            aqi = round(((i_hi - i_lo) / span_c) * (c - c_lo) + i_lo)
            return int(aqi), label
    return 500, "Severe"


@dataclass
class ScenarioResult:
    """Baseline vs. mitigated concentrations, AQI deltas, and updated source shares."""

    baseline_sectors_ug: dict[str, float]
    simulated_sectors_ug: dict[str, float]
    baseline_pm25: float
    simulated_pm25: float
    delta_pm25: float
    delta_pct: float
    baseline_aqi: int
    baseline_category: str
    simulated_aqi: int
    simulated_category: str
    delta_aqi: int
    multipliers_applied: dict[str, float]
    model_mode: str = "linear"


def simulate_policy_scenario(
    baseline_sectors_ug: dict[str, float],
    policy_multipliers: dict[str, float] | None = None,
    *,
    secondary_coupling: float = 0.0,
    surrogate_sector_overrides: dict[str, float] | None = None,
) -> ScenarioResult:
    """Apply policy sliders with optional Stage 4 surrogate & secondary precursor coupling.

    Every unspecified group defaults to ``1.0`` (no policy intervention). Multipliers
    are clamped to ``[0.0, 2.0]``. With default ``secondary_coupling=0.0`` and no
    overrides, scaling is strictly linear so analytical unit identities hold.
    """
    raw_mult = policy_multipliers or {}
    applied = {
        grp: float(min(max(raw_mult.get(grp, 1.0), 0.0), 2.0))
        for grp in POLICY_GROUPS
    }

    base_clean = {grp: max(0.0, float(baseline_sectors_ug.get(grp, 0.0))) for grp in POLICY_GROUPS}
    sim_clean = {
        grp: round(
            float(surrogate_sector_overrides[grp])
            if surrogate_sector_overrides and grp in surrogate_sector_overrides
            else base_clean[grp] * applied[grp],
            4,
        )
        for grp in POLICY_GROUPS
    }

    if secondary_coupling > 0.0 and base_clean["regional"] > 0.0:
        precursors = ("transport", "industry", "waste", "dgset", "bricks")
        base_prec = sum(base_clean[g] for g in precursors)
        if base_prec > 0.5:
            sim_prec = sum(sim_clean[g] for g in precursors)
            prec_ratio = sim_prec / base_prec
            sec_factor = min(1.22, max(0.78, 1.0 + secondary_coupling * (prec_ratio - 1.0)))
            if abs(prec_ratio - 1.0) > 1e-4:
                sim_clean["regional"] = round(max(0.0, sim_clean["regional"] * sec_factor), 4)

    mode_lbl = (
        "stage4_surrogate_coupled"
        if surrogate_sector_overrides
        else ("nonlinear_secondary" if secondary_coupling > 0.0 else "linear")
    )

    base_tot = float(sum(base_clean.values()))
    sim_tot = float(sum(sim_clean.values()))
    delta_pm = sim_tot - base_tot
    delta_pct = (100.0 * delta_pm / base_tot) if base_tot > 1e-6 else 0.0

    base_aqi, base_cat = compute_cpcb_pm25_aqi(base_tot)
    sim_aqi, sim_cat = compute_cpcb_pm25_aqi(sim_tot)

    return ScenarioResult(
        baseline_sectors_ug={k: round(v, 4) for k, v in base_clean.items()},
        simulated_sectors_ug=sim_clean,
        baseline_pm25=round(base_tot, 3),
        simulated_pm25=round(sim_tot, 3),
        delta_pm25=round(delta_pm, 3),
        delta_pct=round(delta_pct, 2),
        baseline_aqi=base_aqi,
        baseline_category=base_cat,
        simulated_aqi=sim_aqi,
        simulated_category=sim_cat,
        delta_aqi=sim_aqi - base_aqi,
        multipliers_applied=applied,
        model_mode=mode_lbl,
    )
