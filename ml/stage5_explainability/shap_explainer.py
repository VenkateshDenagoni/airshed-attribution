"""Stage 5: TreeSHAP driver extraction and plain-English Sankey tooltips."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap

from ml.stage4_surrogate.pmf_surrogate import POLICY_GROUPS, PerSectorSurrogate

_FEATURE_LABELS: dict[str, tuple[str, str]] = {
    "pblh_filled": ("Mixing height (PBLH)", "m"),
    "ventilation_coeff": ("Ventilation index", ""),
    "wind_speed_10m": ("Wind speed", "m/s"),
    "u_wind": ("East-west wind u", "m/s"),
    "v_wind": ("North-south wind v", "m/s"),
    "temperature_2m": ("Temperature", "°C"),
    "relative_humidity_2m": ("Relative humidity", "%"),
    "precipitation": ("Precipitation", "mm/h"),
    "c_regional_pred": ("Regional drift", "µg/m³"),
    "upwind_3km_pm25": ("Upwind 3 km emission fetch", ""),
    "prior_3km_pm25": ("Local 3 km prior load", "t/yr"),
    "prior_3km_road": ("Nearby road corridor prior", "t/yr"),
    "prior_3km_ind": ("Nearby industrial prior", "t/yr"),
    "prior_3km_dust": ("Nearby dust/construction prior", "t/yr"),
    "prior_3km_waste": ("Nearby open-burning prior", "t/yr"),
    "prior_cell_pm25": ("Grid-cell emission intensity", "t/yr"),
    "hour_sin": ("Time-of-day cycle", ""),
    "hour_cos": ("Time-of-day cycle", ""),
    "doy_sin": ("Seasonal cycle", ""),
    "doy_cos": ("Seasonal cycle", ""),
    "is_weekend": ("Weekday/weekend effect", ""),
    "latitude": ("North-south corridor", "°"),
    "longitude": ("East-west corridor", "°"),
}


@dataclass
class DriverContribution:
    feature: str
    label: str
    shap_value: float
    feature_value: float
    direction: str
    explanation: str


def _format_driver_text(feature: str, shap_val: float, feat_val: float, sector: str) -> str:
    label, unit = _FEATURE_LABELS.get(feature, (feature, ""))
    verb = "raises" if shap_val >= 0 else "lowers"
    unit_str = f" {unit}" if unit else ""
    if feature in {"hour_sin", "hour_cos", "doy_sin", "doy_cos"}:
        return f"{label} {verb} {sector} ({shap_val:+.2f} µg/m³)"
    return f"{label} ({feat_val:.1f}{unit_str}) {verb} {sector} ({shap_val:+.2f} µg/m³)"


class Stage5ShapExplainer:
    """Cached TreeSHAP explainers across all 8 Stage 4 source groups (<50 ms live)."""

    def __init__(self, surrogate: PerSectorSurrogate) -> None:
        self.surrogate = surrogate
        self.feature_cols = surrogate.feature_cols
        self._explainers: dict[str, shap.TreeExplainer] = {
            grp: shap.TreeExplainer(model) for grp, model in surrogate.models.items()
        }

    def explain_point(
        self,
        feature_row: dict[str, float] | pd.Series,
        top_k: int = 3,
    ) -> tuple[dict[str, list[dict[str, Any]]], float]:
        """Extract top ``top_k`` SHAP drivers + plain-English strings per source node."""
        t0 = time.perf_counter()
        X = pd.DataFrame([{col: float(feature_row[col]) for col in self.feature_cols}])
        row_vals = X.iloc[0].to_dict()

        explanations: dict[str, list[dict[str, Any]]] = {}
        for grp in POLICY_GROUPS:
            sv = np.asarray(self._explainers[grp].shap_values(X), dtype=np.float64).reshape(-1)
            merged: dict[str, dict[str, Any]] = {}
            for idx, feat in enumerate(self.feature_cols):
                val = float(sv[idx])
                fval = float(row_vals[feat])
                if feat in {"hour_sin", "hour_cos"}:
                    key = "hour_cycle"
                    label = "Time-of-day cycle"
                elif feat in {"doy_sin", "doy_cos"}:
                    key = "seasonal_cycle"
                    label = "Seasonal cycle"
                else:
                    key = feat
                    label, _ = _FEATURE_LABELS.get(feat, (feat, ""))

                if key in merged:
                    merged[key]["shap_value"] += val
                else:
                    merged[key] = {
                        "feature": key,
                        "label": label,
                        "shap_value": val,
                        "feature_value": fval,
                        "repr_feat": feat,
                    }

            ranked = sorted(merged.values(), key=lambda d: abs(d["shap_value"]), reverse=True)[:top_k]
            drivers: list[dict[str, Any]] = []
            for item in ranked:
                val = float(item["shap_value"])
                fval = float(item["feature_value"])
                drivers.append(
                    {
                        "feature": str(item["feature"]),
                        "label": str(item["label"]),
                        "shap_value": round(val, 4),
                        "feature_value": round(fval, 3),
                        "direction": "up" if val >= 0 else "down",
                        "explanation": _format_driver_text(str(item["repr_feat"]), val, fval, grp),
                    }
                )
            explanations[grp] = drivers

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return explanations, latency_ms
