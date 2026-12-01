"""Optimize nozzle erosionCoeff against a measured thrust curve."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

from .metrics import score
from .simulate import run_sim


def fit_erosion(
    si: Dict[str, Any],
    t_meas: np.ndarray,
    f_meas: np.ndarray,
    meas_stats: Dict[str, float],
    prop_props: Optional[Dict] = None,
    coeff_bounds: Tuple[float, float] = (0.0, 5e-8),
    weights: Optional[Dict[str, float]] = None,
    timestep: float = 0.001,
) -> Dict[str, Any]:
    """
    Fit erosionCoeff (m/(s·Pa)).

    Bounds default spans from no erosion up to fairly aggressive phenolic wear.
    """

    cache: Dict[float, Dict[str, Any]] = {}

    def evaluate(coeff: float) -> Dict[str, Any]:
        key = round(float(coeff), 16)
        if key in cache:
            return cache[key]
        series, stats = run_sim(si, erosion_coeff=key, prop_props=prop_props, timestep=timestep)
        metrics = score(stats, meas_stats, t_meas, f_meas, series["t"], series["f"], weights=weights)
        out = {"coeff": key, "stats": stats, "metrics": metrics, "series": series}
        cache[key] = out
        return out

    # Baseline (no erosion)
    baseline = evaluate(0.0)

    def objective(coeff: float) -> float:
        return evaluate(float(coeff))["metrics"]["objective"]

    # Bounded scalar search; xatol kept loose — each eval is a full IB sim.
    result = minimize_scalar(
        objective,
        bounds=coeff_bounds,
        method="bounded",
        options={"xatol": max(coeff_bounds[1] * 1e-3, 1e-14), "maxiter": 25},
    )
    best = evaluate(float(result.x))
    best["baseline"] = {
        "coeff": 0.0,
        "stats": baseline["stats"],
        "metrics": baseline["metrics"],
        "series": baseline["series"],
    }
    best["optimizer"] = {
        "success": bool(result.success),
        "message": str(result.message),
        "nfev": int(getattr(result, "nfev", len(cache))),
        "bounds": coeff_bounds,
    }
    return best
