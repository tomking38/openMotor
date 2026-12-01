"""Compare simulated vs measured thrust curves."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def align_and_interpolate(
    t_ref: np.ndarray,
    y_ref: np.ndarray,
    t_sim: np.ndarray,
    y_sim: np.ndarray,
    n: int = 400,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample both curves onto a common time grid after shifting to thrust rise."""

    def start_time(t, y):
        if len(y) == 0 or np.max(y) <= 0:
            return float(t[0]) if len(t) else 0.0
        thresh = 0.05 * np.max(y)
        idx = np.argmax(y >= thresh)
        return float(t[idx])

    t0_ref = start_time(t_ref, y_ref)
    t0_sim = start_time(t_sim, y_sim)
    tr = np.asarray(t_ref, dtype=float) - t0_ref
    ts = np.asarray(t_sim, dtype=float) - t0_sim
    t_end = min(float(tr[-1]), float(ts[-1]))
    if t_end <= 0:
        grid = np.linspace(0, 1, n)
        return grid, np.zeros(n), np.zeros(n)
    grid = np.linspace(0.0, t_end, n)
    yr = np.interp(grid, tr, y_ref, left=0.0, right=0.0)
    ys = np.interp(grid, ts, y_sim, left=0.0, right=0.0)
    return grid, yr, ys


def curve_rmse(y_ref: np.ndarray, y_sim: np.ndarray) -> float:
    if len(y_ref) == 0:
        return float("inf")
    scale = max(float(np.max(np.abs(y_ref))), 1.0)
    return float(np.sqrt(np.mean((y_sim - y_ref) ** 2)) / scale)


def relative_error(sim: float, meas: float) -> float:
    if meas == 0:
        return abs(sim - meas)
    return abs(sim - meas) / abs(meas)


def score(
    sim_stats: Dict[str, float],
    meas_stats: Dict[str, float],
    t_meas: np.ndarray,
    f_meas: np.ndarray,
    t_sim: np.ndarray,
    f_sim: np.ndarray,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Weighted multi-metric objective (lower is better)."""
    w = {
        "rmse": 1.0,
        "impulse": 0.5,
        "burn_time": 0.5,
        "peak": 0.25,
    }
    if weights:
        w.update(weights)

    _, yr, ys = align_and_interpolate(t_meas, f_meas, t_sim, f_sim)
    rmse = curve_rmse(yr, ys)
    e_imp = relative_error(sim_stats["impulse"], meas_stats["impulse"])
    e_bt = relative_error(sim_stats["burn_time"], meas_stats["burn_time"])
    e_pk = relative_error(sim_stats["peak"], meas_stats["peak"])
    total = w["rmse"] * rmse + w["impulse"] * e_imp + w["burn_time"] * e_bt + w["peak"] * e_pk
    return {
        "objective": total,
        "rmse": rmse,
        "err_impulse": e_imp,
        "err_burn_time": e_bt,
        "err_peak": e_pk,
    }
