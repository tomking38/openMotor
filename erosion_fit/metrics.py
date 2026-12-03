"""Compare simulated vs measured thrust curves."""

from __future__ import annotations

import math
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


# A failed or empty simulation must not look like a perfect thrust match.
# Normal objectives on these motors are well below 1.
DEGENERATE_OBJECTIVE = 1.0e3


def _curve_usable(t: np.ndarray, thrust: np.ndarray) -> bool:
    """True when a thrust curve has a finite, positive pulse over a time span."""
    time = np.asarray(t, dtype=float)
    force = np.asarray(thrust, dtype=float)
    if time.size < 2 or force.size != time.size:
        return False
    if not np.isfinite(time).all() or not np.isfinite(force).all():
        return False
    if float(time[-1] - time[0]) <= 0.0:
        return False
    peak = float(np.max(force))
    return math.isfinite(peak) and peak > 0.0


def curves_overlap(t_meas: np.ndarray, f_meas: np.ndarray, t_sim: np.ndarray, f_sim: np.ndarray) -> bool:
    """True when the aligned measured and simulated curves share a positive duration."""
    if not _curve_usable(t_meas, f_meas) or not _curve_usable(t_sim, f_sim):
        return False

    def start_time(time, force):
        thresh = 0.05 * float(np.max(force))
        idx = int(np.argmax(np.asarray(force) >= thresh))
        return float(np.asarray(time, dtype=float)[idx])

    t_end = min(
        float(np.asarray(t_meas, dtype=float)[-1]) - start_time(t_meas, f_meas),
        float(np.asarray(t_sim, dtype=float)[-1]) - start_time(t_sim, f_sim),
    )
    return math.isfinite(t_end) and t_end > 0.0


def curve_rmse(y_ref: np.ndarray, y_sim: np.ndarray) -> float:
    if len(y_ref) == 0:
        return float("inf")
    if not np.isfinite(y_ref).all() or not np.isfinite(y_sim).all():
        return float("inf")
    scale = max(float(np.max(np.abs(y_ref))), 1.0)
    return float(np.sqrt(np.mean((y_sim - y_ref) ** 2)) / scale)


def relative_error(sim: float, meas: float) -> float:
    if not math.isfinite(sim) or not math.isfinite(meas):
        return DEGENERATE_OBJECTIVE
    if meas == 0:
        return abs(sim - meas)
    return abs(sim - meas) / abs(meas)


def _degenerate_score() -> Dict[str, float]:
    """Objective for a sim that did not produce a usable thrust curve.

    ``align_and_interpolate`` used to replace a non-overlapping sim with zeros
    on both sides, so the RMSE of a failed burn was 0. That is a perfect score.
    Callers must treat this penalty as worse than any real residual.
    """
    return {
        "objective": DEGENERATE_OBJECTIVE,
        "rmse": DEGENERATE_OBJECTIVE,
        "err_impulse": DEGENERATE_OBJECTIVE,
        "err_burn_time": DEGENERATE_OBJECTIVE,
        "err_peak": DEGENERATE_OBJECTIVE,
        "degenerate": 1.0,
    }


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

    # No overlap (empty sim, all-zero thrust, non-finite samples) used to score
    # as RMSE 0 because both resampled curves became zeros.
    if not curves_overlap(t_meas, f_meas, t_sim, f_sim):
        return _degenerate_score()

    _, yr, ys = align_and_interpolate(t_meas, f_meas, t_sim, f_sim)
    rmse = curve_rmse(yr, ys)
    e_imp = relative_error(sim_stats["impulse"], meas_stats["impulse"])
    e_bt = relative_error(sim_stats["burn_time"], meas_stats["burn_time"])
    e_pk = relative_error(sim_stats["peak"], meas_stats["peak"])
    if not all(math.isfinite(v) for v in (rmse, e_imp, e_bt, e_pk)):
        return _degenerate_score()
    total = w["rmse"] * rmse + w["impulse"] * e_imp + w["burn_time"] * e_bt + w["peak"] * e_pk
    if not math.isfinite(total):
        return _degenerate_score()
    return {
        "objective": total,
        "rmse": rmse,
        "err_impulse": e_imp,
        "err_burn_time": e_bt,
        "err_peak": e_pk,
        "degenerate": 0.0,
    }
