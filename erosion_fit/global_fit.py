"""Global (shared-parameter) throat-erosion fitting across many motors.

Unlike ``fit_erosion`` (one free ``erosionCoeff`` per motor), this module holds
geometry + measured curves in memory and optimises a **single** free parameter
shared by every motor — appropriate when nozzles share the same phenolic
material family.

Free parameter by model
    constantScale  → erosionCoeff  [m/(s·Pa)]
    geisler/bartz/evans* → erosionScale (dimensionless)

Per-motor ``fit_erosion.py`` is unchanged; this path is additive.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

from .cea_families import LOG10_XATOL

from .catalog import enrich_from_pdfs, geometry_complete, motor_to_si
from .metrics import score
from .propellants import propellant_from_designation, propellant_name
from .simulate import run_sim
from .thrustcurve import download_samples, measured_stats, search_motor

PSI = 6894.757

# Models the global fitter knows how to sweep
EMPIRICAL_MODELS = ("geisler", "bartz", "evansNonmetal", "evansMetal")
ALL_MODELS = ("constantScale",) + EMPIRICAL_MODELS


@dataclass
class MotorCase:
    """One motor ready for repeated sims under different erosion parameters."""

    designation: str
    entry: Dict[str, Any]
    si: Dict[str, Any]
    prop: Dict[str, Any]
    t_meas: np.ndarray
    f_meas: np.ndarray
    meas_stats: Dict[str, float]
    nozzle_pn: str = ""
    nozzle_family: str = "unknown"
    diameter_mm: Optional[float] = None
    curve_meta: Dict[str, Any] = field(default_factory=dict)


def nozzle_family_from_pn(part_number: Optional[str]) -> str:
    if not part_number:
        return "unknown"
    return str(part_number).split("-", 1)[0]


def prepare_case(
    entry: Dict[str, Any],
    defaults: Dict[str, Any],
    cache_dir: str,
) -> MotorCase:
    """Enrich geometry, fetch thrustcurve, build SI + propellant props."""
    entry = enrich_from_pdfs(entry, cache_dir)
    if not geometry_complete(entry):
        raise ValueError(
            "Incomplete geometry for {} (need grains + throat/exit/throat_length)".format(
                entry.get("designation")
            )
        )
    si = motor_to_si(entry, defaults)
    prop = propellant_from_designation(entry["designation"], entry.get("prop_info"))
    meta = search_motor(
        entry["designation"], defaults.get("manufacturer", "AeroTech"), cache_dir=cache_dir
    )
    t_meas, f_meas, file_meta = download_samples(
        meta["motorId"],
        prefer_source=defaults.get("curve_source", "mfr"),
        cache_dir=cache_dir,
    )
    ms = measured_stats(t_meas, f_meas)
    if meta.get("totImpulseNs"):
        ms["impulse"] = float(meta["totImpulseNs"])
    if meta.get("burnTimeS"):
        ms["burn_time"] = float(meta["burnTimeS"])
    if meta.get("maxThrustN"):
        ms["peak"] = float(meta["maxThrustN"])
    if meta.get("avgThrustN"):
        ms["avg_thrust"] = float(meta["avgThrustN"])

    pn = str((entry.get("nozzle") or {}).get("part_number") or "")
    return MotorCase(
        designation=entry["designation"],
        entry=entry,
        si=si,
        prop=prop,
        t_meas=np.asarray(t_meas, dtype=float),
        f_meas=np.asarray(f_meas, dtype=float),
        meas_stats=ms,
        nozzle_pn=pn,
        nozzle_family=nozzle_family_from_pn(pn),
        diameter_mm=entry.get("diameter_mm"),
        curve_meta={
            "thrustcurve_motor_id": meta.get("motorId"),
            "curve_format": file_meta.get("format"),
            "curve_source": file_meta.get("source"),
            "propellant": propellant_name(prop),
        },
    )


def _param_kwargs(model: str, value: float) -> Dict[str, Any]:
    model = model or "constantScale"
    if model == "constantScale":
        return {"erosion_model": model, "erosion_coeff": float(value), "erosion_scale": 0.0}
    return {"erosion_model": model, "erosion_coeff": 0.0, "erosion_scale": float(value)}


def param_name(model: str) -> str:
    return "erosion_coeff" if model == "constantScale" else "erosion_scale"


# Positive search intervals. ``0`` is not inside the log10 bracket (log10(0)
# is undefined); ``fit_global_parameter`` still evaluates it and keeps it when
# no erosion beats every positive trial. ``S`` stays the dimensionless
# multiplier on the literature baseline in ``motorlib.erosion``.
_MODEL_BOUNDS = {
    "constantScale": (1e-12, 5e-8),
    "bartz": (1e-3, 100.0),
    "evansNonmetal": (1e-2, 1000.0),
    "geisler": (1e-2, 1000.0),
    "evansMetal": (1e-2, 1000.0),
}


def default_bounds(model: str) -> Tuple[float, float]:
    """Model-specific positive bounds for the log10 search."""
    return _MODEL_BOUNDS.get(model or "constantScale", (1e-2, 1000.0))


def resolve_search_bounds(
    model: str,
    bounds: Tuple[float, float],
    search: str = "log10",
) -> Tuple[float, float]:
    """Interval actually passed to ``minimize_scalar``.

    A non-positive lower bound cannot be a log10 endpoint. The continuous
    search then starts at the model's positive floor (still below ``hi``)
    and the caller evaluates ``0`` separately.
    """
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(f"bounds require finite lo < hi, got {(lo, hi)}")
    if search != "log10" or lo > 0.0:
        return (lo, hi)
    floor = float(default_bounds(model)[0])
    if not (0.0 < floor < hi):
        floor = hi * 1e-6
    return (floor, hi)


def _value_key(value: float) -> float:
    """Cache key with significant digits, not decimal places.

    ``round(1e-12, 12)`` is ``0``, which would collapse the ke floor onto the
    explicit zero-erosion candidate.
    """
    value = float(value)
    if value == 0.0 or not math.isfinite(value):
        return value
    return float(f"{value:.12g}")


def minimize_on_scale(
    objective: Callable[[float], float],
    bounds: Tuple[float, float],
    *,
    search: str = "log10",
    maxiter: int = 25,
    model: str = "",
) -> Dict[str, Any]:
    """Minimize ``objective`` on a linear or log10 bracket.

    ``objective(0)`` is always evaluated. It replaces the bracket result when
    it is strictly better, so a motor that wants no erosion can still select
    ``0`` even though that point is outside the positive log10 interval.
    """
    search = (search or "log10").lower()
    if search not in ("log10", "linear"):
        raise ValueError(f"search must be 'log10' or 'linear', got {search!r}")
    lo, hi = float(bounds[0]), float(bounds[1])
    search_lo, search_hi = resolve_search_bounds(model, (lo, hi), search)
    zero_objective = float(objective(0.0))
    if search == "log10":
        result = minimize_scalar(
            lambda log_v: float(objective(10.0 ** float(log_v))),
            bounds=(math.log10(search_lo), math.log10(search_hi)),
            method="bounded",
            options={"xatol": LOG10_XATOL, "maxiter": int(maxiter)},
        )
        candidate = 10.0 ** float(result.x)
        xatol: float = LOG10_XATOL
    else:
        xatol = max(abs(search_hi) * 1e-3, 1e-14)
        result = minimize_scalar(
            lambda value: float(objective(float(value))),
            bounds=(search_lo, search_hi),
            method="bounded",
            options={"xatol": xatol, "maxiter": int(maxiter)},
        )
        candidate = float(result.x)
    candidate_objective = float(objective(candidate))
    picked_zero = zero_objective < candidate_objective
    return {
        "value": 0.0 if picked_zero else float(candidate),
        "candidate": float(candidate),
        "picked_zero": picked_zero,
        "search": search,
        "bounds": (lo, hi),
        "search_bounds": (float(search_lo), float(search_hi)),
        "success": bool(result.success),
        "message": str(result.message),
        "nfev": int(getattr(result, "nfev", 0)),
        "xatol": xatol,
        "maxiter": int(maxiter),
    }


def _failed_case_row(case: MotorCase, model: str, value: float, reason: str) -> Dict[str, Any]:
    """A simulation that did not produce a thrust curve.

    The objective matches ``metrics._degenerate_score`` so the optimizer walks
    away from it instead of treating the failure as a perfect fit.
    """
    from .metrics import DEGENERATE_OBJECTIVE

    penalty = DEGENERATE_OBJECTIVE
    return {
        "designation": case.designation,
        "model": model,
        param_name(model): float(value),
        "erosion_coeff": float(value) if model == "constantScale" else 0.0,
        "erosion_scale": float(value) if model != "constantScale" else 0.0,
        "objective": penalty,
        "rmse": penalty,
        "err_impulse": penalty,
        "err_burn_time": penalty,
        "err_peak": penalty,
        "degenerate": 1.0,
        "failure": reason,
        "prop_info": case.entry.get("prop_info"),
        "propellant": propellant_name(case.prop),
    }


def evaluate_case(
    case: MotorCase,
    model: str,
    value: float,
    weights: Optional[Dict[str, float]] = None,
    timestep: float = 0.001,
) -> Dict[str, Any]:
    try:
        series, stats = run_sim(
            case.si,
            prop_props=case.prop,
            timestep=timestep,
            **_param_kwargs(model, value),
        )
    except Exception as exc:  # noqa: BLE001
        return _failed_case_row(case, model, value, "{}: {}".format(type(exc).__name__, exc))
    metrics = score(
        stats,
        case.meas_stats,
        case.t_meas,
        case.f_meas,
        series["t"],
        series["f"],
        weights=weights,
    )
    throat = float(case.si["throat_m"])
    exit_d = float(case.si["exit_m"])
    return {
        "designation": case.designation,
        "model": model,
        param_name(model): float(value),
        "erosion_coeff": float(value) if model == "constantScale" else 0.0,
        "erosion_scale": float(value) if model != "constantScale" else 0.0,
        "objective": metrics["objective"],
        "rmse": metrics["rmse"],
        "err_impulse": metrics["err_impulse"],
        "err_burn_time": metrics["err_burn_time"],
        "err_peak": metrics["err_peak"],
        "meas_impulse": case.meas_stats["impulse"],
        "meas_peak": case.meas_stats["peak"],
        "meas_burn_time": case.meas_stats["burn_time"],
        "sim_impulse": stats["impulse"],
        "sim_peak": stats["peak"],
        "burn_time_s": stats["burn_time"],
        "avg_pressure_pa": stats["avg_pressure"],
        "avg_pressure_psi": stats["avg_pressure"] / PSI,
        "peak_pressure_pa": stats["peak_pressure"],
        "peak_pressure_psi": stats["peak_pressure"] / PSI,
        "final_d_throat_m": stats["final_d_throat"],
        "final_d_throat_mm": stats["final_d_throat"] * 1e3,
        "throat_m": throat,
        "throat_mm": throat * 1e3,
        "exit_m": exit_d,
        "exit_mm": exit_d * 1e3,
        "expansion_ratio": (exit_d / throat) ** 2 if throat > 0 else float("nan"),
        "throat_length_m": float(case.si["throat_length_m"]),
        "throat_length_mm": float(case.si["throat_length_m"]) * 1e3,
        "grain_count": case.si["grain_count"],
        "grain_core_m": case.si["grain_core_m"],
        "grain_core_mm": float(case.si["grain_core_m"]) * 1e3,
        "diameter_mm": case.diameter_mm,
        "nozzle_pn": case.nozzle_pn,
        "nozzle_family": case.nozzle_family,
        "propellant": stats["propellant"],
        "prop_info": case.entry.get("prop_info"),
        "case": case.entry.get("case"),
        **case.curve_meta,
        "series": series,
        "stats": stats,
        "metrics": metrics,
    }


def evaluate_many(
    cases: Iterable[MotorCase],
    model: str,
    value: float,
    weights: Optional[Dict[str, float]] = None,
    timestep: float = 0.001,
) -> List[Dict[str, Any]]:
    rows = []
    for case in cases:
        rows.append(evaluate_case(case, model, value, weights=weights, timestep=timestep))
    return rows


def aggregate_metrics(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    if not rows:
        return {
            "n": 0,
            "mean_objective": float("inf"),
            "mean_rmse": float("inf"),
            "median_rmse": float("inf"),
            "mean_err_impulse": float("inf"),
            "mean_err_burn_time": float("inf"),
            "mean_err_peak": float("inf"),
            "rmse_p90": float("inf"),
        }
    obj = np.array([r["objective"] for r in rows], dtype=float)
    rmse = np.array([r["rmse"] for r in rows], dtype=float)
    return {
        "n": len(rows),
        "mean_objective": float(np.mean(obj)),
        "median_objective": float(np.median(obj)),
        "mean_rmse": float(np.mean(rmse)),
        "median_rmse": float(np.median(rmse)),
        "rmse_p90": float(np.percentile(rmse, 90)),
        "mean_err_impulse": float(np.mean([r["err_impulse"] for r in rows])),
        "mean_err_burn_time": float(np.mean([r["err_burn_time"] for r in rows])),
        "mean_err_peak": float(np.mean([r["err_peak"] for r in rows])),
    }


def fit_global_parameter(
    cases: List[MotorCase],
    model: str = "constantScale",
    bounds: Optional[Tuple[float, float]] = None,
    weights: Optional[Dict[str, float]] = None,
    timestep: float = 0.001,
    maxiter: int = 25,
    progress: Optional[Callable[[float, Dict[str, float]], None]] = None,
    search: str = "log10",
) -> Dict[str, Any]:
    """Optimise one shared parameter for ``model`` across ``cases``.

    ``search="log10"`` (the default) runs ``minimize_scalar`` on
    ``log10(parameter)`` inside the positive bounds and then keeps ``0`` when
    that no-erosion evaluation is strictly better. ``search="linear"`` is the
    previous absolute-tolerance bracket.
    """
    if not cases:
        raise ValueError("No motor cases to fit")
    model = model or "constantScale"
    if model not in ALL_MODELS:
        raise ValueError("Unknown erosion model {!r}; choose from {}".format(model, ALL_MODELS))
    bounds = bounds or default_bounds(model)
    cache: Dict[float, Dict[str, Any]] = {}

    def evaluate(value: float) -> Dict[str, Any]:
        key = _value_key(value)
        if key in cache:
            return cache[key]
        rows = evaluate_many(cases, model, key, weights=weights, timestep=timestep)
        # Drop heavy series from aggregate payload but keep metrics
        light_rows = []
        for r in rows:
            light = {k: v for k, v in r.items() if k not in ("series", "stats", "metrics")}
            light_rows.append(light)
        agg = aggregate_metrics(light_rows)
        out = {
            "value": key,
            "param": param_name(model),
            "model": model,
            "aggregate": agg,
            "rows": light_rows,
            "mean_objective": agg["mean_objective"],
        }
        cache[key] = out
        if progress is not None:
            progress(key, agg)
        return out

    baseline = evaluate(0.0)

    def objective(v: float) -> float:
        return evaluate(float(v))["mean_objective"]

    solved = minimize_on_scale(
        objective,
        bounds,
        search=search,
        maxiter=maxiter,
        model=model,
    )
    best = evaluate(float(solved["value"]))
    best["baseline"] = {
        "value": 0.0,
        "aggregate": baseline["aggregate"],
        "mean_objective": baseline["mean_objective"],
    }
    best["optimizer"] = {
        "success": bool(solved["success"]),
        "message": str(solved["message"]),
        "nfev": int(solved["nfev"]),
        "bounds": tuple(bounds),
        "search_bounds": tuple(solved["search_bounds"]),
        "search": solved["search"],
        "xatol": solved["xatol"],
        "maxiter": maxiter,
        "picked_zero": bool(solved["picked_zero"]),
        "candidate": float(solved["candidate"]),
    }
    return best


def fit_by_group(
    cases: List[MotorCase],
    group_key: Callable[[MotorCase], str],
    model: str = "constantScale",
    bounds: Optional[Tuple[float, float]] = None,
    weights: Optional[Dict[str, float]] = None,
    timestep: float = 0.001,
    min_group_size: int = 1,
    maxiter: int = 25,
    progress: Optional[Callable[[str, int, int, float, Dict[str, float]], None]] = None,
    search: str = "log10",
) -> List[Dict[str, Any]]:
    """Run an independent global fit inside each group (e.g. nozzle family)."""
    groups: Dict[str, List[MotorCase]] = defaultdict(list)
    for c in cases:
        groups[str(group_key(c))].append(c)

    names = sorted(groups.keys())
    out: List[Dict[str, Any]] = []
    for gi, name in enumerate(names, start=1):
        subset = groups[name]
        if len(subset) < min_group_size:
            continue
        print(
            "    [{}/{}] group={!r}  n_motors={}  ...".format(gi, len(names), name, len(subset)),
            flush=True,
        )

        def _group_progress(value: float, agg: Dict[str, float], _name=name) -> None:
            if progress is not None:
                progress(_name, gi, len(names), value, agg)
            else:
                print(
                    "      {} {}={:.6g}  mean_obj={:.4f}  mean_rmse={:.4f}".format(
                        _name, param_name(model), value, agg["mean_objective"], agg["mean_rmse"]
                    ),
                    flush=True,
                )

        fit = fit_global_parameter(
            subset,
            model=model,
            bounds=bounds,
            weights=weights,
            timestep=timestep,
            maxiter=maxiter,
            progress=_group_progress,
            search=search,
        )
        agg = fit["aggregate"]
        out.append(
            {
                "group": name,
                "n_motors": agg["n"],
                "model": model,
                "param": fit["param"],
                "value": fit["value"],
                "erosion_coeff": fit["value"] if model == "constantScale" else 0.0,
                "erosion_scale": fit["value"] if model != "constantScale" else 0.0,
                "mean_objective": agg["mean_objective"],
                "mean_rmse": agg["mean_rmse"],
                "median_rmse": agg["median_rmse"],
                "rmse_p90": agg["rmse_p90"],
                "mean_err_impulse": agg["mean_err_impulse"],
                "mean_err_burn_time": agg["mean_err_burn_time"],
                "mean_err_peak": agg["mean_err_peak"],
                "baseline_mean_objective": fit["baseline"]["mean_objective"],
                "motors": ",".join(c.designation for c in subset),
            }
        )
        print(
            "    [{}/{}] group={!r}  BEST {}={:.6g}  mean_rmse={:.4f}".format(
                gi, len(names), name, fit["param"], fit["value"], agg["mean_rmse"]
            ),
            flush=True,
        )
    return out
