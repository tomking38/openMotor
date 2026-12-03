"""Simulate each motor at its fitted erosion parameter and draw the overlays.

The summary PNGs only need the CSVs. These figures need one more simulation
per model (plus a zero-erosion baseline) so the plotted curve is the curve
whose RMSE is printed in the legend. ``--jobs`` spreads that work across
processes. ``--skip-thrust-curves`` leaves it out.
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from erosion_fit.cea_families import normalize_family, parse_weights, resolve_jobs
from erosion_fit.family_plotting import (
    SUMMARY_MODELS,
    family_slug,
    load_result_tables,
    plot_family_sheet,
    plot_motor_thrust,
    safe_filename,
    select_chemistry,
)
from erosion_fit.global_fit import MotorCase, evaluate_case, param_name

# constantScale is included so the ke fit is on the same axes as S.
CURVE_MODELS: Tuple[str, ...] = SUMMARY_MODELS


def _init_worker(recipes: Sequence[Dict[str, Any]]) -> None:
    if not recipes:
        return
    from motorlib.cea import build_pressure_table

    for recipe in recipes:
        build_pressure_table(recipe)


def _eval_curve(payload: Dict[str, Any]) -> Dict[str, Any]:
    """One simulation. Picklable. Returns arrays, not the motor result object."""
    case: MotorCase = payload["case"]
    model = str(payload["model"])
    value = float(payload["value"])
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            row = evaluate_case(
                case,
                model,
                value,
                weights=payload.get("weights"),
                timestep=float(payload["timestep"]),
            )
    except Exception as exc:  # noqa: BLE001
        return _failed(payload, f"{type(exc).__name__}: {exc}")
    if row.get("failure"):
        return _failed(payload, str(row.get("failure")))
    series = row.get("series") or {}
    time = series.get("t")
    force = series.get("f")
    if time is None or force is None:
        return _failed(payload, "simulation did not return a thrust curve")
    return {
        "ok": True,
        "designation": case.designation,
        "family": str((case.entry or {}).get("prop_info") or ""),
        "label": payload["label"],
        "model": model,
        "kind": payload["kind"],
        "value": value,
        "param": payload["param"],
        "source": payload.get("source") or "",
        "rmse": float(row.get("rmse")),
        "t": [float(item) for item in time],
        "f": [float(item) for item in force],
        "error": "",
    }


def _failed(payload: Mapping[str, Any], error: str) -> Dict[str, Any]:
    case = payload["case"]
    return {
        "ok": False,
        "designation": case.designation,
        "family": str((case.entry or {}).get("prop_info") or ""),
        "label": payload.get("label") or "",
        "model": payload.get("model") or "",
        "kind": payload.get("kind") or "",
        "value": payload.get("value"),
        "param": payload.get("param") or "",
        "source": payload.get("source") or "",
        "rmse": None,
        "t": [],
        "f": [],
        "error": error,
    }


def _fit_for(
    rows: Sequence[Mapping[str, Any]],
    *,
    designation: str,
    family: str,
    model: str,
) -> Tuple[Optional[Mapping[str, Any]], str]:
    """Prefer the per-motor fit. Fall back to that motor's family fit."""
    family_key = normalize_family(family)
    family_row = None
    for row in rows:
        if str(row.get("model") or "") != model:
            continue
        try:
            float(row["value"])
        except (KeyError, TypeError, ValueError):
            continue
        scope = str(row.get("scope") or "")
        if scope == "motor" and str(row.get("designation") or "") == designation:
            return row, "motor"
        if scope == "family" and normalize_family(str(row.get("family") or "")) == family_key:
            family_row = row
    if family_row is not None:
        return family_row, "family"
    return None, ""


def _tasks_for_case(
    case: MotorCase,
    rows: Sequence[Mapping[str, Any]],
    *,
    weights: Optional[Dict[str, float]],
    timestep: float,
) -> List[Dict[str, Any]]:
    family = str((case.entry or {}).get("prop_info") or "")
    tasks = [
        {
            "case": case,
            "model": "constantScale",
            "value": 0.0,
            "kind": "baseline",
            "label": "no erosion",
            "param": "erosion_coeff",
            "source": "",
            "weights": weights,
            "timestep": timestep,
        }
    ]
    for model in CURVE_MODELS:
        row, source = _fit_for(rows, designation=case.designation, family=family, model=model)
        if row is None:
            continue
        tasks.append(
            {
                "case": case,
                "model": model,
                "value": float(row["value"]),
                "kind": "fit",
                "label": model,
                "param": param_name(model),
                "source": source,
                "weights": weights,
                "timestep": timestep,
            }
        )
    return tasks


def _run_tasks(tasks: List[Dict[str, Any]], jobs: int, recipes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not tasks:
        return []
    if jobs <= 1 or len(tasks) == 1:
        results = []
        for index, task in enumerate(tasks, start=1):
            print(
                f"  thrust [{index}/{len(tasks)}] {task['case'].designation} {task['label']}",
                flush=True,
            )
            results.append(_eval_curve(task))
        return results

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    try:
        context = mp.get_context("fork")
    except ValueError:
        context = mp.get_context("spawn")
    print(f"  simulating {len(tasks)} thrust curves on {jobs} workers", flush=True)
    results: List[Optional[Dict[str, Any]]] = [None] * len(tasks)
    with ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=context,
        initializer=_init_worker,
        initargs=(list(recipes),),
    ) as pool:
        futures = {pool.submit(_eval_curve, task): index for index, task in enumerate(tasks)}
        done = 0
        for future in as_completed(futures):
            done += 1
            index = futures[future]
            try:
                results[index] = future.result()
            except Exception as exc:  # noqa: BLE001
                results[index] = _failed(tasks[index], f"{type(exc).__name__}: {exc}")
            print(f"  thrust [{done}/{len(tasks)}] {tasks[index]['case'].designation}", flush=True)
    return [item for item in results if item is not None]


def _order_curves(curves: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rank = {"baseline": 0}
    for index, model in enumerate(CURVE_MODELS, start=1):
        rank[model] = index

    def key(curve: Mapping[str, Any]) -> int:
        if curve.get("kind") == "baseline":
            return 0
        return rank.get(str(curve.get("model") or ""), 99)

    return sorted((dict(curve) for curve in curves), key=key)


def write_thrust_curve_figures(
    output_dir: str,
    cases: Sequence[MotorCase],
    fit_rows: Sequence[Mapping[str, Any]],
    *,
    jobs: int,
    weights: Optional[Dict[str, float]],
    timestep: float,
    chemistry: str,
    recipes: Sequence[Dict[str, Any]] = (),
    disambiguate: bool = False,
    dpi: int = 180,
) -> List[str]:
    """Write per-motor PNGs and one contact sheet per propellant family."""
    tasks: List[Dict[str, Any]] = []
    for case in cases:
        tasks.extend(_tasks_for_case(case, fit_rows, weights=weights, timestep=timestep))
    if not tasks:
        print("WARNING: no fitted parameters to simulate for thrust curves.", flush=True)
        return []
    simulated = _run_tasks(tasks, jobs, recipes)
    by_motor: Dict[str, List[Dict[str, Any]]] = {}
    for row in simulated:
        if row.get("error"):
            print(
                f"  WARNING: thrust curve {row.get('designation')} {row.get('label')}: {row.get('error')}",
                flush=True,
            )
        by_motor.setdefault(str(row.get("designation") or ""), []).append(row)

    curve_dir = os.path.join(output_dir, "figures", "thrust_curves")
    sheet_dir = os.path.join(output_dir, "figures", "thrust_curves_by_family")
    os.makedirs(curve_dir, exist_ok=True)
    os.makedirs(sheet_dir, exist_ok=True)
    written: List[str] = []
    sheets: Dict[str, List[Dict[str, Any]]] = {}
    for case in cases:
        curves = _order_curves(by_motor.get(case.designation, []))
        family = str((case.entry or {}).get("prop_info") or "unknown")
        name = safe_filename(case.designation)
        if disambiguate:
            name = f"{name}_{safe_filename(chemistry)}"
        path = os.path.join(curve_dir, name + ".png")
        plot_motor_thrust(
            path,
            designation=case.designation,
            family=family,
            t_meas=case.t_meas,
            f_meas=case.f_meas,
            curves=curves,
            dpi=dpi,
        )
        if os.path.isfile(path):
            written.append(os.path.abspath(path))
        sheets.setdefault(family, []).append(
            {
                "designation": case.designation,
                "t_meas": case.t_meas,
                "f_meas": case.f_meas,
                "curves": curves,
            }
        )
    for family, motors in sheets.items():
        slug = family_slug(family)
        if disambiguate:
            slug = f"{slug}_{family_slug(chemistry)}"
        path = os.path.join(sheet_dir, slug + ".png")
        plot_family_sheet(path, family=family, motors=motors, dpi=min(dpi, 170))
        if os.path.isfile(path):
            written.append(os.path.abspath(path))
    return written


def replot_thrust_curves(args: Any) -> int:
    """Rebuild thrust-curve PNGs from an existing CSV directory.

    Summary figures are the caller's job. This loads the motors named in the
    CSVs, applies the same chemistry, and simulates the saved parameters.
    """
    from erosion_fit.catalog import load_catalog, select_motors
    from erosion_fit.family_fit import _load_cases, _prewarm_cea, _spot_check_cea, _with_chemistry

    output_dir = args.output_dir
    motor_rows, family_rows = load_result_tables(output_dir)
    if not motor_rows and not family_rows:
        print(f"No per_motor.csv or per_family.csv in {output_dir}")
        return 1
    chemistry = select_chemistry(list(motor_rows) + list(family_rows))
    motor_rows = [row for row in motor_rows if not chemistry or str(row.get("chemistry") or chemistry) == chemistry]
    family_rows = [row for row in family_rows if not chemistry or str(row.get("chemistry") or chemistry) == chemistry]
    names: List[str] = []
    for row in motor_rows:
        name = str(row.get("designation") or "").strip()
        if name and name not in names:
            names.append(name)
    if not names:
        for row in family_rows:
            for name in str(row.get("motors") or "").split(","):
                name = name.strip()
                if name and name not in names:
                    names.append(name)
    if not names:
        print("The CSV files do not name any motors to re-simulate.")
        return 1
    if chemistry == "cea":
        from motorlib.cea import availability_message, cea_available

        if not cea_available():
            print(availability_message())
            return 2

    catalog = load_catalog(args.catalog)
    defaults = catalog.get("defaults") or {}
    motors = select_motors(catalog, names=names)
    if not motors:
        print("None of the CSV motors are enabled in the catalog.")
        return 1
    print(f"Replot thrust curves for {len(motors)} motor(s), chemistry={chemistry or 'unknown'}", flush=True)
    cases, failures = _load_cases(motors, defaults, args.cache)
    for item in failures:
        print(f"  WARNING: {item}", flush=True)
    if not cases:
        print("No motors could be prepared.")
        return 1
    prepared = [_with_chemistry(case, chemistry or "legacy") for case in cases]
    recipes: List[Dict[str, Any]] = []
    if chemistry == "cea":
        recipes = _prewarm_cea(prepared)
        _spot_check_cea(prepared)
    try:
        weights = parse_weights(args.weights)
    except ValueError as exc:
        print(str(exc))
        return 1
    written = write_thrust_curve_figures(
        output_dir,
        prepared,
        list(motor_rows) + list(family_rows),
        jobs=resolve_jobs(int(args.jobs)),
        weights=weights,
        timestep=float(args.timestep),
        chemistry=chemistry or "legacy",
        recipes=recipes,
        disambiguate=False,
    )
    for path in written:
        print(path, flush=True)
    return 0 if written else 1
