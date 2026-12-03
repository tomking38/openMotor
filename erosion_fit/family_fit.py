"""Run the global erosion fitter once per propellant family and per motor.

The optimizer, objective, and default bounds are ``erosion_fit.global_fit``.
``S`` is ``erosion_scale``. ``ke`` is ``constantScale`` ``erosion_coeff``.
NASA CEA tables are built once per propellant family and reused.
"""

from __future__ import annotations

import os
import sys
import traceback
import warnings
from collections import defaultdict
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# One BLAS thread per process so a process pool does not oversubscribe, and so
# fork() after NumPy starts is less likely to deadlock.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ["PYTHONPATH"] = _ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")

from erosion_fit.catalog import load_catalog, select_motors  # noqa: E402
from erosion_fit.cea_families import (  # noqa: E402
    DEFAULT_OUTPUT_DIR,
    apply_family_cea,
    bound_hit,
    bound_proximity,
    build_spread_rows,
    filter_motors,
    format_comparison_lines,
    format_spread_table,
    mapping_for_family,
    normalize_family,
    paired_comparisons,
    parse_bounds,
    parse_family_list,
    parse_weights,
    quantity_for_model,
    render_summary_markdown,
    resolve_chemistries,
    resolve_jobs,
    resolve_models,
    validate_preset_ids,
    write_csv,
)
from erosion_fit.fit_checkpoint import (  # noqa: E402
    CheckpointStore,
    chemistry_warning,
    index_imports,
    load_ke_source,
    reject_saved_fit,
    settings_hash,
    task_key,
    task_name,
    task_settings,
)
from erosion_fit.global_fit import (  # noqa: E402
    ALL_MODELS,
    MotorCase,
    default_bounds,
    fit_global_parameter,
    prepare_case,
    resolve_search_bounds,
)
from erosion_fit.simulate import build_motor  # noqa: E402


def _init_worker(recipes: Sequence[Dict[str, Any]]) -> None:
    """Build each family CEA table once inside a spawned worker."""
    if not recipes:
        return
    from motorlib.cea import build_pressure_table

    for recipe in recipes:
        build_pressure_table(recipe)


def _slim_fit(fit: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "model": fit["model"],
        "param": fit["param"],
        "value": float(fit["value"]),
        "n": int(fit["aggregate"]["n"]),
        "mean_rmse": float(fit["aggregate"]["mean_rmse"]),
        "mean_objective": float(fit["aggregate"]["mean_objective"]),
        "baseline_objective": float(fit["baseline"]["mean_objective"]),
        "success": bool(fit["optimizer"]["success"]),
        "nfev": int(fit["optimizer"].get("nfev", 0)),
        "message": str(fit["optimizer"].get("message", "")),
    }


def _fit_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Fit one shared parameter on one motor or one family. Picklable."""
    meta = {
        "chemistry": task["chemistry"],
        "model": task["model"],
        "quantity": task["quantity"],
        "scope": task["scope"],
        "family": task["family"],
        "designation": task.get("designation") or "",
        "motors": list(task["motors"]),
        "preset_id": task.get("preset_id") or "",
        "mapping_kind": task.get("mapping_kind") or "",
        "description": task["description"],
    }
    try:
        def progress(value: float, agg: Dict[str, float]) -> None:
            if not task.get("verbose"):
                return
            print(
                "    {desc}  value={value:.6g}  mean_obj={obj:.4f}  mean_rmse={rmse:.4f}".format(
                    desc=task["description"],
                    value=value,
                    obj=agg["mean_objective"],
                    rmse=agg["mean_rmse"],
                ),
                flush=True,
            )

        # Nozzle separation fsolve warnings are the same noise fit_erosion_global.py mentions.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            fit = fit_global_parameter(
                list(task["cases"]),
                model=task["model"],
                bounds=tuple(task["bounds"]),
                weights=task["weights"],
                timestep=float(task["timestep"]),
                maxiter=int(task["maxiter"]),
                search=str(task.get("search") or "log10"),
                progress=progress if task.get("verbose") else None,
            )
        slim = _slim_fit(fit)
        search = str(fit["optimizer"].get("search") or task.get("search") or "log10")
        searched = tuple(fit["optimizer"].get("search_bounds") or task.get("search_bounds") or task["bounds"])
        status = bound_proximity(float(slim["value"]), searched, search=search)
        slim["search"] = search
        slim["bound_lo"] = float(searched[0])
        slim["bound_hi"] = float(searched[1])
        slim["at_bound"] = status if status in ("lower", "upper") else ""
        slim["near_bound"] = "lower" if status == "near_lower" else "upper" if status == "near_upper" else ""
        slim["bound_status"] = status
        return {"ok": True, "meta": meta, "result": slim}
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "meta": meta,
            "error": "{}: {}".format(type(exc).__name__, exc),
            "traceback": traceback.format_exc(),
        }


def _load_cases(
    motors: Sequence[Dict[str, Any]],
    defaults: Dict[str, Any],
    cache_dir: str,
) -> Tuple[List[MotorCase], List[str]]:
    cases: List[MotorCase] = []
    failures: List[str] = []
    for entry in motors:
        designation = entry.get("designation")
        try:
            print(f"  prepare {designation}", flush=True)
            cases.append(prepare_case(entry, defaults, cache_dir))
        except Exception as exc:  # noqa: BLE001
            message = f"{designation}: {exc}"
            failures.append(message)
            print(f"  FAILED prepare {message}", flush=True)
            traceback.print_exc()
    return cases, failures


def _with_chemistry(case: MotorCase, chemistry: str) -> MotorCase:
    """Copy the case propellant and attach CEA only for the ``cea`` chemistry."""
    prop_info = (case.entry or {}).get("prop_info")
    prop, _mapping = apply_family_cea(case.prop, prop_info)
    if chemistry != "cea":
        prop.pop("cea", None)
    return replace(case, prop=prop)


def _group_cases(cases: Sequence[MotorCase]) -> List[Tuple[str, str, List[MotorCase]]]:
    """Return (display family, normalized key, cases) in first-seen catalog order."""
    groups: Dict[str, List[MotorCase]] = defaultdict(list)
    labels: Dict[str, str] = {}
    order: List[str] = []
    for case in cases:
        raw = str((case.entry or {}).get("prop_info") or "unknown").strip() or "unknown"
        key = mapping_for_family(raw).family
        if key not in groups:
            order.append(key)
            labels[key] = raw
        groups[key].append(case)
    return [(labels[key], key, groups[key]) for key in order]


def _prewarm_cea(cases: Sequence[MotorCase]) -> List[Dict[str, Any]]:
    """Build one pressure table per distinct CEA recipe. Returns the recipes."""
    from motorlib.cea import build_pressure_table

    recipes: List[Dict[str, Any]] = []
    seen = set()
    for _label, _key, subset in _group_cases(cases):
        recipe = (subset[0].prop or {}).get("cea")
        if not isinstance(recipe, dict) or not recipe.get("useCea"):
            continue
        preset_id = str(recipe.get("presetId") or "")
        if preset_id in seen:
            continue
        seen.add(preset_id)
        recipes.append(recipe)
        family = (subset[0].entry or {}).get("prop_info")
        print(f"  CEA table {family} ({preset_id or 'recipe'}) ...", flush=True)
        table = build_pressure_table(recipe)
        warnings = list(getattr(table, "warnings", []) or [])
        if warnings:
            print("    CEA warnings: {}".format("; ".join(str(item) for item in warnings)), flush=True)
        print(f"    cached {preset_id}", flush=True)
    return recipes


def _spot_check_cea(cases: Sequence[MotorCase]) -> None:
    """Prove the motor propellant, not just the cache, is on the CEA path."""
    from motorlib.cea import P_REF_PA

    seen = set()
    for case in cases:
        recipe = (case.prop or {}).get("cea")
        if not isinstance(recipe, dict) or not recipe.get("useCea"):
            continue
        preset_id = str(recipe.get("presetId") or "")
        if preset_id in seen:
            continue
        seen.add(preset_id)
        motor = build_motor(case.si, prop_props=case.prop, timestep=0.01)
        with motor._cea_scope():
            if not motor.propellant.ceaIsActive():
                detail = getattr(motor.propellant, "_cea_runtime_error", None) or "ceaIsActive() is false"
                raise RuntimeError(f"CEA did not engage for {case.designation} ({preset_id}): {detail}")
            state = motor.propellant.getCeaErosionState(P_REF_PA)
        family = (case.entry or {}).get("prop_info")
        print(
            "  CEA check {family} via {des} ({preset}): Tc={tc:.0f} K  gamma={gamma:.3f}  "
            "X_H2O={xh2o:.3f}  Y_H2O={yh2o:.3f}  Y_OH={yoh:.4f}  mu={mu:.3e}  c*={cstar:.0f} m/s".format(
                family=family,
                des=case.designation,
                preset=preset_id,
                tc=state["tc"],
                gamma=state["gamma"],
                xh2o=state["xH2O"],
                yh2o=state["yH2O"],
                yoh=state["yOH"],
                mu=state["mu"],
                cstar=state["cstar"],
            ),
            flush=True,
        )


def _mapping_rows(cases: Sequence[MotorCase], chemistry: str) -> List[Dict[str, Any]]:
    rows = []
    for label, key, subset in _group_cases(cases):
        mapping = mapping_for_family(label)
        preset_id = mapping.preset_id if chemistry == "cea" else ""
        kind = mapping.kind if chemistry == "cea" else "legacy"
        note = mapping.note if chemistry == "cea" else "Legacy manual thermochemistry (--no-cea or baseline)."
        rows.append(
            {
                "chemistry": chemistry,
                "family": label,
                "family_key": key,
                "n_motors": len(subset),
                "motors": ",".join(case.designation for case in subset),
                "preset_id": preset_id or "",
                "kind": kind,
                "clean": bool(mapping.clean) if chemistry == "cea" else False,
                "note": note,
            }
        )
    return rows


def _print_mapping(rows: Sequence[Dict[str, Any]], chemistry: str) -> None:
    print(f"\nChemistry {chemistry}: propellant families", flush=True)
    for row in rows:
        preset = row["preset_id"] or "-"
        print(
            "  {kind:<8} {family:<24} n={n:<3} preset={preset}".format(
                kind=row["kind"],
                family=row["family"],
                n=row["n_motors"],
                preset=preset,
            ),
            flush=True,
        )
        if chemistry == "cea" and row["kind"] != "preset":
            print(f"    WARNING: {row['note']}", flush=True)
    if chemistry == "cea":
        dirty = [row for row in rows if row["kind"] != "preset"]
        if dirty:
            print(
                f"  WARNING: {len(dirty)} family(ies) are not a clean CEA preset.",
                flush=True,
            )
        elif rows:
            print(f"  All {len(rows)} selected family(ies) map to a clean CEA preset.", flush=True)


def _bounds_for(model: str, s_bounds: Optional[Tuple[float, float]], ke_bounds: Optional[Tuple[float, float]]):
    if model == "constantScale":
        return ke_bounds or default_bounds(model)
    return s_bounds or default_bounds(model)


def _make_task(
    cases: Sequence[MotorCase],
    *,
    chemistry: str,
    model: str,
    quantity: str,
    scope: str,
    family: str,
    bounds: Tuple[float, float],
    weights: Dict[str, float],
    timestep: float,
    maxiter: int,
    preset_id: str,
    mapping_kind: str,
    search: str,
) -> Dict[str, Any]:
    motors = [case.designation for case in cases]
    designation = motors[0] if scope == "motor" and motors else ""
    if scope == "motor":
        description = f"{chemistry} {model} {quantity} motor {designation}"
    else:
        description = f"{chemistry} {model} {quantity} family {family} n={len(cases)}"
    return {
        "cases": list(cases),
        "chemistry": chemistry,
        "model": model,
        "quantity": quantity,
        "scope": scope,
        "family": family,
        "designation": designation,
        "motors": motors,
        "bounds": bounds,
        "search": search,
        "search_bounds": resolve_search_bounds(model, bounds, search),
        "weights": weights,
        "timestep": timestep,
        "maxiter": maxiter,
        "preset_id": preset_id,
        "mapping_kind": mapping_kind,
        "description": description,
        "verbose": False,
    }


def _tasks_for_quantity(
    cases: Sequence[MotorCase],
    *,
    chemistry: str,
    model: str,
    quantity: str,
    bounds: Tuple[float, float],
    weights: Dict[str, float],
    timestep: float,
    maxiter: int,
    search: str,
    include_motors: bool = True,
) -> List[Dict[str, Any]]:
    tasks = []
    motor_cases: Sequence[MotorCase] = cases if include_motors else []
    for case in motor_cases:
        mapping = mapping_for_family((case.entry or {}).get("prop_info"))
        family = str((case.entry or {}).get("prop_info") or "unknown")
        tasks.append(
            _make_task(
                [case],
                chemistry=chemistry,
                model=model,
                quantity=quantity,
                scope="motor",
                family=family,
                bounds=bounds,
                weights=weights,
                timestep=timestep,
                maxiter=maxiter,
                preset_id=mapping.preset_id or "",
                mapping_kind=mapping.kind if chemistry == "cea" else "legacy",
                search=search,
            )
        )
    for label, _key, subset in _group_cases(cases):
        mapping = mapping_for_family(label)
        tasks.append(
            _make_task(
                subset,
                chemistry=chemistry,
                model=model,
                quantity=quantity,
                scope="family",
                family=label,
                bounds=bounds,
                weights=weights,
                timestep=timestep,
                maxiter=maxiter,
                preset_id=mapping.preset_id or "",
                mapping_kind=mapping.kind if chemistry == "cea" else "legacy",
                search=search,
            )
        )
    return tasks


def _run_tasks(
    tasks: List[Dict[str, Any]],
    jobs: int,
    recipes: Sequence[Dict[str, Any]],
    on_done: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    if not tasks:
        return []
    if jobs <= 1 or len(tasks) == 1:
        results = []
        for index, task in enumerate(tasks, start=1):
            running = dict(task)
            running["verbose"] = True
            print(f"  [{index}/{len(tasks)}] {running['description']}", flush=True)
            result = _fit_task(running)
            _announce(result)
            if on_done is not None and result.get("ok"):
                on_done(task, result)
            results.append(result)
        return results

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    try:
        context = mp.get_context("fork")
    except ValueError:
        context = mp.get_context("spawn")
    print(
        f"  running {len(tasks)} fits on {jobs} workers ({context.get_start_method()})",
        flush=True,
    )
    results: List[Optional[Dict[str, Any]]] = [None] * len(tasks)
    with ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=context,
        initializer=_init_worker,
        initargs=(list(recipes),),
    ) as pool:
        futures = {pool.submit(_fit_task, task): index for index, task in enumerate(tasks)}
        done = 0
        for future in as_completed(futures):
            done += 1
            index = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                task = tasks[index]
                result = {
                    "ok": False,
                    "meta": {
                        "description": task["description"],
                        "chemistry": task["chemistry"],
                        "model": task["model"],
                        "quantity": task["quantity"],
                        "scope": task["scope"],
                        "family": task["family"],
                        "designation": task.get("designation") or "",
                        "motors": list(task["motors"]),
                        "preset_id": task.get("preset_id") or "",
                        "mapping_kind": task.get("mapping_kind") or "",
                    },
                    "error": "{}: {}".format(type(exc).__name__, exc),
                }
            results[index] = result
            print(f"  [{done}/{len(tasks)}]", end=" ", flush=True)
            _announce(result)
            if on_done is not None and result.get("ok"):
                on_done(tasks[index], result)
    return [item for item in results if item is not None]


def _announce(result: Dict[str, Any]) -> None:
    meta = result["meta"]
    if not result.get("ok"):
        print(f"FAILED {meta['description']}: {result.get('error')}", flush=True)
        return
    fit = result["result"]
    status = str(fit.get("bound_status") or "")
    if not status and fit.get("at_bound"):
        status = str(fit.get("at_bound"))
    suffix = {
        "upper": "  AT UPPER BOUND",
        "lower": "  AT LOWER BOUND",
        "near_upper": "  NEAR UPPER BOUND",
        "near_lower": "  NEAR LOWER BOUND",
    }.get(status, "")
    print(
        "done {desc}  {param}={value:.6g}  mean_rmse={rmse:.4f}  nfev={nfev}{suffix}".format(
            desc=meta["description"],
            param=fit["param"],
            value=fit["value"],
            rmse=fit["mean_rmse"],
            nfev=fit["nfev"],
            suffix=suffix,
        ),
        flush=True,
    )


def _result_row(result: Dict[str, Any]) -> Dict[str, Any]:
    meta = result["meta"]
    fit = result["result"]
    return {
        "chemistry": meta["chemistry"],
        "model": meta["model"],
        "quantity": meta["quantity"],
        "param": fit["param"],
        "scope": meta["scope"],
        "family": meta["family"],
        "designation": meta["designation"],
        "n_motors": fit["n"],
        "value": fit["value"],
        "mean_rmse": fit["mean_rmse"],
        "mean_objective": fit["mean_objective"],
        "baseline_objective": fit["baseline_objective"],
        "optimizer_success": fit["success"],
        "nfev": fit["nfev"],
        "motors": ",".join(meta["motors"]),
        "cea_preset": meta["preset_id"],
        "cea_mapping": meta["mapping_kind"],
        "at_bound": fit.get("at_bound") or "",
        "near_bound": fit.get("near_bound") or "",
        "bound_lo": fit.get("bound_lo", ""),
        "bound_hi": fit.get("bound_hi", ""),
        "search": fit.get("search") or "",
    }


def _collect(
    results: Sequence[Dict[str, Any]],
    *,
    quantity: str,
    scope: str,
    model: str,
) -> Tuple[List[float], List[bool]]:
    """Fitted values and whether each one is pinned on a search bound."""
    values: List[float] = []
    pinned: List[bool] = []
    for result in results:
        if not result.get("ok"):
            continue
        meta = result["meta"]
        if meta["quantity"] == quantity and meta["scope"] == scope and meta["model"] == model:
            values.append(float(result["result"]["value"]))
            pinned.append(str(result["result"].get("at_bound") or "") in ("lower", "upper"))
    return values, pinned


def _meta_from_task(task: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "chemistry": task["chemistry"],
        "model": task["model"],
        "quantity": task["quantity"],
        "scope": task["scope"],
        "family": task["family"],
        "designation": task.get("designation") or "",
        "motors": list(task["motors"]),
        "preset_id": task.get("preset_id") or "",
        "mapping_kind": task.get("mapping_kind") or "",
        "description": task["description"],
    }


def _result_from_saved(task: Mapping[str, Any], record: Mapping[str, Any]) -> Dict[str, Any]:
    """Turn a checkpoint or imported ke row into the dict ``_result_row`` expects."""
    value = float(record["value"])
    rmse = record.get("rmse", record.get("mean_rmse"))
    objective = record.get("objective", record.get("mean_objective"))
    try:
        rmse_value = float(rmse) if rmse not in (None, "") else float("nan")
    except (TypeError, ValueError):
        rmse_value = float("nan")
    try:
        objective_value = float(objective) if objective not in (None, "") else float("nan")
    except (TypeError, ValueError):
        objective_value = float("nan")
    n_motors = record.get("n_motors") or record.get("n") or len(task["motors"])
    search = str(task.get("search") or "log10")
    searched = tuple(task.get("search_bounds") or task["bounds"])
    saved_bound = str(record.get("at_bound") or "")
    if saved_bound in ("lower", "upper"):
        at_bound = saved_bound
        status = saved_bound
    else:
        # Linear tolerance still catches a Redline ke the old bracket pinned,
        # even when the saved row forgot to record at_bound.
        at_bound = bound_hit(value, tuple(task["bounds"])) or bound_hit(value, searched, search=search)
        status = bound_proximity(value, searched, search=search)
        if at_bound in ("lower", "upper"):
            status = at_bound
    if status in ("near_lower", "near_upper") and at_bound not in ("lower", "upper"):
        near_bound = "lower" if status == "near_lower" else "upper"
    else:
        near_bound = ""
    param = "erosion_coeff" if task["quantity"] == "ke" else "erosion_scale"
    return {
        "ok": True,
        "meta": _meta_from_task(task),
        "result": {
            "model": task["model"],
            "param": param,
            "value": value,
            "n": int(n_motors or 1),
            "mean_rmse": rmse_value,
            "mean_objective": objective_value,
            "baseline_objective": float("nan"),
            "success": True,
            "nfev": int(record.get("nfev") or 0),
            "message": str(record.get("source") or "checkpoint"),
            "at_bound": at_bound,
            "near_bound": near_bound,
            "bound_status": status if status in ("lower", "upper", "near_lower", "near_upper") else "",
            "bound_lo": float(searched[0]),
            "bound_hi": float(searched[1]),
            "search": search,
        },
    }


def _checkpoint_payload(task: Mapping[str, Any], result: Mapping[str, Any], source: str) -> Dict[str, Any]:
    fit = result["result"]
    settings = task_settings(task)
    return {
        "key": task_key(task),
        "chemistry": task["chemistry"],
        "model": task["model"],
        "quantity": task["quantity"],
        "scope": task["scope"],
        "name": task_name(task),
        "family": task["family"],
        "value": fit["value"],
        "rmse": fit["mean_rmse"],
        "objective": fit["mean_objective"],
        "n_motors": fit["n"],
        "nfev": fit.get("nfev") or 0,
        "at_bound": fit.get("at_bound") or "",
        "near_bound": fit.get("near_bound") or "",
        "search": str(task.get("search") or fit.get("search") or ""),
        "preset_id": task.get("preset_id") or "",
        "motors": sorted(task["motors"]),
        "settings": settings,
        "settings_hash": settings_hash(settings),
        "source": source,
        "param": fit["param"],
        "imported_chemistry": result.get("imported_chemistry") or "",
    }


def _take_reusable(
    tasks: Sequence[Dict[str, Any]],
    store: CheckpointStore,
    imports: Dict[Tuple[str, str], Dict[str, Any]],
    *,
    quantity: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split tasks into ones still to run and results already on disk or imported."""
    pending: List[Dict[str, Any]] = []
    reused: List[Dict[str, Any]] = []
    for task in tasks:
        saved = store.get(task_key(task))
        if saved is not None:
            reason = reject_saved_fit(
                saved, family=str(task["family"]), quantity=quantity, bounds=tuple(task["bounds"])
            )
            if not reason:
                print(
                    "  resume {desc}  value={value:.6g}  mean_rmse={rmse}".format(
                        desc=task["description"],
                        value=float(saved["value"]),
                        rmse=saved.get("rmse"),
                    ),
                    flush=True,
                )
                reused.append(_result_from_saved(task, saved))
                continue
            print(f"  refit {task['description']}: checkpoint rejected ({reason})", flush=True)
        if quantity == "ke" and imports:
            if task["scope"] == "family":
                lookup = ("family", normalize_family(str(task["family"])))
            else:
                lookup = ("motor", task_name(task).upper())
            imported = imports.get(lookup)
            if imported is not None:
                reason = reject_saved_fit(
                    imported,
                    family=str(task["family"]),
                    quantity="ke",
                    bounds=tuple(task["bounds"]),
                )
                if reason:
                    print(f"  refit {task['description']}: imported ke rejected ({reason})", flush=True)
                else:
                    print(
                        "  import {desc}  value={value:.6g}  mean_rmse={rmse}  from {src}".format(
                            desc=task["description"],
                            value=float(imported["value"]),
                            rmse=imported.get("rmse"),
                            src=imported.get("source") or imported.get("origin") or "ke-from",
                        ),
                        flush=True,
                    )
                    result = _result_from_saved(task, imported)
                    result["imported_chemistry"] = str(imported.get("chemistry") or "unknown")
                    reused.append(result)
                    store.append(_checkpoint_payload(task, result, source="import"))
                    continue
        pending.append(task)
    return pending, reused


def _write_figures(
    output_dir: str,
    args: Any,
    *,
    prepared_by_chemistry: Mapping[str, Sequence[MotorCase]],
    recipes_by_chemistry: Mapping[str, Sequence[Dict[str, Any]]],
    fit_rows: Sequence[Dict[str, Any]],
    jobs: int,
    weights: Dict[str, float],
) -> None:
    """Draw summary figures, then per-motor thrust overlays unless skipped."""
    try:
        from erosion_fit.family_plotting import write_summary_figures

        for path in write_summary_figures(output_dir):
            print(f"  {path}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: diagnostic figures were not written: {exc}", flush=True)
        traceback.print_exc()
    if getattr(args, "skip_thrust_curves", False):
        print("Thrust-curve figures skipped (--skip-thrust-curves).", flush=True)
        return
    if not fit_rows or not prepared_by_chemistry:
        print("WARNING: no fitted motors to plot as thrust curves.", flush=True)
        return
    try:
        from erosion_fit.thrust_curves import write_thrust_curve_figures

        several = len(prepared_by_chemistry) > 1
        for chemistry, prepared in prepared_by_chemistry.items():
            rows = [row for row in fit_rows if str(row.get("chemistry") or chemistry) == chemistry]
            written = write_thrust_curve_figures(
                output_dir,
                prepared,
                rows,
                jobs=jobs,
                weights=weights,
                timestep=float(args.timestep),
                chemistry=chemistry,
                recipes=list(recipes_by_chemistry.get(chemistry) or []),
                disambiguate=several,
            )
            print(f"  thrust curves ({chemistry}): {len(written)} file(s)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: thrust-curve figures were not written: {exc}", flush=True)
        traceback.print_exc()


def execute(args: Any) -> int:
    """Fit S and ke and write the spread tables. ``args`` is an argparse namespace."""
    missing = validate_preset_ids()
    if missing:
        print("CEA family map references missing presets: {}".format(", ".join(missing)))
        return 2

    try:
        models = resolve_models(args.models, ALL_MODELS)
        chemistries = resolve_chemistries(bool(args.no_cea), bool(args.compare_baseline))
        families = parse_family_list(args.families)
        weights = parse_weights(args.weights)
        s_bounds = parse_bounds(args.bounds, "--bounds")
        ke_bounds = parse_bounds(args.ke_bounds, "--ke-bounds")
        jobs = resolve_jobs(int(args.jobs))
        search = str(getattr(args, "search", None) or "log10").lower()
        if search not in ("log10", "linear"):
            raise ValueError("--search must be log10 or linear")
    except ValueError as exc:
        print(str(exc))
        return 1

    if "cea" in chemistries:
        from motorlib.cea import availability_message, cea_available

        if not cea_available():
            print(availability_message())
            print("Install NASA CEA (pip install cea) or re-run with --no-cea.")
            return 2

    catalog = load_catalog(args.catalog)
    defaults = catalog.get("defaults") or {}
    names = [part.strip() for part in args.motors.split(",")] if args.motors else None
    test_only = bool(args.smoke) and names is None
    motors = select_motors(catalog, names=names, test_set_only=test_only)
    motors = filter_motors(motors, families=families, limit=args.limit)
    if not motors:
        print("No motors selected. Check --motors / --families / --limit / enabled flags in motors.yaml.")
        return 1

    output_dir = args.output_dir or DEFAULT_OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)

    family_names = []
    for motor in motors:
        label = str(motor.get("prop_info") or "unknown")
        if label not in family_names:
            family_names.append(label)
    print(
        "Selected {n} motor(s) in {nf} propellant family(ies){smoke}; models={models}; chemistry={chem}".format(
            n=len(motors),
            nf=len(family_names),
            smoke=" (test_set / --smoke)" if test_only else "",
            models=",".join(models),
            chem=",".join(chemistries),
        ),
        flush=True,
    )
    print("Families: {}".format(", ".join(family_names)), flush=True)
    print(
        "S = erosion_scale (empirical). ke = constantScale erosion_coeff. "
        "Search={search} (0 is always evaluated). jobs={jobs}".format(search=search, jobs=jobs),
        flush=True,
    )
    if s_bounds is not None:
        print(f"S bounds override {s_bounds} applies to every empirical model.", flush=True)

    print("Preparing motor cases (geometry + thrustcurve)...", flush=True)
    cases, prep_failures = _load_cases(motors, defaults, args.cache)
    if not cases:
        print("No usable motor cases.")
        return 2

    spread_rows: List[Dict[str, Any]] = []
    family_fit_rows: List[Dict[str, Any]] = []
    motor_fit_rows: List[Dict[str, Any]] = []
    mapping_rows: List[Dict[str, Any]] = []
    failures = list(prep_failures)
    include_motors = not bool(getattr(args, "family_only", False))
    if not include_motors:
        print("Family-only: per-motor fits are skipped.", flush=True)

    store = CheckpointStore(
        os.path.join(output_dir, "checkpoints.jsonl"),
        resume=not bool(getattr(args, "no_resume", False)),
    )
    if store.resume and store.records:
        print(f"Resume: {len(store.records)} checkpoint(s) in {store.path}", flush=True)
    elif not store.resume:
        print("Resume disabled (--no-resume).", flush=True)

    imported_rows: List[Dict[str, Any]] = []
    ke_from = getattr(args, "ke_from", None)
    if ke_from:
        if not os.path.exists(ke_from):
            print(f"No such --ke-from path: {ke_from}")
            return 1
        imported_rows, import_notes = load_ke_source(ke_from)
        for note in import_notes:
            print(note, flush=True)
    imported_index = index_imports(imported_rows)

    def _save_fit(task: Dict[str, Any], result: Dict[str, Any]) -> None:
        store.append(_checkpoint_payload(task, result, source="fit"))

    prepared_by_chemistry: Dict[str, List[MotorCase]] = {}
    recipes_by_chemistry: Dict[str, List[Dict[str, Any]]] = {}

    for chemistry in chemistries:
        prepared: List[MotorCase] = []
        for case in cases:
            prepared.append(_with_chemistry(case, chemistry))
        prepared_by_chemistry[chemistry] = prepared
        rows = _mapping_rows(prepared, chemistry)
        mapping_rows.extend(rows)
        _print_mapping(rows, chemistry)

        recipes: List[Dict[str, Any]] = []
        if chemistry == "cea":
            try:
                print("Precomputing CEA tables (one per family recipe)...", flush=True)
                recipes = _prewarm_cea(prepared)
                _spot_check_cea(prepared)
            except Exception as exc:  # noqa: BLE001
                print(f"CEA setup failed: {exc}", flush=True)
                traceback.print_exc()
                return 2
        recipes_by_chemistry[chemistry] = recipes

        # ke is independent of the empirical model. Fit it once per chemistry.
        ke_bounds_use = _bounds_for("constantScale", s_bounds, ke_bounds)
        ke_interval = resolve_search_bounds("constantScale", ke_bounds_use, search)
        print(
            f"\n=== ke (constantScale) chemistry={chemistry} search={search} "
            f"bounds={ke_bounds_use} interval={ke_interval}",
            flush=True,
        )
        if imported_rows:
            warning = chemistry_warning(imported_rows, chemistry)
            if warning:
                print(warning, flush=True)
        ke_tasks = _tasks_for_quantity(
            prepared,
            chemistry=chemistry,
            model="constantScale",
            quantity="ke",
            bounds=ke_bounds_use,
            weights=weights,
            timestep=float(args.timestep),
            maxiter=int(args.maxiter),
            search=search,
            include_motors=include_motors,
        )
        ke_pending, ke_reused = _take_reusable(ke_tasks, store, imported_index, quantity="ke")
        print(
            f"  ke fits: {len(ke_tasks)} total, {len(ke_reused)} reused, {len(ke_pending)} to run",
            flush=True,
        )
        ke_results = ke_reused + _run_tasks(ke_pending, jobs, recipes, on_done=_save_fit)
        for result in ke_results:
            if not result.get("ok"):
                failures.append(result["meta"]["description"] + ": " + result.get("error", ""))
                continue
            row = _result_row(result)
            if row["scope"] == "motor":
                motor_fit_rows.append(row)
            else:
                family_fit_rows.append(row)

        empirical = [model for model in models if quantity_for_model(model) == "S"]
        for model in empirical:
            bounds = _bounds_for(model, s_bounds, ke_bounds)
            interval = resolve_search_bounds(model, bounds, search)
            print(
                f"\n=== S ({model}) chemistry={chemistry} search={search} "
                f"bounds={bounds} interval={interval}",
                flush=True,
            )
            tasks = _tasks_for_quantity(
                prepared,
                chemistry=chemistry,
                model=model,
                quantity="S",
                bounds=bounds,
                weights=weights,
                timestep=float(args.timestep),
                maxiter=int(args.maxiter),
                search=search,
                include_motors=include_motors,
            )
            pending, reused = _take_reusable(tasks, store, {}, quantity="S")
            print(
                f"  S fits: {len(tasks)} total, {len(reused)} reused, {len(pending)} to run",
                flush=True,
            )
            results = reused + _run_tasks(pending, jobs, recipes, on_done=_save_fit)
            for result in results:
                if not result.get("ok"):
                    failures.append(result["meta"]["description"] + ": " + result.get("error", ""))
                    continue
                row = _result_row(result)
                if row["scope"] == "motor":
                    motor_fit_rows.append(row)
                else:
                    family_fit_rows.append(row)
            s_family, s_family_pin = _collect(results, quantity="S", scope="family", model=model)
            s_motor, s_motor_pin = _collect(results, quantity="S", scope="motor", model=model)
            ke_family, ke_family_pin = _collect(
                ke_results, quantity="ke", scope="family", model="constantScale"
            )
            ke_motor, ke_motor_pin = _collect(
                ke_results, quantity="ke", scope="motor", model="constantScale"
            )
            spread_rows.extend(
                build_spread_rows(
                    chemistry=chemistry,
                    model=model,
                    s_by_family=s_family,
                    s_by_motor=s_motor,
                    ke_by_family=ke_family,
                    ke_by_motor=ke_motor,
                    include_s=True,
                    s_family_pinned=s_family_pin,
                    s_motor_pinned=s_motor_pin,
                    ke_family_pinned=ke_family_pin,
                    ke_motor_pinned=ke_motor_pin,
                )
            )

        if "constantScale" in models:
            ke_family, ke_family_pin = _collect(
                ke_results, quantity="ke", scope="family", model="constantScale"
            )
            ke_motor, ke_motor_pin = _collect(
                ke_results, quantity="ke", scope="motor", model="constantScale"
            )
            spread_rows.extend(
                build_spread_rows(
                    chemistry=chemistry,
                    model="constantScale",
                    s_by_family=[],
                    s_by_motor=[],
                    ke_by_family=ke_family,
                    ke_by_motor=ke_motor,
                    include_s=False,
                    ke_family_pinned=ke_family_pin,
                    ke_motor_pinned=ke_motor_pin,
                )
            )

    comparisons = paired_comparisons(spread_rows)
    print(
        "\nS vs ke spread (std = sample std, ddof=1; CV = std/mean; "
        "GSD = exp(std(ln x)) on positive values)",
        flush=True,
    )
    print(
        "ke is constantScale erosion_coeff and is repeated beside each empirical model.",
        flush=True,
    )
    if spread_rows:
        print(format_spread_table(spread_rows), flush=True)
    print("\nCV(S) compared with CV(ke):", flush=True)
    for line in format_comparison_lines(comparisons):
        print("  " + line, flush=True)
    if not comparisons and any(row["quantity"] == "ke" for row in spread_rows):
        print("  (constantScale has no separate S; ke spread is in the table above)", flush=True)

    write_csv(os.path.join(output_dir, "spread_summary.csv"), spread_rows)
    write_csv(os.path.join(output_dir, "per_motor.csv"), [row for row in motor_fit_rows])
    write_csv(os.path.join(output_dir, "per_family.csv"), [row for row in family_fit_rows])
    write_csv(os.path.join(output_dir, "cea_mapping.csv"), mapping_rows)
    write_csv(
        os.path.join(output_dir, "spread_comparison.csv"),
        comparisons,
    )
    config = {
        "catalog": os.path.abspath(args.catalog),
        "chemistry": ",".join(chemistries),
        "models": ",".join(models),
        "families": ",".join(family_names),
        "motors": ",".join(case.designation for case in cases),
        "limit": args.limit if args.limit is not None else "",
        "n_motors": len(cases),
        "weights": args.weights,
        "timestep": args.timestep,
        "maxiter": args.maxiter,
        "jobs": jobs,
        "search": search,
        "s_bounds": (
            s_bounds
            if s_bounds is not None
            else "bartz [1e-3, 100], evansNonmetal/geisler/evansMetal [1e-2, 1000]"
        ),
        "ke_bounds": (
            ke_bounds if ke_bounds is not None else "[1e-12, 5e-8], plus an explicit check at 0"
        ),
        "output_dir": os.path.abspath(output_dir),
    }
    # Family section of the markdown is the shared-parameter fits only.
    markdown = render_summary_markdown(
        config=config,
        mapping_rows=mapping_rows,
        spread_rows=spread_rows,
        comparisons=comparisons,
        family_fits=family_fit_rows,
        failures=failures,
        motor_fits=motor_fit_rows,
    )
    summary_path = os.path.join(output_dir, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(markdown)

    pinned = [row for row in motor_fit_rows + family_fit_rows if row.get("at_bound") in ("lower", "upper")]
    nearby = [
        row
        for row in motor_fit_rows + family_fit_rows
        if row.get("at_bound") not in ("lower", "upper") and row.get("near_bound") in ("lower", "upper")
    ]
    if pinned or nearby:
        print(
            f"\nBound warnings: {len(pinned)} pinned, {len(nearby)} near a bound "
            "(see summary.md).",
            flush=True,
        )
        for row in pinned + nearby:
            where = row.get("designation") or row.get("family")
            side = row.get("at_bound") or ("near " + str(row.get("near_bound")))
            print(
                "  {chem} {model} {scope} {where}: {value:.6g} {side}".format(
                    chem=row.get("chemistry"),
                    model=row.get("model"),
                    scope=row.get("scope"),
                    where=where,
                    value=float(row.get("value") or 0.0),
                    side=side,
                ),
                flush=True,
            )

    print(f"\nWrote {os.path.abspath(output_dir)}", flush=True)
    print(f"  {summary_path}", flush=True)
    _write_figures(
        output_dir,
        args,
        prepared_by_chemistry=prepared_by_chemistry,
        recipes_by_chemistry=recipes_by_chemistry,
        fit_rows=motor_fit_rows + family_fit_rows,
        jobs=jobs,
        weights=weights,
    )
    if failures:
        print(f"\nFailures ({len(failures)}):", flush=True)
        for item in failures:
            print(f"  {item}", flush=True)
    return 0 if spread_rows else 2
