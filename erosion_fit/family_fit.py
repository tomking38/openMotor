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
                progress=progress if task.get("verbose") else None,
            )
        slim = _slim_fit(fit)
        slim["at_bound"] = bound_hit(slim["value"], tuple(task["bounds"]))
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
    bound = fit.get("at_bound") or ""
    suffix = f"  AT {bound.upper()} BOUND" if bound else ""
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
    }


def _values(results: Sequence[Dict[str, Any]], *, quantity: str, scope: str, model: str) -> List[float]:
    values = []
    for result in results:
        if not result.get("ok"):
            continue
        meta = result["meta"]
        if meta["quantity"] == quantity and meta["scope"] == scope and meta["model"] == model:
            values.append(float(result["result"]["value"]))
    return values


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
    at_bound = str(record.get("at_bound") or "") or bound_hit(value, tuple(task["bounds"]))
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
        "Same objective and default bounds as fit_erosion_global.py. jobs={}".format(jobs),
        flush=True,
    )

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

    for chemistry in chemistries:
        prepared: List[MotorCase] = []
        for case in cases:
            prepared.append(_with_chemistry(case, chemistry))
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

        # ke is independent of the empirical model. Fit it once per chemistry.
        ke_bounds_use = _bounds_for("constantScale", s_bounds, ke_bounds)
        print(
            f"\n=== ke (constantScale) chemistry={chemistry} bounds={ke_bounds_use}",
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
            print(f"\n=== S ({model}) chemistry={chemistry} bounds={bounds}", flush=True)
            tasks = _tasks_for_quantity(
                prepared,
                chemistry=chemistry,
                model=model,
                quantity="S",
                bounds=bounds,
                weights=weights,
                timestep=float(args.timestep),
                maxiter=int(args.maxiter),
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
            spread_rows.extend(
                build_spread_rows(
                    chemistry=chemistry,
                    model=model,
                    s_by_family=_values(results, quantity="S", scope="family", model=model),
                    s_by_motor=_values(results, quantity="S", scope="motor", model=model),
                    ke_by_family=_values(ke_results, quantity="ke", scope="family", model="constantScale"),
                    ke_by_motor=_values(ke_results, quantity="ke", scope="motor", model="constantScale"),
                    include_s=True,
                )
            )

        if "constantScale" in models:
            spread_rows.extend(
                build_spread_rows(
                    chemistry=chemistry,
                    model="constantScale",
                    s_by_family=[],
                    s_by_motor=[],
                    ke_by_family=_values(ke_results, quantity="ke", scope="family", model="constantScale"),
                    ke_by_motor=_values(ke_results, quantity="ke", scope="motor", model="constantScale"),
                    include_s=False,
                )
            )

    comparisons = paired_comparisons(spread_rows)
    print("\nS vs ke spread (std = sample std, ddof=1; CV = std/mean)", flush=True)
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
        "s_bounds": s_bounds if s_bounds is not None else "model default (fit_erosion_global.py)",
        "ke_bounds": ke_bounds if ke_bounds is not None else "constantScale default (0, 5e-8)",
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
    )
    summary_path = os.path.join(output_dir, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(markdown)

    print(f"\nWrote {os.path.abspath(output_dir)}", flush=True)
    print(f"  {summary_path}", flush=True)
    if failures:
        print(f"\nFailures ({len(failures)}):", flush=True)
        for item in failures:
            print(f"  {item}", flush=True)
    return 0 if spread_rows else 2
