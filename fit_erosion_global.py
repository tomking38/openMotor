#!/usr/bin/env python3
"""Fit one shared throat-erosion parameter across many AeroTech motors.

Unlike ``fit_erosion.py`` (optimises erosionCoeff independently per motor),
this script finds a **global** constantScale erosionCoeff — or a global
erosionScale for Bartz / Geisler / Evans — then scores every motor against
thrustcurve.org with that single value.

Also fits the same parameter **per nozzle family** (RCS blank PN prefix, e.g.
01770 / 01500) and **per motor diameter**, since the phenolic is shared but
blank geometry differs.

Examples
    python fit_erosion_global.py --smoke
    python fit_erosion_global.py --models constantScale,bartz,evansNonmetal
    python fit_erosion_global.py --motors L1520T,J570W,H220T
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Optional

# Allow running from the repo root without installing the package.
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from erosion_fit.catalog import load_catalog, select_motors  # noqa: E402
from erosion_fit.global_fit import (  # noqa: E402
    ALL_MODELS,
    MotorCase,
    default_bounds,
    fit_by_group,
    fit_global_parameter,
    param_name,
    prepare_case,
)
from erosion_fit.plotting import plot_global_summary, plot_group_bars  # noqa: E402


def _parse_weights(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=")
        out[k.strip()] = float(v)
    return out


def _parse_bounds(text: Optional[str], model: str):
    if not text:
        return default_bounds(model)
    lo, hi = text.split(",")
    return (float(lo), float(hi))


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    # Stable column order: prefer first row keys, then extras
    fields: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _load_cases(
    motors: List[Dict[str, Any]],
    defaults: Dict[str, Any],
    cache_dir: str,
) -> tuple[List[MotorCase], List[str]]:
    cases: List[MotorCase] = []
    failures: List[str] = []
    for entry in motors:
        des = entry.get("designation")
        try:
            print("  prepare {}".format(des))
            cases.append(prepare_case(entry, defaults, cache_dir))
        except Exception as e:  # noqa: BLE001
            failures.append("{}: {}".format(des, e))
            print("  FAILED prepare {}: {}".format(des, e))
            traceback.print_exc()
    return cases, failures


def run_model(
    cases: List[MotorCase],
    model: str,
    out_dir: str,
    weights: Dict[str, float],
    bounds: tuple,
    timestep: float,
    maxiter: int,
    skip_groups: bool,
) -> Dict[str, Any]:
    print("\n=== Global fit model={!r}  bounds={}  n_motors={}".format(model, bounds, len(cases)))

    def progress(value: float, agg: Dict[str, float]) -> None:
        print(
            "  trial {}={:.6g}  mean_obj={:.4f}  mean_rmse={:.4f}".format(
                param_name(model), value, agg["mean_objective"], agg["mean_rmse"]
            ),
            flush=True,
        )

    fit = fit_global_parameter(
        cases,
        model=model,
        bounds=bounds,
        weights=weights,
        timestep=timestep,
        maxiter=maxiter,
        progress=progress,
    )
    pname = fit["param"]
    value = fit["value"]
    agg = fit["aggregate"]
    print(
        "  BEST {}={:.6g}  mean_obj={:.4f} (baseline {:.4f})  mean_rmse={:.4f}".format(
            pname,
            value,
            agg["mean_objective"],
            fit["baseline"]["mean_objective"],
            agg["mean_rmse"],
        )
    )

    model_dir = os.path.join(out_dir, model)
    os.makedirs(model_dir, exist_ok=True)

    per_motor = fit["rows"]
    _write_csv(os.path.join(model_dir, "per_motor.csv"), per_motor)
    plot_global_summary(
        os.path.join(model_dir, "summary.png"),
        per_motor,
        model=model,
        global_value=value,
        param=pname,
    )

    payload: Dict[str, Any] = {
        "model": model,
        "param": pname,
        "value": value,
        "erosion_coeff": value if model == "constantScale" else 0.0,
        "erosion_scale": value if model != "constantScale" else 0.0,
        "aggregate": agg,
        "baseline": fit["baseline"],
        "optimizer": fit["optimizer"],
        "weights": weights,
        "bounds": list(bounds),
        "n_motors": len(cases),
        "motors": [c.designation for c in cases],
        "groups": {},
    }
    # Persist global result before the slow per-group refits so Ctrl+C keeps it.
    with open(os.path.join(model_dir, "global.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print("  wrote {} (global result saved)".format(os.path.join(model_dir, "global.json")), flush=True)

    group_blocks: Dict[str, List[Dict[str, Any]]] = {}
    if not skip_groups:
        n_families = len({c.nozzle_family for c in cases})
        n_diams = len({c.diameter_mm for c in cases})
        print(
            "  fitting by nozzle_family / diameter "
            "(~{} family opts + ~{} diameter opts; each is a full re-fit — "
            "use --skip-groups to omit). Nozzle fsolve warnings are noisy but normal.".format(
                n_families, n_diams
            ),
            flush=True,
        )
        for label, keyfn in (
            ("nozzle_family", lambda c: c.nozzle_family),
            ("diameter_mm", lambda c: str(c.diameter_mm if c.diameter_mm is not None else "unknown")),
        ):
            print("  fitting by {} ...".format(label), flush=True)
            group_rows = fit_by_group(
                cases,
                group_key=keyfn,
                model=model,
                bounds=bounds,
                weights=weights,
                timestep=timestep,
                maxiter=maxiter,
            )
            group_blocks[label] = group_rows
            _write_csv(os.path.join(model_dir, "by_{}.csv".format(label)), group_rows)
            plot_group_bars(
                os.path.join(model_dir, "by_{}.png".format(label)),
                group_rows,
                title="{} by {} ({})".format(pname, label, model),
            )
            for gr in group_rows:
                print(
                    "    {:>10}  n={:2d}  {}={:.6g}  mean_rmse={:.4f}".format(
                        gr["group"], gr["n_motors"], pname, gr["value"], gr["mean_rmse"]
                    ),
                    flush=True,
                )
            payload["groups"] = group_blocks
            with open(os.path.join(model_dir, "global.json"), "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)

    return payload


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Fit one shared throat-erosion parameter across AeroTech motors"
    )
    ap.add_argument("--catalog", default=os.path.join(_ROOT, "erosion_fit", "motors.yaml"))
    ap.add_argument("--out", default="erosion_fit_global_results")
    ap.add_argument("--cache", default="erosion_fit_cache")
    ap.add_argument("--motors", help="Comma-separated designations (default: all enabled)")
    ap.add_argument("--smoke", action="store_true", help="Only motors marked test_set: true")
    ap.add_argument(
        "--models",
        default="constantScale",
        help="Comma-separated models ({})".format(",".join(ALL_MODELS)),
    )
    ap.add_argument("--weights", default="rmse=1,impulse=0.5,burn_time=0.5,peak=0.25")
    ap.add_argument(
        "--bounds",
        default=None,
        help="lo,hi for the free parameter (model-specific defaults if omitted)",
    )
    ap.add_argument("--timestep", type=float, default=0.001)
    ap.add_argument("--maxiter", type=int, default=25)
    ap.add_argument(
        "--skip-groups",
        action="store_true",
        help="Skip per-nozzle-family / per-diameter refits (global only)",
    )
    args = ap.parse_args(argv)

    catalog = load_catalog(args.catalog)
    defaults = catalog.get("defaults") or {}
    names = [s.strip() for s in args.motors.split(",")] if args.motors else None
    test_only = bool(args.smoke) and names is None
    motors = select_motors(catalog, names=names, test_set_only=test_only)
    if not motors:
        print("No motors selected.")
        return 1

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in ALL_MODELS:
            print("Unknown model {!r}. Choose from: {}".format(m, ", ".join(ALL_MODELS)))
            return 1

    print(
        "Selected {} motor(s){}; models={}".format(
            len(motors),
            " (test_set / --smoke)" if test_only else "",
            models,
        )
    )

    weights = _parse_weights(args.weights)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)

    print("Preparing motor cases (geometry + thrustcurve)...")
    cases, prep_failures = _load_cases(motors, defaults, args.cache)
    if not cases:
        print("No usable motor cases.")
        return 2

    summaries: List[Dict[str, Any]] = []
    for model in models:
        bounds = _parse_bounds(args.bounds, model)
        try:
            payload = run_model(
                cases,
                model=model,
                out_dir=args.out,
                weights=weights,
                bounds=bounds,
                timestep=args.timestep,
                maxiter=args.maxiter,
                skip_groups=args.skip_groups,
            )
            summaries.append(
                {
                    "model": model,
                    "param": payload["param"],
                    "value": payload["value"],
                    "mean_objective": payload["aggregate"]["mean_objective"],
                    "mean_rmse": payload["aggregate"]["mean_rmse"],
                    "median_rmse": payload["aggregate"]["median_rmse"],
                    "rmse_p90": payload["aggregate"]["rmse_p90"],
                    "baseline_mean_objective": payload["baseline"]["mean_objective"],
                    "n_motors": payload["n_motors"],
                }
            )
        except Exception as e:  # noqa: BLE001
            print("MODEL {} FAILED: {}".format(model, e))
            traceback.print_exc()

    if summaries:
        _write_csv(os.path.join(args.out, "models_comparison.csv"), summaries)
        with open(os.path.join(args.out, "models_comparison.json"), "w", encoding="utf-8") as fh:
            json.dump(
                {"models": summaries, "prepare_failures": prep_failures, "weights": weights},
                fh,
                indent=2,
            )
        print("\nModel comparison:")
        for s in summaries:
            print(
                "  {:>16}  {}={:.6g}  mean_rmse={:.4f}  mean_obj={:.4f}".format(
                    s["model"], s["param"], s["value"], s["mean_rmse"], s["mean_objective"]
                )
            )
        print("Wrote results under {}".format(os.path.abspath(args.out)))

    if prep_failures:
        print("\nPrepare failures ({}):".format(len(prep_failures)))
        for f in prep_failures:
            print(" ", f)
    return 0 if summaries else 2


if __name__ == "__main__":
    raise SystemExit(main())
