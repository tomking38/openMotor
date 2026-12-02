#!/usr/bin/env python3
"""Simulate each enabled motor at a fixed global erosionCoeff and save thrust curves.

For every motor writes:
    <out>/<designation>/thrust_overlay.png   measured vs sim(k) vs sim(0)
    <out>/<designation>/curves.npz
    <out>/<designation>/result.json

Plus a catalog-level per_motor.csv / summary.json / summary.png.

Examples
    python eval_global_erosion.py
    python eval_global_erosion.py --coeff 2.68e-10
    python eval_global_erosion.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from typing import Any, Dict, List

import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from erosion_fit.catalog import load_catalog, select_motors  # noqa: E402
from erosion_fit.global_fit import (  # noqa: E402
    aggregate_metrics,
    evaluate_case,
    prepare_case,
)
from erosion_fit.plotting import plot_global_summary, plot_motor_overlay  # noqa: E402


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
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


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Per-motor thrust curves at a fixed global erosionCoeff"
    )
    ap.add_argument("--catalog", default=os.path.join(_ROOT, "erosion_fit", "motors.yaml"))
    ap.add_argument("--out", default="erosion_fit_global_eval")
    ap.add_argument("--cache", default="erosion_fit_cache")
    ap.add_argument("--coeff", type=float, default=2.68e-10, help="erosionCoeff m/(s·Pa)")
    ap.add_argument("--motors", help="Comma-separated designations (default: all enabled)")
    ap.add_argument("--smoke", action="store_true", help="Only test_set motors")
    ap.add_argument("--timestep", type=float, default=0.001)
    ap.add_argument("--weights", default="rmse=1,impulse=0.5,burn_time=0.5,peak=0.25")
    ap.add_argument(
        "--no-baseline",
        action="store_true",
        help="Skip erosion=0 sim (overlay will only show measured + global coeff)",
    )
    args = ap.parse_args(argv)

    weights: Dict[str, float] = {}
    for part in args.weights.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=")
        weights[k.strip()] = float(v)

    catalog = load_catalog(args.catalog)
    defaults = catalog.get("defaults") or {}
    names = [s.strip() for s in args.motors.split(",")] if args.motors else None
    test_only = bool(args.smoke) and names is None
    motors = select_motors(catalog, names=names, test_set_only=test_only)
    if not motors:
        print("No motors selected.")
        return 1

    print(
        "Thrust curves for {} motor(s) at constantScale erosion_coeff={:.6g}".format(
            len(motors), args.coeff
        )
    )
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    failures: List[str] = []
    for entry in motors:
        des = entry.get("designation")
        try:
            print("  {}".format(des), flush=True)
            case = prepare_case(entry, defaults, args.cache)
            row = evaluate_case(
                case,
                model="constantScale",
                value=args.coeff,
                weights=weights,
                timestep=args.timestep,
            )
            if args.no_baseline:
                baseline_series = {
                    "t": np.asarray([], dtype=float),
                    "f": np.asarray([], dtype=float),
                }
            else:
                base = evaluate_case(
                    case,
                    model="constantScale",
                    value=0.0,
                    weights=weights,
                    timestep=args.timestep,
                )
                baseline_series = base["series"]

            motor_dir = os.path.join(args.out, des)
            os.makedirs(motor_dir, exist_ok=True)

            fit_for_plot = {
                "coeff": args.coeff,
                "series": row["series"],
                "baseline": {"series": baseline_series},
            }
            overlay_path = os.path.join(motor_dir, "thrust_overlay.png")
            plot_motor_overlay(overlay_path, des, case.t_meas, case.f_meas, fit_for_plot)

            np.savez_compressed(
                os.path.join(motor_dir, "curves.npz"),
                t_meas=case.t_meas,
                f_meas=case.f_meas,
                t_sim=row["series"]["t"],
                f_sim=row["series"]["f"],
                t_base=baseline_series["t"],
                f_base=baseline_series["f"],
            )

            light = {k: v for k, v in row.items() if k not in ("series", "stats", "metrics")}
            with open(os.path.join(motor_dir, "result.json"), "w", encoding="utf-8") as fh:
                json.dump(light, fh, indent=2)
            rows.append(light)
            print(
                "    rmse={:.4f}  obj={:.4f}  dThroat={:.3f} mm  -> {}".format(
                    light["rmse"],
                    light["objective"],
                    light["final_d_throat_mm"],
                    overlay_path,
                ),
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            failures.append("{}: {}".format(des, e))
            print("  FAILED {}: {}".format(des, e), flush=True)
            traceback.print_exc()

    if not rows:
        print("No successful sims.")
        return 2

    agg = aggregate_metrics(rows)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    _write_csv(os.path.join(out_dir, "per_motor.csv"), rows)
    summary = {
        "erosion_model": "constantScale",
        "erosion_coeff": args.coeff,
        "aggregate": agg,
        "n_ok": len(rows),
        "failures": failures,
        "weights": weights,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    summary_png = os.path.join(out_dir, "summary.png")
    try:
        plot_global_summary(
            summary_png,
            rows,
            model="constantScale",
            global_value=args.coeff,
            param="erosion_coeff",
        )
    except OSError as e:
        print("WARNING: could not write {}: {}".format(summary_png, e), flush=True)

    print(
        "\nDone. n={}  mean_rmse={:.4f}  mean_obj={:.4f}".format(
            agg["n"], agg["mean_rmse"], agg["mean_objective"]
        )
    )
    print("Per-motor overlays under {}".format(out_dir))
    if failures:
        print("Failures ({}):".format(len(failures)))
        for f in failures:
            print(" ", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
