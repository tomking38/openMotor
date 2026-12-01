#!/usr/bin/env python3
"""Headless throat-erosion fitting across AeroTech motors.

Runs separately from the GUI (`python main.py`). Uses this fork's motorlib
(with hump + igniter transient support) but forces both features OFF so the
only free parameter is nozzle erosionCoeff.

Workflow per motor
    1. Load geometry from erosion_fit/motors.yaml (optionally enrich from RCS PDFs)
    2. Pull measured thrust curve + metadata from thrustcurve.org
    3. Map propellant letter / propInfo -> openMotor built-in RCS propellant
    4. Simulate and optimize erosionCoeff against a weighted multi-metric
       (normalized thrust RMSE + impulse / burn-time / peak errors)
    5. Write CSV/JSON + overlay plots; summary scatter plots across motors

Examples (from repo root, with PYTHONPATH=. or an editable install)
    python fit_erosion.py                 # all enabled motors in motors.yaml
    python fit_erosion.py --smoke         # only test_set (L1520T, K1103X)
    python fit_erosion.py --motors J570W,J510W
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

# Allow running from the repo root without installing the package.
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from erosion_fit.catalog import (  # noqa: E402
    enrich_from_pdfs,
    geometry_complete,
    load_catalog,
    motor_to_si,
    select_motors,
)
from erosion_fit.fit import fit_erosion  # noqa: E402
from erosion_fit.plotting import plot_motor_overlay, plot_summary  # noqa: E402
from erosion_fit.propellants import propellant_from_designation, propellant_name  # noqa: E402
from erosion_fit.thrustcurve import download_samples, measured_stats, search_motor  # noqa: E402

PSI = 6894.757


def _parse_weights(text: str) -> Dict[str, float]:
    # format: rmse=1,impulse=0.5,burn_time=0.5,peak=0.25
    out = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=")
        out[k.strip()] = float(v)
    return out


def process_motor(
    entry: Dict[str, Any],
    defaults: Dict[str, Any],
    cache_dir: str,
    out_dir: str,
    weights: Dict[str, float],
    coeff_max: float,
    timestep: float = 0.001,
) -> Dict[str, Any]:
    des = entry["designation"]
    print("=== {}".format(des))
    entry = enrich_from_pdfs(entry, cache_dir)
    if not geometry_complete(entry):
        raise ValueError(
            "Incomplete geometry for {} (need grain count/OD/length/core and "
            "nozzle throat/exit/throat_length). Fill erosion_fit/motors.yaml or "
            "re-run python -m erosion_fit.build_geometry.".format(des)
        )

    si = motor_to_si(entry, defaults)
    prop = propellant_from_designation(des, entry.get("prop_info"))
    print("  propellant: {}".format(propellant_name(prop)))
    print(
        "  grains: {} x OD={:.3f} in L={:.3f} in core={:.3f} in".format(
            entry["grains"]["count"],
            entry["grains"]["od_in"],
            entry["grains"]["length_in"],
            entry["grains"]["core_in"],
        )
    )
    print(
        "  nozzle: throat={:.3f} in exit={:.3f} in Lt={:.4f} in".format(
            entry["nozzle"]["throat_in"],
            entry["nozzle"]["exit_in"],
            float(entry["nozzle"].get("throat_length_in") or 0.0),
        )
    )

    meta = search_motor(des, defaults.get("manufacturer", "AeroTech"))
    t_meas, f_meas, file_meta = download_samples(meta["motorId"], prefer_source=defaults.get("curve_source", "mfr"))
    # Prefer cert stats from search when present; else integrate the curve
    ms = measured_stats(t_meas, f_meas)
    if meta.get("totImpulseNs"):
        ms["impulse"] = float(meta["totImpulseNs"])
    if meta.get("burnTimeS"):
        ms["burn_time"] = float(meta["burnTimeS"])
    if meta.get("maxThrustN"):
        ms["peak"] = float(meta["maxThrustN"])
    if meta.get("avgThrustN"):
        ms["avg_thrust"] = float(meta["avgThrustN"])
    print(
        "  measured: I={:.1f} Ns  peak={:.1f} N  tb={:.3f} s  (curve {}/{}, {} pts)".format(
            ms["impulse"],
            ms["peak"],
            ms["burn_time"],
            file_meta.get("format"),
            file_meta.get("source"),
            len(t_meas),
        )
    )

    fit = fit_erosion(
        si,
        t_meas,
        f_meas,
        ms,
        prop_props=prop,
        coeff_bounds=(0.0, coeff_max),
        weights=weights,
        timestep=timestep,
    )
    m = fit["metrics"]
    print(
        "  fitted erosionCoeff={:.6e} m/(s·Pa)  obj={:.4f}  rmse={:.4f}  "
        "dI={:.2%}  dtb={:.2%}  dpeak={:.2%}".format(
            fit["coeff"], m["objective"], m["rmse"], m["err_impulse"], m["err_burn_time"], m["err_peak"]
        )
    )
    print(
        "  sim (fitted): I={:.1f} Ns  peak={:.1f} N  tb={:.3f} s  Pavg={:.0f} psi  dThroat={:.3f} mm".format(
            fit["stats"]["impulse"],
            fit["stats"]["peak"],
            fit["stats"]["burn_time"],
            fit["stats"]["avg_pressure"] / PSI,
            fit["stats"]["final_d_throat"] * 1e3,
        )
    )

    motor_dir = os.path.join(out_dir, des)
    os.makedirs(motor_dir, exist_ok=True)
    plot_motor_overlay(os.path.join(motor_dir, "thrust_overlay.png"), des, t_meas, f_meas, fit)

    # Persist arrays lightly
    np.savez_compressed(
        os.path.join(motor_dir, "curves.npz"),
        t_meas=t_meas,
        f_meas=f_meas,
        t_sim=fit["series"]["t"],
        f_sim=fit["series"]["f"],
        t_base=fit["baseline"]["series"]["t"],
        f_base=fit["baseline"]["series"]["f"],
    )

    row = {
        "designation": des,
        "case": entry.get("case"),
        "propellant": fit["stats"]["propellant"],
        "prop_info": entry.get("prop_info") or meta.get("propInfo"),
        "erosion_coeff": fit["coeff"],
        "objective": m["objective"],
        "rmse": m["rmse"],
        "err_impulse": m["err_impulse"],
        "err_burn_time": m["err_burn_time"],
        "err_peak": m["err_peak"],
        "meas_impulse": ms["impulse"],
        "meas_peak": ms["peak"],
        "meas_burn_time": ms["burn_time"],
        "sim_impulse": fit["stats"]["impulse"],
        "sim_peak": fit["stats"]["peak"],
        "burn_time_s": fit["stats"]["burn_time"],
        "avg_pressure_pa": fit["stats"]["avg_pressure"],
        "avg_pressure_psi": fit["stats"]["avg_pressure"] / PSI,
        "final_d_throat_m": fit["stats"]["final_d_throat"],
        "throat_m": si["throat_m"],
        "exit_m": si["exit_m"],
        "grain_count": si["grain_count"],
        "grain_core_m": si["grain_core_m"],
        "baseline_objective": fit["baseline"]["metrics"]["objective"],
        "thrustcurve_motor_id": meta.get("motorId"),
        "curve_format": file_meta.get("format"),
        "curve_source": file_meta.get("source"),
    }
    with open(os.path.join(motor_dir, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(row, fh, indent=2)
    return row


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fit openMotor throat erosionCoeff to thrustcurve.org data")
    ap.add_argument("--catalog", default=os.path.join(_ROOT, "erosion_fit", "motors.yaml"))
    ap.add_argument("--out", default="erosion_fit_results")
    ap.add_argument("--cache", default="erosion_fit_cache")
    ap.add_argument("--motors", help="Comma-separated designations (default: all enabled)")
    ap.add_argument("--smoke", action="store_true", help="Only motors marked test_set: true (quick check)")
    ap.add_argument(
        "--all-enabled",
        action="store_true",
        help="All enabled motors (default when --smoke/--motors omitted; kept for compatibility)",
    )
    ap.add_argument("--weights", default="rmse=1,impulse=0.5,burn_time=0.5,peak=0.25")
    ap.add_argument("--coeff-max", type=float, default=5e-8, help="Upper bound for erosionCoeff (m/(s·Pa))")
    ap.add_argument("--timestep", type=float, default=0.001, help="IB sim timestep (s); default 1 ms for faster fits")
    args = ap.parse_args(argv)

    catalog = load_catalog(args.catalog)
    defaults = catalog.get("defaults") or {}
    names = [s.strip() for s in args.motors.split(",")] if args.motors else None
    # Default = every enabled motor. --smoke limits to test_set. --motors wins when given.
    test_only = bool(args.smoke) and names is None
    motors = select_motors(catalog, names=names, test_set_only=test_only)
    if not motors:
        print("No motors selected. Enable entries in motors.yaml, or pass --motors / --smoke")
        return 1
    print(
        "Selected {} motor(s){}".format(
            len(motors),
            " (test_set / --smoke)" if test_only else (" (" + ",".join(names) + ")" if names else " (all enabled)"),
        )
    )

    weights = _parse_weights(args.weights)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    failures: List[str] = []
    for entry in motors:
        try:
            rows.append(
                process_motor(
                    entry, defaults, args.cache, args.out, weights, args.coeff_max, timestep=args.timestep
                )
            )
        except Exception as e:  # noqa: BLE001 — keep batch going
            failures.append("{}: {}".format(entry.get("designation"), e))
            print("  FAILED:", e)
            traceback.print_exc()

    if rows:
        csv_path = os.path.join(args.out, "summary.csv")
        fields = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
            json.dump({"results": rows, "failures": failures, "weights": weights}, fh, indent=2)
        plot_summary(os.path.join(args.out, "summary.png"), rows)
        print("\nWrote {} and plots in {}".format(csv_path, os.path.abspath(args.out)))
        print("erosionCoeff by motor:")
        for r in rows:
            print("  {:>10}  {:.6e}  ({})".format(r["designation"], r["erosion_coeff"], r["propellant"]))

    if failures:
        print("\nFailures ({}):".format(len(failures)))
        for f in failures:
            print(" ", f)
        return 2 if not rows else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
