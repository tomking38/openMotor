"""Headless sensitivity sweeps for openMOTOR: core offset and core taper.

Runs without the GUI (the GUI is untouched; `python main.py` still works).

What it does
    Loads a .ric file saved from the GUI, then for each sweep value it rebuilds the
    selected BATES grains as either:
      offset -> Moon Burner grain (same OD, core, length, inhibited ends) with core offset e
      taper  -> Conical grain with the SAME mean core diameter, and
                aft core - forward core = delta (delta > 0: aft end bigger, delta < 0: forward end bigger)
    Everything else in the .ric (propellant, nozzle, igniter, hump, timestep...) is kept.
    Baseline (value 0): Moon Burner with zero offset for the offset sweep, original BATES for taper.

Usage (from the repo root, venv activated)
    python sweep.py "path\\to\\motor.ric"                          # both sweeps, defaults below
    python sweep.py motor.ric --mode offset --max-mm 1 --steps 5
    python sweep.py motor.ric --mode taper --max-mm 2 --steps 9   # taper runs -2..+2 mm
    python sweep.py motor.ric --grains 0,1 --jobs 4 --out results
    python sweep.py motor.ric --data-thrust test.csv --data-pressure test_p.csv

    Data CSVs: two columns, time [s] and value, optional header row. Thrust in N,
    pressure in the unit given by --data-pressure-unit (default psi).

Outputs (in --out, default sweep_results/)
    <mode>_thrust.png, <mode>_pressure.png   curves for every sweep value
    <mode>_summary.png                       burn time, tail-off, impulse, peak pressure vs sweep value
    <mode>_summary.csv                       same numbers as a table
"""

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

# ---- EDITABLE SETTINGS --------------------------------------------------------------
DEFAULT_MAX_MM = 2.0          # sweep goes 0..max (offset) or -max..+max (taper)
DEFAULT_STEPS = 5             # number of offset values (0 included); taper uses 2*steps-1
DEFAULT_MAP_DIM = 1000        # Moon Burner FMM grid; >=1000 needed to resolve sub-mm offsets (max 2000)
TAIL_START_FRAC = 0.80        # tail-off starts when thrust last falls below this x average thrust
TAIL_END_FRAC = 0.05          # tail-off ends when thrust last falls below this x peak thrust
PSI = 6894.757
# --------------------------------------------------------------------------------------


def loadMotorDict(path):
    from uilib.fileIO import loadFile, fileTypes
    return loadFile(path, fileTypes.MOTOR)


def buildVariant(motorDict, mode, valueMm, grainIdx, mapDim):
    """Returns a copy of the motor dict with the chosen grains modified.
    Offset 0 is still a Moon Burner (same FMM solver as the other cases, so discretisation
    error doesn't show up as a fake offset effect). Taper 0 is the original BATES (Conical
    can't have equal diameters)."""
    import copy
    d = copy.deepcopy(motorDict)
    if valueMm == 0 and mode == "taper":
        return d
    value = valueMm / 1000.0
    for i in grainIdx:
        g = d["grains"][i]
        if g["type"] != "BATES":
            raise ValueError("Grain {} is {}, sweep only converts BATES grains".format(i, g["type"]))
        p = g["properties"]
        base = {"diameter": p["diameter"], "length": p["length"], "inhibitedEnds": p["inhibitedEnds"]}
        if mode == "offset":
            g["type"] = "Moon Burner"
            g["properties"] = dict(base, coreDiameter=p["coreDiameter"], coreOffset=value)
        else:  # taper, mean core diameter kept constant
            g["type"] = "Conical"
            g["properties"] = dict(base,
                                   forwardCoreDiameter=p["coreDiameter"] - value / 2,
                                   aftCoreDiameter=p["coreDiameter"] + value / 2)
    if mode == "offset":
        d["config"]["mapDim"] = max(d["config"].get("mapDim", 0), mapDim)
    return d


def tailOff(t, f):
    """Tail-off duration using TAIL_START_FRAC / TAIL_END_FRAC (definitions at top of file)."""
    t, f = np.asarray(t), np.asarray(f)
    if len(f) < 3 or f.max() <= 0:
        return float("nan")
    above = np.where(f >= TAIL_END_FRAC * f.max())[0]
    tEnd = t[above[-1]]
    act = f[: above[-1] + 1]
    avg = np.trapezoid(act, t[: above[-1] + 1]) / tEnd if tEnd > 0 else 0
    start = np.where(f >= TAIL_START_FRAC * avg)[0]
    return float(tEnd - t[start[-1]]) if len(start) else float("nan")


def runOne(args):
    """Worker: simulate one variant. Returns (value, dict of results) or (value, error string)."""
    motorDict, mode, valueMm, grainIdx, mapDim = args
    import motorlib.motor
    from motorlib.simResult import SimAlertLevel
    try:
        motor = motorlib.motor.Motor(buildVariant(motorDict, mode, valueMm, grainIdx, mapDim))
        res = motor.runSimulation()
        errs = [a.description for a in res.getAlertsByLevel(SimAlertLevel.ERROR)]
        if not res.success:
            return valueMm, "sim failed: " + "; ".join(errs)
        t = np.array(res.channels["time"].getData())
        f = np.array(res.channels["force"].getData())
        p = np.array(res.channels["pressure"].getData())
        return valueMm, {
            "t": t, "f": f, "p": p,
            "burnTime": res.getBurnTime(),
            "tailOff": tailOff(t, f),
            "impulse": res.getImpulse(),
            "peakPressure": res.getMaxPressure(),
            "avgThrust": res.getAverageForce(),
        }
    except Exception as e:  # keep the sweep going if one case breaks
        return valueMm, "exception: {}".format(e)


def readData(path, scale=1.0):
    rows = []
    with open(path, newline="") as fh:
        for r in csv.reader(fh):
            try:
                rows.append((float(r[0]), float(r[1]) * scale))
            except (ValueError, IndexError):
                continue  # header or blank line
    return np.array(rows) if rows else None


def plotSweep(mode, results, outDir, dataThrust, dataPressure, pUnit, pScale):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vals = sorted(results)
    cmap = plt.get_cmap("coolwarm" if mode == "taper" else "viridis")
    span = max(abs(v) for v in vals) or 1
    colour = lambda v: cmap(0.5 + 0.5 * v / span) if mode == "taper" else cmap(v / span)
    label = {"offset": "offset {:+.2f} mm", "taper": "aft-fwd {:+.2f} mm"}[mode]

    for key, ylab, data, sc in (("f", "Thrust (N)", dataThrust, 1.0),
                                ("p", "Chamber pressure ({})".format(pUnit), dataPressure, 1 / pScale)):
        fig, ax = plt.subplots(figsize=(9, 5))
        for v in vals:
            r = results[v]
            ax.plot(r["t"], r[key] * sc, color=colour(v), lw=1.8 if v == 0 else 1.2,
                    ls="--" if v == 0 else "-", label=label.format(v) + (" (baseline)" if v == 0 else ""))
        if data is not None:
            ax.plot(data[:, 0], data[:, 1] * (1 if key == "f" else 1 / pScale), "k", lw=1, alpha=0.7, label="test data")
        ax.set_xlabel("Time (s)"); ax.set_ylabel(ylab); ax.grid(alpha=0.3)
        ax.set_title("{} sweep: {}".format(mode, ylab.split(" (")[0].lower()))
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(outDir, "{}_{}.png".format(mode, "thrust" if key == "f" else "pressure")), dpi=150)
        plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    x = np.array(vals)
    for ax, (k, yl, s) in zip(axs.flat, (("burnTime", "Burn time (s)", 1), ("tailOff", "Tail-off (s)", 1),
                                         ("impulse", "Impulse (Ns)", 1),
                                         ("peakPressure", "Peak pressure ({})".format(pUnit), 1 / pScale))):
        ax.plot(x, [results[v][k] * s for v in vals], "o-")
        ax.set_xlabel("Core offset (mm)" if mode == "offset" else "Aft minus forward core dia (mm)")
        ax.set_ylabel(yl); ax.grid(alpha=0.3)
    fig.suptitle("{} sweep summary (tail-off: last {:.0f}% avg thrust to last {:.0f}% peak)".format(
        mode, TAIL_START_FRAC * 100, TAIL_END_FRAC * 100))
    fig.tight_layout()
    fig.savefig(os.path.join(outDir, "{}_summary.png".format(mode)), dpi=150)
    plt.close(fig)

    with open(os.path.join(outDir, "{}_summary.csv".format(mode)), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["value_mm", "burn_time_s", "tail_off_s", "impulse_Ns", "avg_thrust_N",
                    "peak_pressure_" + pUnit])
        for v in vals:
            r = results[v]
            w.writerow([v, r["burnTime"], r["tailOff"], r["impulse"], r["avgThrust"], r["peakPressure"] / pScale])


def main():
    ap = argparse.ArgumentParser(description="openMOTOR core offset / taper sensitivity sweep")
    ap.add_argument("ric", help=".ric motor file saved from the GUI")
    ap.add_argument("--mode", choices=["offset", "taper", "both"], default="both")
    ap.add_argument("--max-mm", type=float, default=DEFAULT_MAX_MM)
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--values", help="explicit comma list of mm values, overrides --max-mm/--steps")
    ap.add_argument("--grains", default="all", help="grain indices to modify, e.g. 0,2 (default all BATES)")
    ap.add_argument("--map-dim", type=int, default=DEFAULT_MAP_DIM)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="sweep_results")
    ap.add_argument("--data-thrust", help="CSV time[s],thrust[N] to overlay")
    ap.add_argument("--data-pressure", help="CSV time[s],pressure to overlay")
    ap.add_argument("--data-pressure-unit", choices=["psi", "Pa", "MPa"], default="psi")
    ap.add_argument("--plot-pressure-unit", choices=["psi", "Pa", "MPa"], default="psi")
    a = ap.parse_args()

    units = {"psi": PSI, "Pa": 1.0, "MPa": 1e6}
    motorDict = loadMotorDict(a.ric)
    if a.grains == "all":
        grainIdx = [i for i, g in enumerate(motorDict["grains"]) if g["type"] == "BATES"]
    else:
        grainIdx = [int(s) for s in a.grains.split(",")]
    if not grainIdx:
        sys.exit("No BATES grains to modify.")

    dataT = readData(a.data_thrust) if a.data_thrust else None
    dataP = readData(a.data_pressure, units[a.data_pressure_unit]) if a.data_pressure else None
    os.makedirs(a.out, exist_ok=True)

    for mode in (["offset", "taper"] if a.mode == "both" else [a.mode]):
        if a.values:
            vals = sorted({float(s) for s in a.values.split(",")} | {0.0})
        elif mode == "offset":
            vals = list(np.linspace(0, a.max_mm, a.steps))
        else:
            vals = list(np.linspace(-a.max_mm, a.max_mm, 2 * a.steps - 1))
        vals = [round(float(v), 6) for v in vals]
        if mode == "offset":
            vals = [abs(v) for v in vals]
        print("{} sweep on grains {}: {} mm".format(mode, grainIdx, vals))

        jobs = [(motorDict, mode, v, grainIdx, a.map_dim) for v in sorted(set(vals))]
        results = {}
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            for v, r in ex.map(runOne, jobs):
                if isinstance(r, str):
                    print("  {:+.3f} mm: {}".format(v, r))
                else:
                    results[v] = r
                    print("  {:+.3f} mm: burn {:.3f} s, tail-off {:.3f} s, impulse {:.1f} Ns".format(
                        v, r["burnTime"], r["tailOff"], r["impulse"]))
        if results:
            plotSweep(mode, results, a.out, dataT, dataP, a.plot_pressure_unit, units[a.plot_pressure_unit])
    print("Plots and CSVs in", os.path.abspath(a.out))


if __name__ == "__main__":  # guard needed on Windows for the process pool
    main()
