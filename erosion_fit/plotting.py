"""Plots for erosion-fit results."""

from __future__ import annotations

import os
from typing import Any, Dict, List

import numpy as np


def plot_motor_overlay(out_path: str, designation: str, t_meas, f_meas, fit: Dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = fit["baseline"]["series"]
    best = fit["series"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t_meas, f_meas, "k", lw=2.0, label="thrustcurve.org")
    ax.plot(base["t"], base["f"], "--", color="C0", lw=1.4, label="sim erosion=0")
    ax.plot(best["t"], best["f"], color="C1", lw=1.8,
            label="sim erosion={:.3e}".format(fit["coeff"]))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Thrust (N)")
    ax.set_title("{} throat-erosion fit".format(designation))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_summary(out_path: str, rows: List[Dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not rows:
        return

    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    coeff = np.array([r["erosion_coeff"] for r in rows], dtype=float)
    labels = [r["designation"] for r in rows]

    def scatter(ax, x, xlab):
        ax.scatter(x, coeff, c=range(len(rows)), cmap="viridis")
        for i, lab in enumerate(labels):
            ax.annotate(lab, (x[i], coeff[i]), fontsize=8, xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel(xlab)
        ax.set_ylabel("erosionCoeff (m/(s·Pa))")
        ax.grid(alpha=0.3)

    scatter(axs[0, 0], np.array([r["throat_m"] * 1e3 for r in rows]), "Throat diameter (mm)")
    scatter(axs[0, 1], np.array([r["avg_pressure_psi"] for r in rows]), "Sim avg pressure (psi)")
    scatter(axs[1, 0], np.array([r["burn_time_s"] for r in rows]), "Sim burn time (s)")
    scatter(axs[1, 1], np.array([r["rmse"] for r in rows]), "Normalized thrust RMSE")

    # Color by propellant family in a small legend via text box
    props = sorted({r["propellant"] for r in rows})
    fig.suptitle("Fitted throat erosion vs motor parameters\nPropellants: " + ", ".join(props))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_global_summary(
    out_path: str,
    rows: List[Dict[str, Any]],
    *,
    model: str,
    global_value: float,
    param: str,
) -> None:
    """Richer diagnostic sheet for a shared-parameter (global) erosion fit."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not rows:
        return

    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    def col(key, default=np.nan):
        vals = []
        for r in rows:
            v = r.get(key, default)
            if v is None:
                vals.append(np.nan)
            else:
                try:
                    vals.append(float(v))
                except (TypeError, ValueError):
                    vals.append(np.nan)
        return np.asarray(vals, dtype=float)

    rmse = col("rmse")
    labels = [r["designation"] for r in rows]
    finite_rmse = rmse[np.isfinite(rmse)]
    mean_rmse = float(np.mean(finite_rmse)) if len(finite_rmse) else float("nan")

    fig, axs = plt.subplots(2, 3, figsize=(14, 8))
    panels = [
        (axs[0, 0], col("throat_mm"), "Throat diameter (mm)"),
        (axs[0, 1], col("avg_pressure_psi"), "Sim avg pressure (psi)"),
        (axs[0, 2], col("burn_time_s"), "Sim burn time (s)"),
        (axs[1, 0], col("diameter_mm"), "Motor diameter (mm)"),
        (axs[1, 1], col("expansion_ratio"), "Expansion ratio Ae/At"),
        (axs[1, 2], col("final_d_throat_mm"), "Final Δthroat diameter (mm)"),
    ]
    for ax, x, xlab in panels:
        mask = np.isfinite(x) & np.isfinite(rmse)
        if not np.any(mask):
            ax.set_xlabel(xlab)
            ax.set_ylabel("Normalized thrust RMSE")
            ax.text(0.5, 0.5, "no finite data", ha="center", va="center", transform=ax.transAxes)
            continue
        idx = np.nonzero(mask)[0]
        ax.scatter(x[mask], rmse[mask], c=idx, cmap="viridis")
        if len(rows) <= 40:
            for i in idx:
                ax.annotate(
                    labels[i],
                    (x[i], rmse[i]),
                    fontsize=7,
                    xytext=(3, 3),
                    textcoords="offset points",
                )
        ax.set_xlabel(xlab)
        ax.set_ylabel("Normalized thrust RMSE")
        ax.grid(alpha=0.3)

    fig.suptitle(
        "Global {} fit ({}={:.4g}) — per-motor RMSE\nmean RMSE={:.4f}, n={}".format(
            model,
            param,
            global_value,
            mean_rmse,
            len(rows),
        )
    )
    fig.tight_layout()
    # Windows can raise OSError(22) on some relative paths / locked files —
    # write via a temp name in the same folder then replace.
    tmp_path = out_path + ".tmp.png"
    fig.savefig(tmp_path, dpi=150)
    plt.close(fig)
    os.replace(tmp_path, out_path)


def plot_group_bars(out_path: str, group_rows: List[Dict[str, Any]], *, title: str) -> None:
    """Bar chart of fitted parameter by group (nozzle family / diameter)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not group_rows:
        return
    names = [r["group"] for r in group_rows]
    vals = [r["value"] for r in group_rows]
    param = group_rows[0].get("param", "value")
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(names)), 4.5))
    ax.bar(names, vals, color="C1")
    ax.set_ylabel(param)
    ax.set_xlabel("Group")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    for i, r in enumerate(group_rows):
        ax.text(i, vals[i], "n={}".format(r["n_motors"]), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
