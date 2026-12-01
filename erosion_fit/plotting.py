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
