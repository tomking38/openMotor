"""Diagnostic figures for the CEA-by-family erosion fit.

Summary figures are drawn from ``per_motor.csv`` and ``per_family.csv``.
Thrust-curve helpers draw arrays the simulator already produced. Matplotlib is
imported lazily and forced onto the Agg backend so a headless run still writes
PNGs. If matplotlib cannot be imported, callers get a warning and an empty
file list.
"""

from __future__ import annotations

import csv
import math
import os
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SUMMARY_MODELS: Tuple[str, ...] = ("constantScale", "bartz", "evansNonmetal", "geisler")
EMPIRICAL_MODELS: Tuple[str, ...] = ("bartz", "evansNonmetal", "geisler")
FIGURE_NAMES: Tuple[str, ...] = (
    "fig1_fitted_params_by_family.png",
    "fig2_spread_and_rmse.png",
    "fig3_s_vs_ke_and_families.png",
)

# Colorblind-friendly point colors. Bound hits are drawn in a second hue so a
# clipped fit is obvious without reading the CSV.
_INTERIOR = "#4C78A8"
_UPPER = "#E45756"
_NEAR_UPPER = "#F58518"
_LOWER = "#54A24B"
_NEAR_LOWER = "#B279A2"
_ZERO = "#333333"

CURVE_STYLE: Dict[str, Dict[str, Any]] = {
    "measured": {"color": "black", "lw": 2.0, "ls": "-"},
    "baseline": {"color": "0.45", "lw": 1.5, "ls": "--"},
    "constantScale": {"color": "#0072B2", "lw": 1.7, "ls": "-"},
    "bartz": {"color": "#E69F00", "lw": 1.7, "ls": "-"},
    "evansNonmetal": {"color": "#009E73", "lw": 1.7, "ls": "-"},
    "geisler": {"color": "#D55E00", "lw": 1.7, "ls": "-"},
}


def load_pyplot():
    """Return pyplot on the Agg backend, or ``None`` when matplotlib is missing."""
    try:
        import matplotlib

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*matplotlib.use.*")
            matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        print(
            f"WARNING: matplotlib is unavailable ({exc}); skipping diagnostic figures.",
            flush=True,
        )
        return None
    return plt


def _looks_numeric(text: str) -> bool:
    try:
        float(text)
    except (TypeError, ValueError):
        return False
    return True


def read_csv_rows(path: str) -> List[Dict[str, Any]]:
    """Read a fit CSV and coerce numeric fields. Missing file returns ``[]``."""
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    for row in rows:
        for key, value in list(row.items()):
            if value is None or value == "":
                continue
            if isinstance(value, str) and _looks_numeric(value):
                row[key] = float(value)
    return rows


def load_result_tables(output_dir: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    return (
        read_csv_rows(os.path.join(output_dir, "per_motor.csv")),
        read_csv_rows(os.path.join(output_dir, "per_family.csv")),
    )


def select_chemistry(rows: Sequence[Mapping[str, Any]]) -> str:
    """Prefer the CEA block when a directory contains more than one chemistry."""
    found: List[str] = []
    for row in rows:
        chem = str(row.get("chemistry") or "")
        if chem and chem not in found:
            found.append(chem)
    if "cea" in found:
        return "cea"
    return found[0] if found else ""


def _filter_chemistry(rows: Sequence[Mapping[str, Any]], chemistry: str) -> List[Dict[str, Any]]:
    if not chemistry:
        return [dict(row) for row in rows]
    kept = [dict(row) for row in rows if str(row.get("chemistry") or chemistry) == chemistry]
    return kept or [dict(row) for row in rows]


def _finite(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _bounds_for(row: Mapping[str, Any], model: str) -> Tuple[float, float]:
    lo = _finite(row.get("bound_lo"))
    hi = _finite(row.get("bound_hi"))
    if lo is not None and hi is not None and lo < hi:
        return lo, hi
    from erosion_fit.global_fit import default_bounds

    return default_bounds(model)


def fit_status(row: Mapping[str, Any], model: str) -> str:
    """``lower``, ``upper``, ``near_lower``, ``near_upper``, ``zero``, or ``''``."""
    value = _finite(row.get("value"))
    if value is not None and value <= 0.0:
        return "zero"
    at = str(row.get("at_bound") or "").strip()
    near = str(row.get("near_bound") or "").strip()
    if at in ("lower", "upper"):
        return at
    if near in ("lower", "upper"):
        return "near_" + near
    if value is None:
        return ""
    from erosion_fit.cea_families import bound_proximity

    search = str(row.get("search") or "log10")
    return bound_proximity(value, _bounds_for(row, model), search=search)


def _families(*groups: Sequence[Mapping[str, Any]]) -> List[str]:
    order: List[str] = []
    for rows in groups:
        for row in rows:
            family = str(row.get("family") or "unknown")
            if family not in order:
                order.append(family)
    return order


def _rows_for(rows: Sequence[Mapping[str, Any]], model: str, scope: str) -> List[Dict[str, Any]]:
    found = []
    for row in rows:
        if str(row.get("model") or "") != model:
            continue
        row_scope = str(row.get("scope") or "")
        if row_scope and row_scope != scope:
            continue
        if scope == "motor" and not row.get("designation") and row_scope != "motor":
            continue
        if _finite(row.get("value")) is None:
            continue
        found.append(dict(row))
    return found


def _marker(status: str) -> Tuple[str, str, float]:
    if status == "upper":
        return "s", _UPPER, 46
    if status == "near_upper":
        return "^", _NEAR_UPPER, 52
    if status == "lower":
        return "s", _LOWER, 46
    if status == "near_lower":
        return "v", _NEAR_LOWER, 52
    if status == "zero":
        return "x", _ZERO, 42
    return "o", _INTERIOR, 36


def _display_y(value: float, lo: float, positives: Sequence[float]) -> float:
    """Place a non-positive fit just below the log axis instead of dropping it."""
    if value > 0.0:
        return value
    floor = lo if lo > 0.0 else (min(positives) if positives else 1e-12)
    return floor / (10 ** 0.7)


def _style_axes(ax) -> None:
    ax.grid(True, which="both", linestyle=":", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _legend_proxies(plt):
    from matplotlib.lines import Line2D

    specs = [
        ("per-motor", "o", _INTERIOR, 7, None),
        ("per-family", "D", _INTERIOR, 7, "black"),
        ("upper bound", "s", _UPPER, 7, None),
        ("near upper", "^", _NEAR_UPPER, 8, None),
        ("lower bound", "s", _LOWER, 7, None),
        ("near lower", "v", _NEAR_LOWER, 8, None),
        ("zero erosion", "x", _ZERO, 7, None),
    ]
    handles = []
    for label, marker, color, size, edge in specs:
        handles.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                color=color if marker == "x" else "none",
                markerfacecolor="none" if marker == "x" else color,
                markeredgecolor=edge or color,
                markersize=size,
                linestyle="None",
                label=label,
            )
        )
    handles.append(Line2D([0], [0], color="0.25", ls="--", lw=1.0, label="search bound"))
    return handles


def _fig1(plt, path: str, motor_rows, family_rows, *, dpi: int) -> None:
    families = _families(motor_rows, family_rows) or ["(none)"]
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.6))
    for ax, model in zip(axes.ravel(), SUMMARY_MODELS):
        motors = _rows_for(motor_rows, model, "motor")
        families_fit = _rows_for(family_rows, model, "family")
        quantity = "ke" if model == "constantScale" else "S"
        ax.set_title(f"{model}   {quantity}", loc="left", fontsize=11)
        if not motors and not families_fit:
            ax.text(0.5, 0.5, "no fits", transform=ax.transAxes, ha="center", va="center", color="0.4")
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        sample = (families_fit or motors)[0]
        lo, hi = _bounds_for(sample, model)
        positives = [
            float(row["value"])
            for row in motors + families_fit
            if _finite(row.get("value")) is not None and float(row["value"]) > 0.0
        ]
        by_family: Dict[str, List[Dict[str, Any]]] = {name: [] for name in families}
        for row in motors:
            by_family.setdefault(str(row.get("family") or "unknown"), []).append(row)
        xs, ys, colors, markers, sizes = [], [], [], [], []
        saw_zero = False
        for index, family in enumerate(families):
            group = by_family.get(family, [])
            n = len(group)
            for i, row in enumerate(group):
                value = float(row["value"])
                status = fit_status(row, model)
                if status == "zero":
                    saw_zero = True
                marker, color, size = _marker(status)
                span = min(0.5, 0.14 * max(n - 1, 1))
                offset = 0.0 if n <= 1 else (i - (n - 1) / 2.0) * (span / max(n - 1, 1))
                xs.append(index + offset)
                ys.append(_display_y(value, lo, positives))
                colors.append(color)
                markers.append(marker)
                sizes.append(size)
        for x, y, color, marker, size in zip(xs, ys, colors, markers, sizes):
            style = {"linewidths": 0.8}
            # Unfilled markers ('x') take their color from facecolor, not edgecolor.
            if marker == "x":
                style["linewidths"] = 1.2
            else:
                style["edgecolors"] = color
            ax.scatter([x], [y], c=color, marker=marker, s=size, zorder=3, **style)
        for row in families_fit:
            family = str(row.get("family") or "unknown")
            if family not in families:
                continue
            value = float(row["value"])
            status = fit_status(row, model)
            if status == "zero":
                saw_zero = True
            _marker_name, color, _size = _marker(status)
            ax.scatter(
                [families.index(family)],
                [_display_y(value, lo, positives)],
                c=color,
                marker="D",
                s=78,
                zorder=4,
                linewidths=0.8,
                edgecolors="black",
            )
        if lo > 0.0:
            ax.axhline(lo, color="0.35", ls="--", lw=0.8, zorder=1)
            ax.axhspan(lo, lo * (10 ** 0.05), color=_NEAR_LOWER, alpha=0.12, zorder=0)
        if hi > 0.0:
            ax.axhline(hi, color="0.15", ls="--", lw=0.8, zorder=1)
            ax.axhspan(hi / (10 ** 0.05), hi, color=_NEAR_UPPER, alpha=0.12, zorder=0)
        ax.set_yscale("log")
        ax.set_xticks(range(len(families)))
        ax.set_xticklabels(families, rotation=32, ha="right", fontsize=8)
        ax.set_xlim(-0.6, len(families) - 0.4)
        ylabel = "ke  [m/(s·Pa)]" if model == "constantScale" else "S  (erosion scale)"
        ax.set_ylabel(ylabel)
        if saw_zero and lo > 0.0:
            # Keep the sentinel marker visibly below the lower bound line.
            ax.set_ylim(bottom=_display_y(0.0, lo, positives) / 1.8)
        _style_axes(ax)
    fig.legend(
        handles=_legend_proxies(plt),
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
        fontsize=8,
    )
    fig.suptitle("Fitted ke and S by propellant family", fontsize=14, y=0.98)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _spread_annotation(values: Sequence[float], pinned: Sequence[bool]) -> str:
    from erosion_fit.cea_families import spread_stats

    overall = spread_stats(values)
    kept = [value for value, flag in zip(values, pinned) if not flag]
    extra = spread_stats(kept)

    def fmt(stats: Mapping[str, Any], key: str) -> str:
        number = stats.get(key)
        try:
            number = float(number)
        except (TypeError, ValueError):
            return "n/a"
        if not math.isfinite(number):
            return "n/a"
        return f"{number:.2f}"

    return (
        f"CV {fmt(overall, 'cv')}   GSD {fmt(overall, 'gsd')}\n"
        f"ex-bound CV {fmt(extra, 'cv')}   GSD {fmt(extra, 'gsd')}"
    )


def _fig2(plt, path: str, motor_rows, family_rows, *, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 6.4))
    left, right = axes
    positions = []
    labels = []
    for index, model in enumerate(SUMMARY_MODELS):
        rows = _rows_for(motor_rows, model, "motor")
        values = [float(row["value"]) for row in rows]
        pinned = [str(row.get("at_bound") or "") in ("lower", "upper") for row in rows]
        positive = [value for value in values if value > 0.0]
        if positive:
            median = float(np.median(positive))
            ratios = [value / median for value in positive]
            position = index + 1
            left.boxplot(
                ratios,
                positions=[position],
                widths=0.45,
                showfliers=False,
                medianprops={"color": "black"},
                boxprops={"color": _INTERIOR},
                whiskerprops={"color": _INTERIOR},
                capprops={"color": _INTERIOR},
            )
            jitter = (np.arange(len(ratios)) - (len(ratios) - 1) / 2.0) * 0.0
            left.scatter(
                np.full(len(ratios), position) + jitter,
                ratios,
                s=22,
                color=_INTERIOR,
                alpha=0.85,
                zorder=3,
            )
        positions.append(index + 1)
        labels.append(f"{model}\n{_spread_annotation(values, pinned)}")
    left.set_xticks(positions)
    left.set_xticklabels(labels, fontsize=7.5)
    left.set_yscale("log")
    left.set_ylabel("value / median(value)")
    left.set_title("Normalized spread", loc="left")
    _style_axes(left)

    width = 0.36
    x = np.arange(len(SUMMARY_MODELS))
    motor_means = []
    family_means = []
    for model in SUMMARY_MODELS:
        motor_rmse = [
            float(row["mean_rmse"])
            for row in _rows_for(motor_rows, model, "motor")
            if _finite(row.get("mean_rmse")) is not None
        ]
        family_rmse = [
            float(row["mean_rmse"])
            for row in _rows_for(family_rows, model, "family")
            if _finite(row.get("mean_rmse")) is not None
        ]
        motor_means.append(float(np.mean(motor_rmse)) if motor_rmse else 0.0)
        family_means.append(float(np.mean(family_rmse)) if family_rmse else 0.0)
    bars_m = right.bar(x - width / 2, motor_means, width, label="per-motor mean", color=_INTERIOR)
    bars_f = right.bar(x + width / 2, family_means, width, label="per-family mean", color=_NEAR_UPPER)
    ceiling = max(motor_means + family_means + [0.0])
    right.set_ylim(0, ceiling * 1.25 + 0.02)
    for bars in (bars_m, bars_f):
        for bar in bars:
            height = bar.get_height()
            if height <= 0.0:
                continue
            right.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    right.set_xticks(x)
    right.set_xticklabels(list(SUMMARY_MODELS), fontsize=9)
    right.set_ylabel("mean thrust RMSE")
    right.set_title("Thrust RMSE", loc="left")
    right.legend(frameon=False, loc="upper right")
    _style_axes(right)
    fig.suptitle("Spread and thrust error across erosion models", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> str:
    if len(xs) < 3:
        return "n/a"
    from scipy.stats import spearmanr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho = spearmanr(xs, ys).statistic
    try:
        rho = float(rho)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(rho):
        return "n/a"
    return f"{rho:.2f}"


def _fig3(plt, path: str, motor_rows, family_rows, *, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.6))
    left, right = axes
    ke_rows = _rows_for(motor_rows, "constantScale", "motor")
    ke_by_motor = {str(row.get("designation")): float(row["value"]) for row in ke_rows if float(row["value"]) > 0.0}
    for model in EMPIRICAL_MODELS:
        xs, ys = [], []
        for row in _rows_for(motor_rows, model, "motor"):
            ke = ke_by_motor.get(str(row.get("designation")))
            s_value = float(row["value"])
            if ke is None or s_value <= 0.0:
                continue
            xs.append(ke)
            ys.append(s_value)
        style = CURVE_STYLE[model]
        left.scatter(xs, ys, s=36, color=style["color"], label=f"{model}   ρ={_spearman(xs, ys)}", zorder=3)
    left.set_xscale("log")
    left.set_yscale("log")
    left.set_xlabel("fitted ke  [m/(s·Pa)]")
    left.set_ylabel("fitted S")
    left.set_title("Per-motor S vs ke", loc="left")
    left.legend(frameon=False, fontsize=8, loc="best")
    _style_axes(left)

    families = _families(family_rows, motor_rows)
    models = list(SUMMARY_MODELS)
    data = np.full((len(families), len(models)), np.nan)
    for i, family in enumerate(families):
        for j, model in enumerate(models):
            family_hit = [
                float(row["mean_rmse"])
                for row in _rows_for(family_rows, model, "family")
                if str(row.get("family") or "") == family and _finite(row.get("mean_rmse")) is not None
            ]
            if family_hit:
                data[i, j] = family_hit[0]
                continue
            motor_hit = [
                float(row["mean_rmse"])
                for row in _rows_for(motor_rows, model, "motor")
                if str(row.get("family") or "") == family and _finite(row.get("mean_rmse")) is not None
            ]
            if motor_hit:
                data[i, j] = float(np.mean(motor_hit))
    if families:
        cmap = plt.cm.YlOrRd.copy()
        if hasattr(cmap, "with_extremes"):
            cmap = cmap.with_extremes(bad="#f0f0f0")
        else:
            cmap.set_bad("#f0f0f0")
        image = right.imshow(np.ma.masked_invalid(data), cmap=cmap, aspect="auto")
        finite = data[np.isfinite(data)]
        midpoint = float(np.nanmin(finite) + 0.55 * (np.nanmax(finite) - np.nanmin(finite))) if finite.size else 0.0
        for i in range(len(families)):
            for j in range(len(models)):
                value = data[i, j]
                if not math.isfinite(value):
                    continue
                right.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if value >= midpoint else "black",
                )
        right.set_xticks(range(len(models)))
        right.set_xticklabels(models, rotation=25, ha="right", fontsize=8)
        right.set_yticks(range(len(families)))
        right.set_yticklabels(families, fontsize=8)
        fig.colorbar(image, ax=right, fraction=0.046, pad=0.04, label="thrust RMSE")
    else:
        right.text(0.5, 0.5, "no fits", transform=right.transAxes, ha="center", va="center")
    right.set_title("Per-family thrust RMSE", loc="left")
    fig.suptitle("S against ke, and which families the models miss", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def write_summary_figures(output_dir: str, *, dpi: int = 180) -> List[str]:
    """Write the three summary PNGs. Returns the paths that were written."""
    plt = load_pyplot()
    if plt is None:
        return []
    motor_rows, family_rows = load_result_tables(output_dir)
    if not motor_rows and not family_rows:
        print(
            f"WARNING: no per_motor.csv or per_family.csv in {output_dir}; skipping summary figures.",
            flush=True,
        )
        return []
    chemistry = select_chemistry(list(motor_rows) + list(family_rows))
    motor_rows = _filter_chemistry(motor_rows, chemistry)
    family_rows = _filter_chemistry(family_rows, chemistry)
    figure_dir = os.path.join(output_dir, "figures")
    os.makedirs(figure_dir, exist_ok=True)
    writers = (_fig1, _fig2, _fig3)
    written: List[str] = []
    for name, writer in zip(FIGURE_NAMES, writers):
        path = os.path.join(figure_dir, name)
        writer(plt, path, motor_rows, family_rows, dpi=dpi)
        written.append(os.path.abspath(path))
    return written


def thrust_rise_time(time: Sequence[float], thrust: Sequence[float]) -> float:
    """Time at which thrust reaches 5% of its peak. Matches the fit metric."""
    t = np.asarray(time, dtype=float)
    f = np.asarray(thrust, dtype=float)
    if t.size == 0 or f.size == 0 or not np.isfinite(f).any():
        return 0.0
    peak = float(np.nanmax(f))
    if not math.isfinite(peak) or peak <= 0.0:
        return 0.0
    idx = int(np.argmax(f >= 0.05 * peak))
    return float(t[idx])


def curve_legend(curve: Mapping[str, Any]) -> str:
    """Legend text: model, fitted parameter, and thrust RMSE."""
    rmse = _finite(curve.get("rmse"))
    rmse_txt = "RMSE n/a" if rmse is None else f"RMSE {rmse:.3f}"
    if not curve.get("ok", True):
        return f"{curve.get('model') or curve.get('label') or 'sim'}  failed"
    if curve.get("kind") == "baseline":
        return f"no erosion   {rmse_txt}"
    model = str(curve.get("model") or "")
    param = "ke" if model == "constantScale" else "S"
    value = _finite(curve.get("value"))
    value_txt = "n/a" if value is None else f"{value:.4g}"
    source = " (family)" if curve.get("source") == "family" else ""
    return f"{model}  {param}={value_txt}{source}   {rmse_txt}"


def _plot_curves(ax, t_meas, f_meas, curves: Sequence[Mapping[str, Any]], *, legend: bool) -> None:
    measured_shift = thrust_rise_time(t_meas, f_meas)
    style = CURVE_STYLE["measured"]
    ax.plot(
        np.asarray(t_meas, dtype=float) - measured_shift,
        np.asarray(f_meas, dtype=float),
        color=style["color"],
        lw=style["lw"],
        ls=style["ls"],
        label="measured",
        zorder=4,
    )
    for curve in curves:
        t = np.asarray(curve.get("t") or [], dtype=float)
        f = np.asarray(curve.get("f") or [], dtype=float)
        if t.size == 0 or f.size == 0:
            continue
        key = "baseline" if curve.get("kind") == "baseline" else str(curve.get("model") or "")
        look = CURVE_STYLE.get(key, CURVE_STYLE["bartz"])
        ax.plot(
            t - thrust_rise_time(t, f),
            f,
            color=look["color"],
            lw=look["lw"] if legend else max(1.1, look["lw"] - 0.4),
            ls=look["ls"],
            label=curve_legend(curve),
            zorder=3,
        )
    ax.set_xlabel("Time from thrust rise (s)")
    ax.set_ylabel("Thrust (N)")
    ax.grid(True, linestyle=":", alpha=0.35)
    if legend:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, frameon=False, fontsize=8)


def plot_motor_thrust(
    path: str,
    *,
    designation: str,
    family: str,
    t_meas,
    f_meas,
    curves: Sequence[Mapping[str, Any]],
    dpi: int = 180,
) -> None:
    """One motor: measured curve, no-erosion baseline, and each fitted model."""
    plt = load_pyplot()
    if plt is None:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.4, 5.1))
    _plot_curves(ax, t_meas, f_meas, curves, legend=True)
    ax.set_title(f"{designation}   {family}", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _shared_curve_handles(curves: Sequence[Mapping[str, Any]]):
    """Short legend for a contact sheet. RMSE stays on the per-motor PNG."""
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color=CURVE_STYLE["measured"]["color"], lw=2.0, label="measured"),
    ]
    seen = set()
    for curve in curves:
        key = "baseline" if curve.get("kind") == "baseline" else str(curve.get("model") or "")
        if key in seen:
            continue
        seen.add(key)
        look = CURVE_STYLE.get(key)
        if look is None:
            continue
        label = "no erosion" if key == "baseline" else key
        handles.append(Line2D([0], [0], color=look["color"], lw=look["lw"], ls=look["ls"], label=label))
    return handles


def plot_family_sheet(
    path: str,
    *,
    family: str,
    motors: Sequence[Mapping[str, Any]],
    dpi: int = 160,
) -> None:
    """One subplot per motor, with a single legend for the whole family."""
    plt = load_pyplot()
    if plt is None or not motors:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    n = len(motors)
    ncols = 1 if n <= 1 else 2 if n <= 4 else 3
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.7 * ncols, 3.35 * nrows + 0.9), squeeze=False)
    flat = list(axes.ravel())
    sample_curves: List[Mapping[str, Any]] = []
    for ax, motor in zip(flat, motors):
        _plot_curves(ax, motor["t_meas"], motor["f_meas"], motor["curves"], legend=False)
        ax.set_title(str(motor["designation"]), fontsize=10, loc="left")
        if not sample_curves:
            sample_curves = list(motor["curves"])
    for ax in flat[n:]:
        ax.axis("off")
    fig.legend(
        handles=_shared_curve_handles(sample_curves),
        loc="lower center",
        ncol=min(3, 1 + len(sample_curves)),
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
        fontsize=8,
    )
    fig.suptitle(f"{family} thrust curves", fontsize=14)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def family_slug(name: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(name or "").strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "unknown"


def safe_filename(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._+-" else "_" for ch in str(name or "").strip())
    return cleaned or "motor"
