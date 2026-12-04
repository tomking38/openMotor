"""Trends in fitted throat-erosion coefficients against motor geometry.

Reads the per-motor fits that ``fit_erosion_cea_by_family.py`` wrote
(``per_motor.csv``), joins each motor to its geometry in ``motors.yaml``, and
plots how the fitted ``ke`` (constantScale ``erosion_coeff``) and ``S``
(``erosion_scale`` for bartz / evansNonmetal / geisler) move with throat
diameter and other parameters. No simulation is run.

Features per motor
------------------
From ``motors.yaml`` directly: throat diameter, case diameter, drill-out ratio
(drilled throat / blank throat), throat land length / Dt, expansion ratio,
propellant mass. From the measured thrustcurve.org summary: burn time.

Derived (BATES, both ends burning, the same assumption the fitter uses):

- ``kn0`` / ``kn_mean`` / ``kn_max``: burning area / throat area over the web.
- ``port_throat``: initial core area / throat area.
- ``mass_flux``: mean throat mass flux G = m_prop / (t_burn * A_t) [kg/(m^2 s)].
- ``pc_mean``: mean chamber pressure from mass flow, G * c* [MPa]. c* uses the
  legacy openMotor propellant tab (T, M, gamma), so it does not depend on the
  burn-rate fit.
- ``flame_t``: legacy propellant flame temperature [K].
- ``dd_over_dt``: implied throat diameter growth over the burn from the fitted
  ke, 2 * ke * pc_mean * t_burn / Dt. This puts ke on a dimensionless scale so
  motors with very different pressures and burn times compare directly.

Outputs (``<results>/trends`` by default)
-----------------------------------------
- ``motor_features.csv``: one row per motor, features plus fitted values.
- ``trend_correlations.csv``: Spearman rho of each coefficient against each
  feature, pooled and within propellant family.
- ``trend_regressions.csv``: log-log slopes (with standard errors) of each
  coefficient on throat diameter, with and without family offsets, and on
  Dt + Pc + t_burn together.
- ``trends.md``: the two tables above in Markdown.
- ``fig_t1_ke_vs_features.png``, ``fig_t2_S_<model>_vs_features.png``:
  scatter grids, coloured by family, log-log trend line, rho in each panel.
- ``fig_t3_correlation_heatmap.png``: pooled and within-family rho.
- ``fig_t4_throat_diameter_detail.png``: ke and implied dD/Dt vs Dt with
  per-family lines, and ke vs mean Pc coloured by Dt.

Zero fits (the optimiser chose no erosion) and fits pinned to a search bound
are drawn but left out of the correlations and regressions.

Usage::

    python erosion_fit/coefficient_trends.py
    python erosion_fit/coefficient_trends.py --results erosion_fit/results/cea_by_family --out some/dir
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from erosion_fit.catalog import load_catalog  # noqa: E402
from erosion_fit.family_plotting import fit_status, load_pyplot, read_csv_rows  # noqa: E402
from erosion_fit.propellants import propellant_from_designation  # noqa: E402

IN_TO_M = 0.0254
R_UNIVERSAL = 8314.462618  # J/(kmol K)

COEFFS: Tuple[Tuple[str, str, str], ...] = (
    # (column key, model in per_motor.csv, axis label)
    ("ke", "constantScale", "ke  [m/(s·Pa)]"),
    ("S_bartz", "bartz", "S bartz"),
    ("S_evansNonmetal", "evansNonmetal", "S evansNonmetal"),
    ("S_geisler", "geisler", "S geisler"),
)

# (key, axis label, log axis?)
FEATURES: Tuple[Tuple[str, str, bool], ...] = (
    ("dt_mm", "Throat diameter Dt [mm]", True),
    ("case_mm", "Case diameter [mm]", True),
    ("drill_ratio", "Drilled / blank throat", False),
    ("land_over_dt", "Throat land length / Dt", False),
    ("expansion", "Expansion ratio Ae/At", False),
    ("kn0", "Initial Kn", True),
    ("kn_mean", "Mean Kn over web", True),
    ("port_throat", "Initial port / throat area", True),
    ("mass_flux", "Mean throat mass flux [kg/(m²s)]", True),
    ("pc_mean", "Mean Pc from mass flow [MPa]", True),
    ("burn_time", "Burn time (thrustcurve) [s]", True),
    ("prop_kg", "Propellant mass [kg]", True),
    ("flame_t", "Flame temperature [K]", False),
)

FEATURE_LABEL = {key: label for key, label, _ in FEATURES}


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def _f(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _case_mm(motor: Mapping[str, Any]) -> Optional[float]:
    dia = _f(motor.get("diameter_mm"))
    if dia:
        return dia
    case = str(motor.get("case") or "")
    try:
        return float(case.split("-")[1].split("/")[0])
    except (IndexError, ValueError):
        return None


def bates_kn(count: int, od: float, core: float, length: float, throat: float,
             inhibited_ends: str = "Neither", samples: int = 400) -> Tuple[float, float, float]:
    """Initial, web-mean and maximum Kn of a BATES stack (SI lengths)."""
    ends = {"neither": 2, "top": 1, "bottom": 1, "both": 0}.get(str(inhibited_ends).lower(), 2)
    web = 0.5 * (od - core)
    at = math.pi * throat ** 2 / 4.0
    kns = []
    for x in np.linspace(0.0, web, samples, endpoint=False):
        c = core + 2.0 * x
        L = length - ends * x
        if L <= 0.0 or c >= od:
            break
        ab = math.pi * c * L + ends * math.pi / 4.0 * (od ** 2 - c ** 2)
        kns.append(count * ab / at)
    if not kns:
        return float("nan"), float("nan"), float("nan")
    return kns[0], float(np.mean(kns)), float(np.max(kns))


def cstar(tab: Mapping[str, Any]) -> float:
    k = float(tab["k"])
    R = R_UNIVERSAL / float(tab["m"])
    gamma_fn = math.sqrt(k) * (2.0 / (k + 1.0)) ** ((k + 1.0) / (2.0 * (k - 1.0)))
    return math.sqrt(R * float(tab["t"])) / gamma_fn


def motor_features(motor: Mapping[str, Any], defaults: Mapping[str, Any]) -> Dict[str, Any]:
    g = motor.get("grains") or {}
    n = motor.get("nozzle") or {}
    tc = motor.get("thrustcurve") or {}
    out: Dict[str, Any] = {
        "designation": motor["designation"],
        "family": motor.get("prop_info") or "",
        "case": motor.get("case") or "",
        "nozzle_pn": n.get("part_number") or "",
    }
    dt = _f(n.get("throat_in"))
    de = _f(n.get("exit_in"))
    blank = _f(n.get("blank_throat_in"))
    land = _f(n.get("throat_length_in"))
    out["dt_mm"] = dt * 25.4 if dt else None
    out["case_mm"] = _case_mm(motor)
    out["drill_ratio"] = dt / blank if dt and blank else None
    out["land_over_dt"] = land / dt if dt and land is not None else None
    out["expansion"] = (de / dt) ** 2 if dt and de else None

    count = g.get("count")
    od, core, length = _f(g.get("od_in")), _f(g.get("core_in")), _f(g.get("length_in"))
    at = math.pi * (dt * IN_TO_M) ** 2 / 4.0 if dt else None
    if count and od and core and length and dt:
        ends = motor.get("inhibited_ends") or defaults.get("inhibited_ends", "Neither")
        kn0, kn_mean, kn_max = bates_kn(int(count), od * IN_TO_M, core * IN_TO_M, length * IN_TO_M,
                                        dt * IN_TO_M, ends)
        out.update(kn0=kn0, kn_mean=kn_mean, kn_max=kn_max)
        out["port_throat"] = (core / dt) ** 2
    else:
        out.update(kn0=None, kn_mean=None, kn_max=None, port_throat=None)

    prop_g = _f(tc.get("prop_weight_g"))
    burn = _f(tc.get("burn_time_s"))
    out["prop_kg"] = prop_g / 1000.0 if prop_g else None
    out["burn_time"] = burn
    out["impulse_ns"] = _f(tc.get("tot_impulse_Ns"))
    out["mass_flux"] = (prop_g / 1000.0) / (burn * at) if prop_g and burn and at else None

    try:
        prop = propellant_from_designation(motor["designation"], motor.get("prop_info"))
        tab = prop["tabs"][0]
        cs = cstar(tab)
        out["flame_t"] = float(tab["t"])
        out["cstar"] = cs
        out["propellant"] = prop.get("name", "")
    except (ValueError, KeyError, IndexError):
        cs = None
        out.update(flame_t=None, cstar=None, propellant="")
    out["pc_mean"] = out["mass_flux"] * cs / 1e6 if out["mass_flux"] and cs else None
    return out


def attach_fits(features: Dict[str, Dict[str, Any]], per_motor: Sequence[Mapping[str, Any]]) -> None:
    chem = "cea" if any(str(r.get("chemistry")) == "cea" for r in per_motor) else None
    for row in per_motor:
        if chem and str(row.get("chemistry")) != chem:
            continue
        if str(row.get("scope") or "motor") != "motor":
            continue
        des = str(row.get("designation") or "")
        if des not in features:
            continue
        for key, model, _ in COEFFS:
            if str(row.get("model")) == model:
                features[des][key] = _f(row.get("value"))
                features[des][key + "_status"] = fit_status(row, model)
                features[des][key + "_rmse"] = _f(row.get("mean_rmse"))
    for feat in features.values():
        ke, pc, tb, dt = feat.get("ke"), feat.get("pc_mean"), feat.get("burn_time"), feat.get("dt_mm")
        if ke is not None and pc and tb and dt:
            feat["dd_over_dt"] = 2.0 * ke * pc * 1e6 * tb / (dt / 1000.0)
        else:
            feat["dd_over_dt"] = None
        feat["dd_over_dt_status"] = feat.get("ke_status", "")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

RESPONSES: Tuple[Tuple[str, str], ...] = tuple((k, lbl) for k, _, lbl in COEFFS) + (
    ("dd_over_dt", "implied ΔD/Dt from ke"),
)


def usable(feat: Mapping[str, Any], response: str, feature: str) -> bool:
    y = feat.get(response)
    x = feat.get(feature)
    status = feat.get(response + "_status") or ""
    return (y is not None and y > 0.0 and x is not None and x > 0.0
            and status in ("", "near_lower", "near_upper"))


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 4:
        return float("nan")
    from scipy.stats import spearmanr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(spearmanr(xs, ys).statistic)


def within_family_spearman(rows: Sequence[Mapping[str, Any]], response: str, feature: str) -> Tuple[float, int]:
    """Spearman rho after removing each family's mean log value (families with >= 2 motors)."""
    groups: Dict[str, List[Tuple[float, float]]] = {}
    for r in rows:
        if usable(r, response, feature):
            groups.setdefault(r["family"], []).append((math.log(r[feature]), math.log(r[response])))
    xs: List[float] = []
    ys: List[float] = []
    for pts in groups.values():
        if len(pts) < 2:
            continue
        arr = np.array(pts)
        xs.extend(arr[:, 0] - arr[:, 0].mean())
        ys.extend(arr[:, 1] - arr[:, 1].mean())
    return spearman(xs, ys), len(xs)


def ols(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Coefficients, standard errors and R^2."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    s2 = float(resid @ resid) / dof
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        se = np.full(X.shape[1], np.nan)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan")
    return beta, se, r2


def regressions(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for response, label in RESPONSES:
        base = [r for r in rows if usable(r, response, "dt_mm")]
        if len(base) < 5:
            continue
        y = np.log10([r[response] for r in base])
        ldt = np.log10([r["dt_mm"] for r in base])

        X = np.column_stack([np.ones_like(ldt), ldt])
        b, se, r2 = ols(X, y)
        out.append(dict(response=response, model="log y ~ log Dt", n=len(base), term="log10 Dt",
                        slope=b[1], se=se[1], r2=r2))

        fams = sorted({r["family"] for r in base})
        if len(fams) > 1:
            dummies = np.array([[1.0 if r["family"] == f else 0.0 for f in fams] for r in base])
            X = np.column_stack([ldt, dummies])
            b, se, r2 = ols(X, y)
            out.append(dict(response=response, model="log y ~ log Dt + family", n=len(base),
                            term="log10 Dt", slope=b[0], se=se[0], r2=r2))

        multi = [r for r in base if r.get("pc_mean") and r.get("burn_time")]
        if len(multi) >= 6:
            y2 = np.log10([r[response] for r in multi])
            cols = [np.log10([r[k] for r in multi]) for k in ("dt_mm", "pc_mean", "burn_time")]
            X = np.column_stack([np.ones(len(multi))] + cols)
            b, se, r2 = ols(X, y2)
            for i, term in enumerate(("log10 Dt", "log10 Pc", "log10 t_burn"), start=1):
                out.append(dict(response=response, model="log y ~ log Dt + log Pc + log t_b",
                                n=len(multi), term=term, slope=b[i], se=se[i], r2=r2))
    return out


def correlations(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for response, _ in RESPONSES:
        for feature, _, _ in FEATURES:
            if response == "dd_over_dt" and feature in ("pc_mean", "burn_time", "dt_mm"):
                pass  # still reported; note dd_over_dt is built from these
            pts = [r for r in rows if usable(r, response, feature)]
            rho = spearman([r[feature] for r in pts], [r[response] for r in pts])
            rho_w, n_w = within_family_spearman(rows, response, feature)
            out.append(dict(response=response, feature=feature, n=len(pts), rho=rho,
                            n_within=n_w, rho_within=rho_w))
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def family_colors(families: Sequence[str]) -> Dict[str, Any]:
    import matplotlib

    cmap = matplotlib.colormaps["tab10"]
    return {f: cmap(i % 10) for i, f in enumerate(families)}


def _style(ax) -> None:
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    if ax.get_xscale() == "log":
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="both", linestyle=":", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _floor(values: Sequence[float]) -> float:
    pos = [v for v in values if v and v > 0]
    return (min(pos) if pos else 1e-12) / 10 ** 0.6


def _scatter(ax, rows, response, feature, colors, *, log_x: bool, annotate: bool = False) -> None:
    ys_all = [r.get(response) for r in rows if r.get(response) is not None]
    floor = _floor(ys_all)
    for r in rows:
        x, y = r.get(feature), r.get(response)
        if x is None or y is None:
            continue
        status = r.get(response + "_status") or ""
        col = colors[r["family"]]
        if y <= 0:
            ax.scatter([x], [floor], marker="x", color=col, s=40, lw=1.4, zorder=3)
        elif status in ("lower", "upper"):
            ax.scatter([x], [y], marker="s", facecolor="none", edgecolor=col, s=44, lw=1.4, zorder=3)
        else:
            ax.scatter([x], [y], marker="o", color=col, s=34, edgecolor="white", lw=0.5, zorder=3)
        if annotate:
            ax.annotate(r["designation"], (x, y if y > 0 else floor), fontsize=6.5, alpha=0.75,
                        xytext=(3, 2), textcoords="offset points")
    pts = [r for r in rows if usable(r, response, feature)]
    if len(pts) >= 4:
        xs = np.array([r[feature] for r in pts])
        ys = np.log10([r[response] for r in pts])
        xf = np.log10(xs) if log_x else xs
        slope, icpt = np.polyfit(xf, ys, 1)
        grid = np.linspace(xf.min(), xf.max(), 50)
        ax.plot(10 ** grid if log_x else grid, 10 ** (icpt + slope * grid), color="0.2", lw=1.1, ls="--")
        rho = spearman(xs, ys)
        rho_w, n_w = within_family_spearman(rows, response, feature)
        kind = "slope" if log_x else "dlog/dx"
        ax.text(0.03, 0.97, f"ρ={rho:+.2f} (n={len(pts)})\nρ_fam={rho_w:+.2f}\n{kind}={slope:+.2g}",
                transform=ax.transAxes, va="top", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", alpha=0.85))
    ax.set_yscale("log")
    if log_x:
        ax.set_xscale("log")
    _style(ax)


def _legend_handles(colors):
    from matplotlib.lines import Line2D

    hs = [Line2D([0], [0], marker="o", color="none", markerfacecolor=c, markeredgecolor="white",
                 markersize=7, label=f) for f, c in colors.items()]
    hs += [
        Line2D([0], [0], marker="s", color="none", markerfacecolor="none", markeredgecolor="0.3",
               markersize=7, label="pinned to bound"),
        Line2D([0], [0], marker="x", color="0.3", ls="none", markersize=7, label="zero (no erosion)"),
        Line2D([0], [0], color="0.2", ls="--", lw=1.1, label="log-log trend"),
    ]
    return hs


def fig_grid(plt, path, rows, response, ylabel, colors, *, dpi) -> None:
    ncol = 4
    nrow = math.ceil(len(FEATURES) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.5 * nrow))
    axes = axes.ravel()
    for ax, (feature, label, log_x) in zip(axes, FEATURES):
        _scatter(ax, rows, response, feature, colors, log_x=log_x)
        ax.set_xlabel(label, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
    for ax in axes[len(FEATURES):]:
        ax.axis("off")
    axes[len(FEATURES)].legend(handles=_legend_handles(colors), loc="center", fontsize=8, frameon=False)
    fig.suptitle(f"Per-motor fitted {ylabel} vs motor parameters  "
                 "(ρ = Spearman pooled, ρ_fam = within propellant family)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def fig_heatmap(plt, path, corr, *, dpi) -> None:
    resp = [k for k, _ in RESPONSES]
    resp_lbl = [lbl for _, lbl in RESPONSES]
    feats = [k for k, _, _ in FEATURES]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2), sharey=True)
    for ax, key, title in ((axes[0], "rho", "Pooled Spearman ρ"),
                           (axes[1], "rho_within", "Within-family Spearman ρ")):
        M = np.full((len(resp), len(feats)), np.nan)
        for c in corr:
            M[resp.index(c["response"]), feats.index(c["feature"])] = c[key]
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if math.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=7.5,
                            color="white" if abs(M[i, j]) > 0.6 else "black")
        ax.set_xticks(range(len(feats)))
        ax.set_xticklabels([FEATURE_LABEL[f] for f in feats], rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(len(resp)))
        ax.set_yticklabels(resp_lbl, fontsize=9)
        ax.set_title(title)
    fig.colorbar(im, ax=axes, shrink=0.8, label="ρ")
    fig.text(0.01, -0.22, "Zero and bound-pinned fits excluded. ΔD/Dt is built from ke, Pc, t_burn and Dt, "
             "so its ρ against those features is partly by construction.", fontsize=8, color="0.35")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _family_lines(ax, rows, response, feature, colors) -> None:
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for r in rows:
        if usable(r, response, feature):
            groups.setdefault(r["family"], []).append(r)
    for fam, pts in groups.items():
        xs = np.array([p[feature] for p in pts])
        if len(pts) < 3 or xs.max() / xs.min() < 1.15:
            continue
        lx, ly = np.log10(xs), np.log10([p[response] for p in pts])
        s, c = np.polyfit(lx, ly, 1)
        g = np.linspace(lx.min(), lx.max(), 20)
        ax.plot(10 ** g, 10 ** (c + s * g), color=colors[fam], lw=1.3, alpha=0.9)


def fig_detail(plt, path, rows, colors, *, dpi) -> None:
    import matplotlib

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2))
    _scatter(axes[0], rows, "ke", "dt_mm", colors, log_x=True, annotate=True)
    _family_lines(axes[0], rows, "ke", "dt_mm", colors)
    axes[0].set_xlabel("Throat diameter Dt [mm]")
    axes[0].set_ylabel("ke  [m/(s·Pa)]")
    axes[0].set_title("Fitted ke vs Dt (solid = per-family log-log fit)")

    _scatter(axes[1], rows, "dd_over_dt", "dt_mm", colors, log_x=True, annotate=True)
    _family_lines(axes[1], rows, "dd_over_dt", "dt_mm", colors)
    axes[1].set_xlabel("Throat diameter Dt [mm]")
    axes[1].set_ylabel("Implied throat growth ΔD/Dt over the burn")
    axes[1].set_title("ke on a dimensionless scale: 2·ke·Pc·t_b / Dt")

    ax = axes[2]
    pts = [r for r in rows if usable(r, "ke", "pc_mean")]
    dts = [r["dt_mm"] for r in pts]
    norm = matplotlib.colors.LogNorm(vmin=min(dts), vmax=max(dts))
    sc = ax.scatter([r["pc_mean"] for r in pts], [r["ke"] for r in pts], c=dts, cmap="viridis",
                    norm=norm, s=46, edgecolor="0.2", lw=0.4, zorder=3)
    for r in pts:
        ax.annotate(r["designation"], (r["pc_mean"], r["ke"]), fontsize=6.5, alpha=0.75,
                    xytext=(3, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    _style(ax)
    fig.colorbar(sc, ax=ax, label="Dt [mm]")
    ax.set_xlabel("Mean Pc from mass flow [MPa]")
    ax.set_ylabel("ke  [m/(s·Pa)]")
    ax.set_title("ke vs mean chamber pressure, coloured by Dt")

    axes[0].legend(handles=_legend_handles(colors), fontsize=7, loc="lower right", ncol=2, framealpha=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if not math.isfinite(v):
            return ""
        return f"{v:.6g}"
    return str(v)


def write_csv(path: str, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        for r in rows:
            w.writerow([_fmt(r.get(c)) for c in columns])


def write_markdown(path: str, corr, regs, results_dir: str, n_motors: int) -> None:
    resp_lbl = dict(RESPONSES)
    lines = [
        "# Erosion coefficient trends vs motor parameters",
        "",
        f"Source fits: `{results_dir}` (per-motor, {n_motors} motors). "
        "Zero and bound-pinned fits are excluded from every statistic below.",
        "",
        "`ρ` is Spearman across all motors. `ρ_fam` removes each propellant family's mean "
        "(log scale) first, so it measures the trend inside a family rather than "
        "differences between propellants. Families with one usable motor drop out of `ρ_fam`.",
        "",
        "## Log-log regressions",
        "",
        "Slope `b` in `log10(y) = b·log10(x) + ...`. With `+ family` each family gets its own "
        "intercept and only the Dt slope is shared.",
        "",
        "| response | model | term | slope | ±SE | n | R² |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in regs:
        lines.append(f"| {resp_lbl[r['response']]} | {r['model']} | {r['term']} | {r['slope']:+.3f} | "
                     f"{r['se']:.3f} | {r['n']} | {r['r2']:.2f} |")
    lines += ["", "## Spearman correlations", ""]
    feats = [k for k, _, _ in FEATURES]
    lines.append("| response | " + " | ".join(FEATURE_LABEL[f] for f in feats) + " |")
    lines.append("| --- " * (len(feats) + 1) + "|")
    for response, label in RESPONSES:
        cells = []
        for f in feats:
            c = next(c for c in corr if c["response"] == response and c["feature"] == f)
            a = "" if not math.isfinite(c["rho"]) else f"{c['rho']:+.2f}"
            b = "" if not math.isfinite(c["rho_within"]) else f"{c['rho_within']:+.2f}"
            cells.append(f"{a} / {b}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "Cells are `ρ / ρ_fam`.", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results", default=os.path.join(_HERE, "results", "cea_by_family"),
                   help="directory holding per_motor.csv (default: erosion_fit/results/cea_by_family)")
    p.add_argument("--catalog", default=os.path.join(_HERE, "motors.yaml"))
    p.add_argument("--out", default=None, help="output directory (default: <results>/trends)")
    p.add_argument("--dpi", type=int, default=160)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    per_motor = read_csv_rows(os.path.join(args.results, "per_motor.csv"))
    if not per_motor:
        print(f"No per_motor.csv in {args.results}", file=sys.stderr)
        return 1
    out_dir = args.out or os.path.join(args.results, "trends")
    os.makedirs(out_dir, exist_ok=True)

    catalog = load_catalog(args.catalog)
    defaults = catalog.get("defaults") or {}
    fitted = {str(r.get("designation")) for r in per_motor if r.get("designation")}
    features = {m["designation"]: motor_features(m, defaults)
                for m in catalog.get("motors") or [] if m["designation"] in fitted}
    missing = sorted(fitted - set(features))
    if missing:
        print(f"WARNING: no motors.yaml entry for {', '.join(missing)}", flush=True)
    attach_fits(features, per_motor)
    rows = sorted(features.values(), key=lambda r: (r["family"], r.get("dt_mm") or 0))

    columns = ["designation", "family", "propellant", "case", "nozzle_pn"]
    columns += [k for k, _, _ in FEATURES] + ["kn_max", "impulse_ns", "cstar"]
    for key, _, _ in COEFFS:
        columns += [key, key + "_status", key + "_rmse"]
    columns += ["dd_over_dt"]
    write_csv(os.path.join(out_dir, "motor_features.csv"), rows, columns)

    corr = correlations(rows)
    regs = regressions(rows)
    write_csv(os.path.join(out_dir, "trend_correlations.csv"), corr,
              ["response", "feature", "n", "rho", "n_within", "rho_within"])
    write_csv(os.path.join(out_dir, "trend_regressions.csv"), regs,
              ["response", "model", "term", "slope", "se", "n", "r2"])
    write_markdown(os.path.join(out_dir, "trends.md"), corr, regs, args.results, len(rows))

    plt = load_pyplot()
    written = ["motor_features.csv", "trend_correlations.csv", "trend_regressions.csv", "trends.md"]
    if plt is not None:
        families = sorted({r["family"] for r in rows})
        colors = family_colors(families)
        fig_grid(plt, os.path.join(out_dir, "fig_t1_ke_vs_features.png"), rows, "ke",
                 "ke  [m/(s·Pa)]", colors, dpi=args.dpi)
        written.append("fig_t1_ke_vs_features.png")
        for key, model, label in COEFFS[1:]:
            name = f"fig_t2_S_{model}_vs_features.png"
            fig_grid(plt, os.path.join(out_dir, name), rows, key, label, colors, dpi=args.dpi)
            written.append(name)
        fig_heatmap(plt, os.path.join(out_dir, "fig_t3_correlation_heatmap.png"), corr, dpi=args.dpi)
        fig_detail(plt, os.path.join(out_dir, "fig_t4_throat_diameter_detail.png"), rows, colors, dpi=args.dpi)
        written += ["fig_t3_correlation_heatmap.png", "fig_t4_throat_diameter_detail.png"]

    print(f"Wrote {len(written)} files to {out_dir}:")
    for name in written:
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
