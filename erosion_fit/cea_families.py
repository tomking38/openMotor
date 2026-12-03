"""Propellant-family NASA CEA mapping and S-vs-ke spread statistics.

``S`` and ``ke`` are the free parameters ``fit_erosion_global.py`` already fits:

* ``ke`` — ``constantScale`` ``erosion_coeff`` [m/(s*Pa)], so radial recession is
  ``ke * P_c``.
* ``S`` — dimensionless ``erosion_scale`` on ``bartz``, ``geisler``, and the Evans
  models.

Spread is computed on those fitted numbers (sample standard deviation, ddof=1)
so a chemistry-aware scale can be compared with the legacy coefficient on a
scale-free basis (CV, geometric standard deviation, and max/min). GSD is
``exp(std(ln(x)))`` on the positive values, which is not pulled around by a
single linear outlier. The same statistics are also reported with bound-pinned
fits removed. This module does not run simulations.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from motorlib.cea import DEFAULT_T0, PRESETS

# Default empirical models for the family CEA study. ``ke`` is always the
# constantScale coefficient and is not part of this list.
DEFAULT_MODELS: Tuple[str, ...] = ("bartz", "evansNonmetal", "geisler")
DEFAULT_MODEL_TEXT = ",".join(DEFAULT_MODELS)
DEFAULT_WEIGHTS = "rmse=1,impulse=0.5,burn_time=0.5,peak=0.25"
DEFAULT_OUTPUT_DIR = "erosion_fit/results/cea_by_family"

# Names match erosion_fit.global_fit.param_name.
PARAM_FOR_QUANTITY = {
    "S": "erosion_scale",
    "ke": "erosion_coeff",
}

SPREAD_FIELDS = (
    "chemistry",
    "model",
    "quantity",
    "param",
    "scope",
    "n",
    "median",
    "mean",
    "std",
    "iqr",
    "cv",
    "gsd",
    "min",
    "max",
    "ratio_max_min",
    "n_ex_bound",
    "median_ex_bound",
    "cv_ex_bound",
    "gsd_ex_bound",
    "ratio_ex_bound",
)

_STAT_KEYS = (
    "n",
    "median",
    "mean",
    "std",
    "iqr",
    "cv",
    "gsd",
    "min",
    "max",
    "ratio_max_min",
)

# Absolute tolerance of the log10 bracket, in decades (~0.023% relative).
LOG10_XATOL = 1e-4
# Near-bound band: within 10% of the bound in linear space, or within 0.05
# decades. Exact hits are classified separately by ``bound_hit``.
NEAR_BOUND_FRACTION = 0.10
NEAR_BOUND_DECADES = 0.05


@dataclass(frozen=True)
class FamilyCeaMapping:
    """How one motors.yaml ``prop_info`` family is sent to NASA CEA."""

    family: str
    preset_id: Optional[str]
    clean: bool
    kind: str  # "preset", "fallback", or "manual"
    note: str

    @property
    def uses_cea(self) -> bool:
        return self.preset_id is not None


def _preset(preset_id: str, note: str) -> Tuple[str, str]:
    return preset_id, note


# Dedicated AeroTech SDS surrogates in motorlib.cea._AT_FAMILIES.
# Keys are normalize_family() forms of motors.yaml prop_info.
_CLEAN: Dict[str, Tuple[str, str]] = {
    "blue thunder": _preset(
        "at-blue-thunder",
        "AeroTech SDS surrogate preset at-blue-thunder (AP/HTPB/Fe2O3).",
    ),
    "white lightning": _preset(
        "at-white-lightning",
        "AeroTech SDS surrogate preset at-white-lightning (AP/HTPB/Al/Mg).",
    ),
    "mojave green": _preset(
        "at-mojave-green",
        "AeroTech SDS surrogate preset at-mojave-green.",
    ),
    "redline": _preset(
        "at-redline",
        "AeroTech SDS surrogate preset at-redline.",
    ),
    "propellant x": _preset(
        "at-propellant-x",
        "AeroTech SDS surrogate preset at-propellant-x.",
    ),
    "warp 9": _preset(
        "at-warp-9",
        "AeroTech SDS surrogate preset at-warp-9.",
    ),
    "super thunder": _preset(
        "at-super-thunder",
        "AeroTech SDS surrogate preset at-super-thunder.",
    ),
    "new blue thunder": _preset(
        "at-new-blue-thunder",
        "AeroTech SDS surrogate preset at-new-blue-thunder.",
    ),
    "dark matter": _preset(
        "at-dark-matter",
        "AeroTech SDS surrogate preset at-dark-matter.",
    ),
}

# Not a dedicated preset. preset_id None keeps the legacy manual thermochemistry.
# A preset_id here is an explicit, warned fallback onto another family's card.
_FALLBACK: Dict[str, Tuple[Optional[str], str]] = {
    "super white lightning": (
        "at-white-lightning",
        "No separate CEA card. Super/Slow White Lightning is a burn-rate variant; "
        "CEA uses the White Lightning surrogate. Burn-rate a and n stay on the legacy tab.",
    ),
    "slow white lightning": (
        "at-white-lightning",
        "No separate CEA card. Slow White Lightning uses the White Lightning surrogate. "
        "Burn-rate a and n stay on the legacy tab.",
    ),
    "slower white lightning": (
        "at-white-lightning",
        "No separate CEA card. Slower White Lightning uses the White Lightning surrogate. "
        "Burn-rate a and n stay on the legacy tab.",
    ),
    "metalstorm dm": (
        "at-dark-matter",
        "No separate CEA card. Catalog propellant override treats Metalstorm DM as the "
        "Dark Matter family, so CEA uses the Dark Matter surrogate.",
    ),
    "white lightning/warp 9": (
        None,
        "Dual-propellant load (White Lightning and Warp 9). No single CEA formulation; "
        "legacy manual thermochemistry is used.",
    ),
    "black max": (
        None,
        "No AeroTech CEA surrogate for Black Max. Legacy manual thermochemistry is used.",
    ),
    "blackjack": (
        None,
        "No AeroTech CEA surrogate for Black Jack. Legacy manual thermochemistry is used.",
    ),
    "metalstorm": (
        None,
        "No AeroTech CEA surrogate for Metalstorm (Dark Matter is a different formula). "
        "Legacy manual thermochemistry is used.",
    ),
    "classic": (
        None,
        "No AeroTech CEA surrogate for Classic. Legacy manual thermochemistry is used.",
    ),
}


def normalize_family(name: Optional[str]) -> str:
    """Case-fold a motors.yaml ``prop_info`` (or an RCS library name) to a map key."""
    text = " ".join(str(name or "").strip().lower().replace("_", " ").replace("-", " ").split())
    if text.startswith("rcs "):
        text = text[4:].strip()
    text = text.replace(" / ", "/")
    aliases = {
        "warp9": "warp 9",
        "warp nine": "warp 9",
        "black jack": "blackjack",
        "propellantx": "propellant x",
    }
    return aliases.get(text, text)


def mapping_for_family(prop_info: Optional[str]) -> FamilyCeaMapping:
    """Return the CEA mapping for a catalog propellant family.

    Unknown families do not invent a formulation. They stay on the legacy
    manual propellant tabs and are marked ``manual`` so the run can warn.
    """
    key = normalize_family(prop_info)
    label = key or "unknown"
    if key in _CLEAN:
        preset_id, note = _CLEAN[key]
        return FamilyCeaMapping(label, preset_id, True, "preset", note)
    if key in _FALLBACK:
        preset_id, note = _FALLBACK[key]
        kind = "fallback" if preset_id else "manual"
        return FamilyCeaMapping(label, preset_id, False, kind, note)
    shown = prop_info if prop_info else label
    return FamilyCeaMapping(
        label,
        None,
        False,
        "manual",
        f"No CEA preset for propellant family {shown!r}. Legacy manual thermochemistry is used.",
    )


def preset_record(preset_id: str) -> Dict[str, Any]:
    for preset in PRESETS:
        if preset["id"] == preset_id:
            return preset
    raise KeyError(f"CEA preset {preset_id!r} is not in motorlib.cea.PRESETS")


def cea_recipe(preset_id: str) -> Dict[str, Any]:
    """Propellant ``cea`` block for one preset.

    Burn rate (``a``, ``n``) and density stay on the legacy propellant tabs.
    CEA replaces gamma, temperature, molar mass, c*, and the erosion species.
    ``cstarEfficiency`` 1 and shifting equilibrium match the propellant editor defaults.
    """
    preset = preset_record(preset_id)
    return {
        "useCea": True,
        "equilibrium": "shifting",
        "initialTemperature": DEFAULT_T0,
        "cstarEfficiency": 1.0,
        "ingredients": [dict(item) for item in preset["ingredients"]],
        "presetId": preset_id,
    }


def apply_family_cea(prop: Mapping[str, Any], prop_info: Optional[str]) -> Tuple[Dict[str, Any], FamilyCeaMapping]:
    """Copy ``prop`` and attach the family CEA recipe when one exists.

    The input mapping is not modified. Tabs and density are preserved so the
    thrust fit still uses the library burn rate.
    """
    mapping = mapping_for_family(prop_info)
    out = dict(prop)
    if "tabs" in out:
        out["tabs"] = [dict(tab) for tab in out["tabs"]]
    out.pop("cea", None)
    if mapping.preset_id:
        out["cea"] = cea_recipe(mapping.preset_id)
    return out, mapping


def validate_preset_ids() -> List[str]:
    """Return preset ids referenced by the maps that are missing from ``PRESETS``."""
    ids = {preset["id"] for preset in PRESETS}
    missing = []
    referenced = [preset_id for preset_id, _note in _CLEAN.values()]
    referenced.extend(preset_id for preset_id, _note in _FALLBACK.values() if preset_id)
    for preset_id in referenced:
        if preset_id not in ids and preset_id not in missing:
            missing.append(preset_id)
    return missing


def filter_motors(
    motors: Sequence[Mapping[str, Any]],
    families: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
) -> List[Mapping[str, Any]]:
    """Apply ``--families`` then ``--limit``, preserving catalog order."""
    selected = list(motors)
    if families:
        wanted = {normalize_family(name) for name in families if str(name).strip()}
        selected = [motor for motor in selected if normalize_family(motor.get("prop_info")) in wanted]
    if limit is not None:
        if limit < 0:
            raise ValueError("--limit must be >= 0")
        selected = selected[: int(limit)]
    return selected


def parse_family_list(text: Optional[str]) -> Optional[List[str]]:
    if text is None or not str(text).strip():
        return None
    names = [part.strip() for part in str(text).split(",") if part.strip()]
    if not names:
        raise ValueError("--families did not contain a family name")
    return names


def resolve_models(text: str, known: Sequence[str]) -> List[str]:
    """Parse ``--models`` (comma list, or ``all``)."""
    raw = [part.strip() for part in (text or "").split(",") if part.strip()]
    if not raw:
        raise ValueError("No erosion models given")
    if any(part.lower() == "all" for part in raw):
        if len(raw) != 1:
            raise ValueError("Use --models all by itself, not mixed with model names")
        return list(known)
    unknown = [part for part in raw if part not in known]
    if unknown:
        known_text = ", ".join(known)
        raise ValueError(
            "Unknown erosion model(s): {}. Choose from: {} or all".format(", ".join(unknown), known_text)
        )
    ordered: List[str] = []
    for part in raw:
        if part not in ordered:
            ordered.append(part)
    return ordered


def resolve_chemistries(no_cea: bool, compare_baseline: bool) -> List[str]:
    """Return the chemistry modes to fit, in run order."""
    if no_cea and compare_baseline:
        raise ValueError("Use either --no-cea or --compare-baseline, not both")
    if compare_baseline:
        return ["cea", "legacy"]
    if no_cea:
        return ["legacy"]
    return ["cea"]


def resolve_jobs(jobs: int, cpu_count: Optional[int] = None) -> int:
    """Worker count. ``0`` means one process per CPU (at least 1)."""
    if jobs < 0:
        raise ValueError("--jobs must be >= 0")
    if jobs == 0:
        cpus = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
        return max(1, int(cpus))
    return int(jobs)


def parse_weights(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Weight {part!r} must look like rmse=1")
        key, value = part.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Weight {part!r} is missing a name")
        out[key] = float(value)
    if not out:
        raise ValueError("At least one objective weight is required")
    return out


def parse_bounds(text: Optional[str], flag: str = "--bounds") -> Optional[Tuple[float, float]]:
    if text is None or not str(text).strip():
        return None
    parts = [part.strip() for part in str(text).split(",")]
    if len(parts) != 2:
        raise ValueError(f"{flag} must be lo,hi")
    lo, hi = float(parts[0]), float(parts[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(f"{flag} requires finite lo < hi")
    return lo, hi


def bound_hit(value: float, bounds: Tuple[float, float], *, search: str = "linear") -> str:
    """Return ``lower``, ``upper``, or ``''`` when a fit sits on a bound.

    ``search="linear"`` (the default) keeps the historical absolute tolerance
    ``max(hi * 1e-3, 1e-14)``. Redline ``ke`` imports are judged with that
    rule, so a value the old bracket could not tell from ``5e-8`` is still
    rejected. ``search="log10"`` uses 1e-4 decades. A positive lower bound
    does not treat the explicit ``0`` candidate as a pin.
    """
    lo, hi = float(bounds[0]), float(bounds[1])
    if not math.isfinite(value) or not (lo < hi):
        return ""
    if search == "log10":
        return _bound_hit_log10(value, lo, hi)
    tolerance = max(abs(hi) * 1e-3, 1e-14)
    if value <= lo + tolerance:
        return "lower"
    if value >= hi - tolerance:
        return "upper"
    return ""


def _within_decades(value: float, bound: float, decades: float) -> bool:
    if value <= 0.0 or bound <= 0.0:
        return False
    return abs(math.log10(value) - math.log10(bound)) <= decades + 1e-15


def _bound_hit_log10(value: float, lo: float, hi: float) -> str:
    if value <= 0.0:
        # ``0`` is the discrete no-erosion candidate, not a pin on a positive floor.
        if lo <= 0.0:
            return "lower"
        return ""
    if lo > 0.0 and _within_decades(value, lo, LOG10_XATOL):
        return "lower"
    if hi > 0.0 and _within_decades(value, hi, LOG10_XATOL):
        return "upper"
    return ""


def bound_proximity(value: float, bounds: Tuple[float, float], *, search: str = "log10") -> str:
    """Return ``lower``, ``upper``, ``near_lower``, ``near_upper``, or ``''``.

    Exact hits use ``bound_hit``. A near hit is within 10% of a positive bound
    in linear space or within 0.05 decades, whichever band is wider.
    """
    exact = bound_hit(value, bounds, search=search)
    if exact:
        return exact
    lo, hi = float(bounds[0]), float(bounds[1])
    if not math.isfinite(value) or value <= 0.0 or not (lo < hi):
        return ""
    near_lo = lo > 0.0 and (
        value <= lo * (1.0 + NEAR_BOUND_FRACTION) or _within_decades(value, lo, NEAR_BOUND_DECADES)
    )
    near_hi = hi > 0.0 and (
        value >= hi * (1.0 - NEAR_BOUND_FRACTION) or _within_decades(value, hi, NEAR_BOUND_DECADES)
    )
    if near_lo and near_hi:
        d_lo = abs(math.log10(value) - math.log10(lo))
        d_hi = abs(math.log10(value) - math.log10(hi))
        return "near_lower" if d_lo <= d_hi else "near_upper"
    if near_lo:
        return "near_lower"
    if near_hi:
        return "near_upper"
    return ""


def quantity_for_model(model: str) -> str:
    """Free-parameter name used by ``fit_erosion_global.py`` for ``model``."""
    if model == "constantScale":
        return "ke"
    return "S"


def _clean_values(values: Iterable[Any]) -> np.ndarray:
    cleaned = []
    for value in values:
        if value is None:
            continue
        number = float(value)
        if math.isfinite(number):
            cleaned.append(number)
    return np.asarray(cleaned, dtype=float)


def _gsd(arr: np.ndarray) -> float:
    """Geometric standard deviation ``exp(std(ln x))`` on positive values.

    Non-positive numbers have no logarithm, so they are left out of the GSD.
    One positive value has GSD 1 (no geometric spread), matching a linear
    sample standard deviation of 0.
    """
    positive = arr[np.isfinite(arr) & (arr > 0.0)]
    n = int(positive.size)
    if n == 0:
        return float("nan")
    if n == 1:
        return 1.0
    return float(np.exp(np.std(np.log(positive), ddof=1)))


def spread_stats(values: Iterable[Any]) -> Dict[str, float]:
    """Descriptive spread of one fitted parameter.

    ``std`` is the sample standard deviation (ddof=1). With a single value,
    std and CV are 0. ``cv`` is std/mean. ``iqr`` is the 75th minus the 25th
    percentile. ``ratio_max_min`` is max/min (inf when min is 0 and max is not).
    ``gsd`` is ``exp(std(ln x))`` over the positive values.
    """
    arr = _clean_values(values)
    n = int(arr.size)
    empty = {key: float("nan") for key in _STAT_KEYS}
    empty["n"] = 0
    if n == 0:
        return empty
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    q25, median, q75 = (float(x) for x in np.percentile(arr, [25, 50, 75]))
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if mean == 0.0:
        cv = 0.0 if std == 0.0 else float("inf")
    else:
        cv = std / mean
    if vmin == 0.0:
        ratio = float("inf") if vmax > 0.0 else float("nan")
    else:
        ratio = vmax / vmin
    return {
        "n": n,
        "median": median,
        "mean": mean,
        "std": std,
        "iqr": q75 - q25,
        "cv": cv,
        "gsd": _gsd(arr),
        "min": vmin,
        "max": vmax,
        "ratio_max_min": ratio,
    }


def _unpinned_values(values: Iterable[Any], pinned: Optional[Sequence[Any]]) -> List[float]:
    """Drop values flagged as bound-pinned. ``pinned`` lines up with ``values``."""
    if pinned is None:
        cleaned = _clean_values(values)
        return [float(item) for item in cleaned]
    flags = list(pinned)
    kept: List[float] = []
    for index, value in enumerate(values):
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(number):
            continue
        if index < len(flags) and bool(flags[index]):
            continue
        kept.append(number)
    return kept


def spread_row(
    *,
    chemistry: str,
    model: str,
    quantity: str,
    scope: str,
    values: Iterable[Any],
    pinned: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    stats = spread_stats(values)
    # ``pinned is None`` means nothing was censored, so the ex-bound columns
    # match the overall sample. An explicit mask drops exact bound hits.
    extra = stats if pinned is None else spread_stats(_unpinned_values(values, pinned))
    row: Dict[str, Any] = {
        "chemistry": chemistry,
        "model": model,
        "quantity": quantity,
        "param": PARAM_FOR_QUANTITY[quantity],
        "scope": scope,
    }
    row.update(stats)
    row["n_ex_bound"] = extra["n"]
    row["median_ex_bound"] = extra["median"]
    row["cv_ex_bound"] = extra["cv"]
    row["gsd_ex_bound"] = extra["gsd"]
    row["ratio_ex_bound"] = extra["ratio_max_min"]
    return row


def build_spread_rows(
    *,
    chemistry: str,
    model: str,
    s_by_family: Sequence[float],
    s_by_motor: Sequence[float],
    ke_by_family: Sequence[float],
    ke_by_motor: Sequence[float],
    include_s: bool = True,
    s_family_pinned: Optional[Sequence[Any]] = None,
    s_motor_pinned: Optional[Sequence[Any]] = None,
    ke_family_pinned: Optional[Sequence[Any]] = None,
    ke_motor_pinned: Optional[Sequence[Any]] = None,
) -> List[Dict[str, Any]]:
    """One model's S-vs-ke spread, family scope then motor scope.

    Optional ``*_pinned`` sequences are parallel to the value lists. ``True``
    marks a fit that landed on a search bound so the ``ex_bound`` columns can
    ignore it.
    """
    rows: List[Dict[str, Any]] = []
    if include_s:
        rows.append(
            spread_row(
                chemistry=chemistry,
                model=model,
                quantity="S",
                scope="family",
                values=s_by_family,
                pinned=s_family_pinned,
            )
        )
        rows.append(
            spread_row(
                chemistry=chemistry,
                model=model,
                quantity="S",
                scope="motor",
                values=s_by_motor,
                pinned=s_motor_pinned,
            )
        )
    rows.append(
        spread_row(
            chemistry=chemistry,
            model=model,
            quantity="ke",
            scope="family",
            values=ke_by_family,
            pinned=ke_family_pinned,
        )
    )
    rows.append(
        spread_row(
            chemistry=chemistry,
            model=model,
            quantity="ke",
            scope="motor",
            values=ke_by_motor,
            pinned=ke_motor_pinned,
        )
    )
    return rows


def paired_comparisons(spread_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Pair S and ke rows that share chemistry, model, and scope."""
    grouped: Dict[Tuple[str, str, str], Dict[str, Mapping[str, Any]]] = {}
    order: List[Tuple[str, str, str]] = []
    for row in spread_rows:
        key = (str(row["chemistry"]), str(row["model"]), str(row["scope"]))
        slot = grouped.setdefault(key, {})
        if key not in order:
            order.append(key)
        slot[str(row["quantity"])] = row
    out = []
    for key in order:
        pair = grouped[key]
        if "S" not in pair or "ke" not in pair:
            continue
        s_row = pair["S"]
        ke_row = pair["ke"]
        cv_s = float(s_row["cv"])
        cv_ke = float(ke_row["cv"])
        if math.isfinite(cv_s) and math.isfinite(cv_ke) and cv_ke != 0.0:
            cv_ratio = cv_s / cv_ke
        else:
            cv_ratio = float("nan")

        def _num(row: Mapping[str, Any], name: str) -> float:
            try:
                return float(row.get(name, float("nan")))
            except (TypeError, ValueError):
                return float("nan")

        out.append(
            {
                "chemistry": key[0],
                "model": key[1],
                "scope": key[2],
                "n_s": s_row["n"],
                "n_ke": ke_row["n"],
                "cv_s": cv_s,
                "cv_ke": cv_ke,
                "cv_s_over_cv_ke": cv_ratio,
                "gsd_s": _num(s_row, "gsd"),
                "gsd_ke": _num(ke_row, "gsd"),
                "iqr_s": s_row["iqr"],
                "iqr_ke": ke_row["iqr"],
                "ratio_s": s_row["ratio_max_min"],
                "ratio_ke": ke_row["ratio_max_min"],
                "n_s_ex_bound": _num(s_row, "n_ex_bound"),
                "n_ke_ex_bound": _num(ke_row, "n_ex_bound"),
                "cv_s_ex_bound": _num(s_row, "cv_ex_bound"),
                "cv_ke_ex_bound": _num(ke_row, "cv_ex_bound"),
                "gsd_s_ex_bound": _num(s_row, "gsd_ex_bound"),
                "gsd_ke_ex_bound": _num(ke_row, "gsd_ex_bound"),
                "ratio_s_ex_bound": _num(s_row, "ratio_ex_bound"),
                "ratio_ke_ex_bound": _num(ke_row, "ratio_ex_bound"),
            }
        )
    return out


def _format_number(value: Any, kind: str) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if kind == "n":
        if not math.isfinite(number):
            return ""
        return str(int(number))
    if not math.isfinite(number):
        if math.isnan(number):
            return "nan"
        return "inf" if number > 0 else "-inf"
    if kind == "sci":
        return f"{number:.4e}"
    if kind == "cv":
        return f"{number:.4f}"
    return f"{number:.6g}"


def _cell_kind(quantity: str, column: str) -> str:
    if column == "n" or column.startswith("n_"):
        return "n"
    if column in ("cv", "gsd", "ratio_max_min", "cv_ex_bound", "gsd_ex_bound", "ratio_ex_bound"):
        return "cv"
    if quantity == "ke":
        return "sci"
    return "g"


def format_spread_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Aligned terminal table of spread rows."""
    headers = [
        ("chemistry", "chemistry"),
        ("model", "model"),
        ("quantity", "quantity"),
        ("scope", "scope"),
        ("n", "N"),
        ("median", "median"),
        ("mean", "mean"),
        ("std", "std"),
        ("iqr", "IQR"),
        ("cv", "CV"),
        ("gsd", "GSD"),
        ("min", "min"),
        ("max", "max"),
        ("ratio_max_min", "max/min"),
        ("n_ex_bound", "N ex"),
        ("cv_ex_bound", "CV ex"),
        ("gsd_ex_bound", "GSD ex"),
        ("ratio_ex_bound", "max/min ex"),
    ]
    rendered: List[List[str]] = []
    for row in rows:
        cells = []
        for key, _title in headers:
            if key in ("chemistry", "model", "quantity", "scope"):
                cells.append(str(row.get(key, "")))
            else:
                cells.append(_format_number(row.get(key), _cell_kind(str(row.get("quantity")), key)))
        rendered.append(cells)
    titles = [title for _key, title in headers]
    widths = [len(title) for title in titles]
    for cells in rendered:
        for i, cell in enumerate(cells):
            widths[i] = max(widths[i], len(cell))
    def line(cells: Sequence[str]) -> str:
        return "  ".join(cell.rjust(widths[i]) if i >= 4 else cell.ljust(widths[i]) for i, cell in enumerate(cells))

    body = [line(titles), line(["-" * width for width in widths])]
    body.extend(line(cells) for cells in rendered)
    return "\n".join(body)


def format_comparison_lines(comparisons: Sequence[Mapping[str, Any]]) -> List[str]:
    lines = []
    for row in comparisons:
        ratio = _format_number(row["cv_s_over_cv_ke"], "cv")
        lines.append(
            "{chemistry} {model} {scope}: CV(S)={cv_s}  CV(ke)={cv_ke}  "
            "CV(S)/CV(ke)={ratio}  GSD(S)={gsd_s}  GSD(ke)={gsd_ke}  "
            "max/min(S)={rs}  max/min(ke)={rk}  "
            "ex-bound CV(S)={cv_sx}  GSD(S)={gsd_sx}  max/min(S)={rsx}".format(
                chemistry=row["chemistry"],
                model=row["model"],
                scope=row["scope"],
                cv_s=_format_number(row["cv_s"], "cv"),
                cv_ke=_format_number(row["cv_ke"], "cv"),
                ratio=ratio,
                gsd_s=_format_number(row.get("gsd_s"), "cv"),
                gsd_ke=_format_number(row.get("gsd_ke"), "cv"),
                rs=_format_number(row["ratio_s"], "cv"),
                rk=_format_number(row["ratio_ke"], "cv"),
                cv_sx=_format_number(row.get("cv_s_ex_bound"), "cv"),
                gsd_sx=_format_number(row.get("gsd_s_ex_bound"), "cv"),
                rsx=_format_number(row.get("ratio_s_ex_bound"), "cv"),
            )
        )
    return lines


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    def esc(cell: str) -> str:
        return cell.replace("|", "\\|")

    head = "| " + " | ".join(esc(h) for h in headers) + " |"
    rule = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(esc(c) for c in row) + " |" for row in rows]
    return "\n".join([head, rule, *body])


def _fit_where(row: Mapping[str, Any]) -> str:
    """Motor designation, or the family name for a shared fit."""
    if str(row.get("scope") or "") == "motor" and row.get("designation"):
        return "{des} ({family})".format(
            des=row.get("designation"),
            family=row.get("family") or "",
        )
    return str(row.get("family") or row.get("designation") or "")


def _bound_note(row: Mapping[str, Any], *, near: bool) -> str:
    quantity = str(row.get("quantity") or "")
    side = row.get("near_bound") if near else row.get("at_bound")
    kind = "near the" if near else "at the"
    return "- {chemistry} {model} {quantity} {where}: {value} {kind} {side} bound".format(
        chemistry=row.get("chemistry", ""),
        model=row.get("model", ""),
        quantity=quantity,
        where=_fit_where(row),
        value=_format_number(row.get("value"), _cell_kind(quantity, "median")),
        kind=kind,
        side=side,
    )


def render_summary_markdown(
    *,
    config: Mapping[str, Any],
    mapping_rows: Sequence[Mapping[str, Any]],
    spread_rows: Sequence[Mapping[str, Any]],
    comparisons: Sequence[Mapping[str, Any]],
    family_fits: Sequence[Mapping[str, Any]],
    failures: Sequence[str],
    motor_fits: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Markdown report written next to the CSV outputs."""
    lines = [
        "# Throat erosion S vs ke by propellant family",
        "",
        "`S` is the fitted `erosion_scale` for an empirical throat model "
        "(bartz, geisler, Evans). `ke` is the fitted `constantScale` "
        "`erosion_coeff` [m/(s*Pa)], the same free parameters "
        "`fit_erosion_global.py` optimises with `fit_global_parameter`.",
        "",
        "Per-family values are one shared parameter fit inside that family "
        "(not the mean of the per-motor fits). Per-motor values are independent "
        "fits. Spread uses the sample standard deviation (ddof=1). "
        "CV = std/mean. GSD = exp(std(ln x)) on the positive values. "
        "max/min is the ratio of the largest fitted value to the smallest. "
        "Columns marked ex-bound repeat CV, GSD, and max/min after dropping fits "
        "that landed on a search bound.",
        "",
        "`ke` is fit once per chemistry. It does not depend on the empirical model, "
        "and the same `ke` spread is repeated beside each model.",
        "",
        "CEA, when enabled, uses the family surrogate in `motorlib.cea` for gamma, "
        "temperature, molar mass, c*, and erosion species. Burn-rate `a` and `n` "
        "and density stay on the legacy propellant tab.",
        "",
        "## Run",
        "",
    ]
    for key in (
        "catalog",
        "chemistry",
        "models",
        "families",
        "motors",
        "limit",
        "n_motors",
        "weights",
        "timestep",
        "maxiter",
        "jobs",
        "search",
        "s_bounds",
        "ke_bounds",
    ):
        if key in config:
            lines.append(f"- {key}: {config[key]}")
    lines.extend(["", "## CEA family mapping", ""])
    if not mapping_rows:
        lines.append("No motors were mapped.")
    else:
        map_headers = ["family", "motors", "mapping", "preset", "note"]
        map_body = [
            [
                str(row.get("family", "")),
                str(row.get("n_motors", "")),
                str(row.get("kind", "")),
                str(row.get("preset_id") or ""),
                str(row.get("note", "")),
            ]
            for row in mapping_rows
        ]
        lines.append(_markdown_table(map_headers, map_body))
        warned = [row for row in mapping_rows if row.get("kind") != "preset"]
        lines.append("")
        if warned:
            lines.append(
                f"Warning: {len(warned)} family(ies) are not a clean CEA preset. "
                "See the mapping column above."
            )
        else:
            lines.append("Every selected family has a clean CEA preset. No fallback was used.")
    lines.extend(["", "## Spread of S vs ke", ""])
    if spread_rows:
        headers = [
            "chemistry",
            "model",
            "quantity",
            "param",
            "scope",
            "N",
            "median",
            "mean",
            "std",
            "IQR",
            "CV",
            "GSD",
            "min",
            "max",
            "max/min",
            "N ex-bound",
            "CV ex-bound",
            "GSD ex-bound",
            "max/min ex-bound",
        ]
        body = []
        for row in spread_rows:
            quantity = str(row["quantity"])
            body.append(
                [
                    str(row["chemistry"]),
                    str(row["model"]),
                    quantity,
                    str(row["param"]),
                    str(row["scope"]),
                    _format_number(row["n"], "n"),
                    _format_number(row["median"], _cell_kind(quantity, "median")),
                    _format_number(row["mean"], _cell_kind(quantity, "mean")),
                    _format_number(row["std"], _cell_kind(quantity, "std")),
                    _format_number(row["iqr"], _cell_kind(quantity, "iqr")),
                    _format_number(row["cv"], "cv"),
                    _format_number(row.get("gsd"), "cv"),
                    _format_number(row["min"], _cell_kind(quantity, "min")),
                    _format_number(row["max"], _cell_kind(quantity, "max")),
                    _format_number(row["ratio_max_min"], "cv"),
                    _format_number(row.get("n_ex_bound"), "n"),
                    _format_number(row.get("cv_ex_bound"), "cv"),
                    _format_number(row.get("gsd_ex_bound"), "cv"),
                    _format_number(row.get("ratio_ex_bound"), "cv"),
                ]
            )
        lines.append(_markdown_table(headers, body))
    else:
        lines.append("No spread rows.")
    lines.extend(["", "## CV comparison", ""])
    if comparisons:
        headers = [
            "chemistry",
            "model",
            "scope",
            "N_S",
            "N_ke",
            "CV_S",
            "CV_ke",
            "CV_S/CV_ke",
            "GSD_S",
            "GSD_ke",
            "max/min_S",
            "max/min_ke",
            "CV_S ex-bound",
            "GSD_S ex-bound",
            "max/min_S ex-bound",
        ]
        body = [
            [
                str(row["chemistry"]),
                str(row["model"]),
                str(row["scope"]),
                _format_number(row["n_s"], "n"),
                _format_number(row["n_ke"], "n"),
                _format_number(row["cv_s"], "cv"),
                _format_number(row["cv_ke"], "cv"),
                _format_number(row["cv_s_over_cv_ke"], "cv"),
                _format_number(row.get("gsd_s"), "cv"),
                _format_number(row.get("gsd_ke"), "cv"),
                _format_number(row["ratio_s"], "cv"),
                _format_number(row["ratio_ke"], "cv"),
                _format_number(row.get("cv_s_ex_bound"), "cv"),
                _format_number(row.get("gsd_s_ex_bound"), "cv"),
                _format_number(row.get("ratio_s_ex_bound"), "cv"),
            ]
            for row in comparisons
        ]
        lines.append(_markdown_table(headers, body))
        lines.append("")
        lines.append(
            "A CV(S)/CV(ke) below 1 means the empirical scale varies less than "
            "the legacy coefficient across that scope."
        )
    else:
        lines.append("No paired S and ke rows.")
    lines.extend(["", "## Per-family fitted values", ""])
    if family_fits:
        headers = ["chemistry", "model", "quantity", "family", "n", "value", "mean_rmse", "bound"]
        body = []
        for row in family_fits:
            quantity = str(row["quantity"])
            flag = str(row.get("at_bound") or "")
            if not flag and row.get("near_bound"):
                flag = "near " + str(row.get("near_bound"))
            body.append(
                [
                    str(row["chemistry"]),
                    str(row["model"]),
                    quantity,
                    str(row["family"]),
                    _format_number(row["n_motors"], "n"),
                    _format_number(row["value"], _cell_kind(quantity, "median")),
                    _format_number(row["mean_rmse"], "g"),
                    flag,
                ]
            )
        lines.append(_markdown_table(headers, body))
    else:
        lines.append("No family fits.")
    reported = list(family_fits) + list(motor_fits)
    censored = [row for row in reported if row.get("at_bound") in ("lower", "upper")]
    nearby = [
        row
        for row in reported
        if row.get("at_bound") not in ("lower", "upper") and row.get("near_bound") in ("lower", "upper")
    ]
    if censored:
        lines.extend(["", "## Fits on a bound", ""])
        lines.append(
            "These fits landed on a search bound, so the spread uses a censored value. "
            "The ex-bound columns above leave them out. Bounds are the per-model "
            "log10 defaults unless `--bounds` or `--ke-bounds` was set."
        )
        lines.append("")
        for row in censored:
            lines.append(_bound_note(row, near=False))
    if nearby:
        lines.extend(["", "## Fits near a bound", ""])
        lines.append(
            "These fits are inside the bracket but within 10% of a bound in linear "
            "space, or within 0.05 decades. They are not dropped from the ex-bound columns."
        )
        lines.append("")
        for row in nearby:
            lines.append(_bound_note(row, near=True))
    if failures:
        lines.extend(["", "## Failures", ""])
        for item in failures:
            lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def csv_cell(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            return value
        return f"{value:.10g}"
    return value


def write_csv(path: str, rows: Sequence[Mapping[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields: List[str] = list(fieldnames or [])
    materialized = [dict(row) for row in rows]
    if not fields:
        for row in materialized:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in materialized:
            writer.writerow({key: csv_cell(row.get(key, "")) for key in fields})
