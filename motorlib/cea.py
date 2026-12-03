"""NASA CEA 3.x thermochemistry for openMotor propellants.

The ``cea`` package is an optional dependency. Importing this module does not
import it, so openMotor still starts when CEA is not installed. Callers should
check :func:`cea_available` and catch :class:`CeaUnavailable`.

Performance numbers come from an infinite-area combustor rocket problem
(Gordon & McBride, NASA RP-1311). A compact log-spaced pressure table is
cached in memory and interpolated with ``numpy.interp`` during simulation.
"""

from __future__ import annotations

import contextlib
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# 1000 psi, the usual textbook / static-fire reference pressure.
P_REF_PA = 1000.0 * 6894.757293168
DEFAULT_T0 = 298.15
DEFAULT_CP_SOLID = 1250.0  # J/(kg·K), sensible heat of the solid when T0 leaves 298.15 K
DEFAULT_P_MIN = 0.5e6
DEFAULT_P_MAX = 15.0e6
DEFAULT_POINTS = 9
CUSTOM_KEY = "custom"

# CEA prints condensed species with a phase suffix. Gas-phase mole fractions
# used by Geisler exclude those, notably AL2O3(L).
_CONDENSED = re.compile(r"\((L|cr|a|b|c|d|I|II|III|I'|s|a-qz|b-qz|b-crt)\)$")

# Atomic weights used for custom-reactant cards. Keys are NASA CEA symbols.
# Two-letter elements are uppercase (CU, CR, SR, BA, AL, CL). The mixed-case
# chemical spellings are accepted here and rewritten before a card is built.
# HTPB matches the verified ProPEP-style card (C7.075 H10.65 O0.223 N0.063).
_AW = {
    "C": 12.011,
    "H": 1.008,
    "O": 15.999,
    "N": 14.007,
    "S": 32.06,
    "K": 39.0983,
    "Sr": 87.62,
    "SR": 87.62,
    "Ba": 137.327,
    "BA": 137.327,
    "Cl": 35.453,
    "CL": 35.453,
    "Al": 26.981538,
    "AL": 26.981538,
    "Mg": 24.305,
    "MG": 24.305,
    "Fe": 55.845,
    "FE": 55.845,
    "Ti": 47.867,
    "TI": 47.867,
    "Cu": 63.546,
    "CU": 63.546,
    "Cr": 51.9961,
    "CR": 51.9961,
}

_CEA_IMPORT: Optional[bool] = None
_TABLE_CACHE: Dict[tuple, "PressureTable"] = {}
# When true, propellant thermochemistry ignores CEA even if the propellant asks for it.
_FORCE_OFF = False


class CeaError(Exception):
    """A CEA recipe or solve failed, and the caller can fall back to manual properties."""


class CeaUnavailable(CeaError):
    """The ``cea`` package is not installed."""


def _load_nasa_cea():
    """Import the installed NASA ``cea`` package, not a local ``cea.py``.

    ``python test/unit/cea.py`` puts ``test/unit`` on ``sys.path``, so a bare
    ``import cea`` would load the unit test instead of the NASA package.
    """
    import importlib
    import sys
    from pathlib import Path

    loaded = sys.modules.get("cea")
    if loaded is not None and hasattr(loaded, "RocketSolver"):
        return loaded
    if loaded is not None:
        del sys.modules["cea"]
    blocked = []
    for entry in list(sys.path):
        folder = Path(entry or ".").resolve()
        if (folder / "cea.py").is_file() and not (folder / "cea" / "__init__.py").is_file():
            blocked.append(entry)
    if not blocked:
        return importlib.import_module("cea")
    saved = sys.path[:]
    sys.path[:] = [entry for entry in sys.path if entry not in blocked]
    try:
        return importlib.import_module("cea")
    finally:
        sys.path[:] = saved


def cea_available() -> bool:
    """Return True when NASA's ``cea`` package can be imported."""
    global _CEA_IMPORT
    if _CEA_IMPORT is None:
        try:
            module = _load_nasa_cea()
        except ImportError:
            _CEA_IMPORT = False
        else:
            _CEA_IMPORT = hasattr(module, "RocketSolver")
    return bool(_CEA_IMPORT)


def availability_message() -> str:
    """Friendly explanation when CEA cannot be used."""
    if cea_available():
        return "NASA CEA is installed and ready."
    return (
        "NASA CEA is not installed, so openMotor is staying in the original manual "
        "propellant editor. Thermochemistry, burn rate, and simulations are unchanged. "
        "To enable CEA later, install NASA's Python package with: pip install cea"
    )


def cea_globally_suppressed() -> bool:
    """True while a motor/simulation has turned NASA CEA off for this run."""
    return _FORCE_OFF


@contextlib.contextmanager
def cea_simulation_scope(disabled: bool) -> Iterator[None]:
    """Honor a motor-level "Enable NASA CEA" switch for the enclosed calculations.

    When ``disabled`` is false the surrounding state is left alone, so a manual
    propellant (or a unit test with no motor) is unaffected.
    """
    global _FORCE_OFF
    if not disabled:
        yield
        return
    previous = _FORCE_OFF
    _FORCE_OFF = True
    try:
        yield
    finally:
        _FORCE_OFF = previous


def clear_cache() -> None:
    """Drop cached pressure tables. Intended for tests."""
    _TABLE_CACHE.clear()


@dataclass(frozen=True)
class Ingredient:
    """One built-in solid-rocket reactant."""

    key: str
    label: str
    density: float  # g/cm^3, for theoretical solid density
    cea_name: Optional[str] = None
    formula: Optional[Tuple[Tuple[str, float], ...]] = None
    molecular_weight: Optional[float] = None
    enthalpy: Optional[float] = None
    enthalpy_units: str = "kJ/mol"
    notes: str = ""
    solid_cp: float = DEFAULT_CP_SOLID

    def formula_dict(self) -> Dict[str, float]:
        if not self.formula:
            return {}
        return normalize_formula({symbol: count for symbol, count in self.formula})


def _formula(*pairs: Tuple[str, float]) -> Tuple[Tuple[str, float], ...]:
    return tuple(pairs)


# Densities are g/cm^3. Custom cards that are not in the NASA thermo library
# are marked in ``notes``. AeroTech entries are NOT these ingredients; they are
# presets built from them and are labeled as SDS surrogates.
INGREDIENTS: Dict[str, Ingredient] = {
    "AP": Ingredient(
        "AP", "AP  NH4CLO4(I)", 1.95, cea_name="NH4CLO4(I)",
        notes="Ammonium perchlorate, phase I, NASA thermo library.",
    ),
    "AP200": Ingredient(
        "AP200", "AP (200 µm)", 1.95, cea_name="NH4CLO4(I)",
        notes=(
            "Ammonium perchlorate, 200 µm nominal particle size. Same NASA card and "
            "density as AP: NH4CLO4(I), 1.95 g/cm³. The size is a formulation tag. "
            "Weights of AP, AP (200 µm), and AP (90 µm) are added into one NH4CLO4(I) "
            "reactant so CEA does not see that library name twice."
        ),
    ),
    "AP90": Ingredient(
        "AP90", "AP (90 µm)", 1.95, cea_name="NH4CLO4(I)",
        notes=(
            "Ammonium perchlorate, 90 µm nominal particle size. Same NASA card and "
            "density as AP: NH4CLO4(I), 1.95 g/cm³. Combined with AP and AP (200 µm) "
            "before the solve."
        ),
    ),
    "HTPB": Ingredient(
        "HTPB", "HTPB/IPDI cured binder", 0.92,
        formula=_formula(("C", 7.075), ("H", 10.65), ("O", 0.223), ("N", 0.063)),
        enthalpy=2265.0, enthalpy_units="cal/mol",
        notes=(
            "Cured HTPB/IPDI surrogate, ProPEP / rocketcea card "
            "C7.075 H10.65 O0.223 N0.063, ΔHf = 2265 cal/mol at 298.15 K. "
            "This is the card that reproduces the textbook AP/HTPB/Al 70/14/16 point."
        ),
    ),
    "PBAN": Ingredient(
        "PBAN", "PBAN cured binder (surrogate)", 0.93,
        formula=_formula(("C", 7.32), ("H", 10.96), ("O", 0.49), ("N", 0.11)),
        enthalpy=-62.8, enthalpy_units="kJ/mol",
        notes=(
            "Nominal PBAN repeat-unit surrogate (polybutadiene-acrylic acid-acrylonitrile). "
            "Not an SDS assay. Replace the formula and heat of formation before using PBAN "
            "numbers for a flight prediction."
        ),
    ),
    "ERAPOL": Ingredient(
        "ERAPOL", "Erapol CC5/65", 1.10,
        formula=_formula(("C", 5.459), ("H", 10.104), ("O", 1.385), ("N", 0.149)),
        molecular_weight=100.00, enthalpy=-293.0,
        notes=(
            "Era Polymers Erapol CC5/65, a PTMEG polyether-TDI cold-castable polyurethane "
            "elastomer mixed 100:100 A:B. Normalized 100 g/mol card "
            "C5.459 H10.104 O1.385 N0.149, ΔHf° = −293.0 kJ/mol (−2930 kJ/kg) at 298.15 K, "
            "density 1.10 g/cm³ (1100 kg/m³). Not in the NASA thermo library."
        ),
    ),
    "DOA": Ingredient(
        "DOA", "DOA", 0.927,
        formula=_formula(("C", 22.0), ("H", 42.0), ("O", 4.0)),
        molecular_weight=370.57, enthalpy=-1357.0,
        notes=(
            "Dioctyl adipate (bis(2-ethylhexyl) adipate), C22H42O4, MW 370.57 g/mol, "
            "ΔHf° = −1357 kJ/mol at 298.15 K, density 0.927 g/cm³ (927 kg/m³). "
            "Plasticizer. Not in the NASA thermo library."
        ),
    ),
    "CASTOR": Ingredient(
        "CASTOR", "Castor oil", 0.961,
        formula=_formula(("C", 57.0), ("H", 104.0), ("O", 9.0)),
        molecular_weight=933.45, enthalpy=-2569.0,
        notes=(
            "Castor oil as triricinolein, C57H104O9, MW 933.45 g/mol, "
            "ΔHf° = −2569.0 kJ/mol at 298.15 K, density 0.961 g/cm³ (961 kg/m³). "
            "The same card on a 100 g/mol basis is C6.106 H11.141 O0.964, ΔHf° = −275.2 kJ/mol. "
            "Not in the NASA thermo library."
        ),
    ),
    "MDI": Ingredient(
        "MDI", "MDI", 1.23,
        formula=_formula(("C", 15.0), ("H", 10.0), ("N", 2.0), ("O", 2.0)),
        molecular_weight=250.25, enthalpy=-101.0,
        notes=(
            "4,4'-Methylene diphenyl diisocyanate, C15H10N2O2, MW 250.25 g/mol, "
            "ΔHf° = −101 kJ/mol at 298.15 K, density 1.23 g/cm³ (1230 kg/m³). "
            "Not in the NASA thermo library."
        ),
    ),
    "IPDI": Ingredient(
        "IPDI", "IPDI", 1.062,
        formula=_formula(("C", 12.0), ("H", 18.0), ("N", 2.0), ("O", 2.0)),
        molecular_weight=222.28, enthalpy=-365.0,
        notes=(
            "Isophorone diisocyanate, C12H18N2O2, MW 222.28 g/mol, "
            "ΔHf° = −365 kJ/mol at 298.15 K, density 1.062 g/cm³ (1062 kg/m³). "
            "Not in the NASA thermo library."
        ),
    ),
    "AL": Ingredient(
        "AL", "Al  AL(cr)", 2.70, cea_name="AL(cr)",
        notes="Crystalline aluminum. CEA's name is AL(cr), not Al(cr).",
    ),
    "MG": Ingredient("MG", "Mg  Mg(cr)", 1.74, cea_name="Mg(cr)"),
    "FE2O3": Ingredient(
        "FE2O3", "Fe2O3(cr)", 5.24, cea_name="Fe2O3(cr)",
        notes="Iron oxide burn-rate catalyst.",
    ),
    "CUCR2O4": Ingredient(
        "CUCR2O4", "CuCr2O4", 5.40,
        formula=_formula(("CU", 1.0), ("CR", 2.0), ("O", 4.0)),
        molecular_weight=231.54, enthalpy=-1285.0,
        notes=(
            "Copper chromite burn-rate catalyst, CuCr2O4, MW 231.54 g/mol, "
            "ΔHf° = −1285 kJ/mol at 298.15 K, density 5.40 g/cm³ (5400 kg/m³). "
            "Not in the NASA thermo library. The card uses CEA element symbols CU and CR. "
            "Mixed-case Cu or Cr is omitted from the element balance and the solve still "
            "returns a number, so formulas are uppercased before CEA sees them. "
            "An AP/HTPB mix with 1–2% CuCr2O4 converges with Cr2O3 and copper chlorides "
            "in the products."
        ),
    ),
    "SRN": Ingredient(
        "SRN", "Sr(NO3)2", 2.99,
        formula=_formula(("SR", 1.0), ("N", 2.0), ("O", 6.0)),
        molecular_weight=211.63, enthalpy=-978.2, enthalpy_units="kJ/mol",
        notes=(
            "Strontium nitrate. Not in the NASA thermo library; custom reactant. "
            "CEA's strontium symbol is SR. Sr is dropped from the element balance."
        ),
    ),
    "BAN": Ingredient(
        "BAN", "Ba(NO3)2", 3.24,
        formula=_formula(("BA", 1.0), ("N", 2.0), ("O", 6.0)),
        molecular_weight=261.337, enthalpy=-992.07, enthalpy_units="kJ/mol",
        notes="Barium nitrate. CEA's barium symbol on a custom card is BA.",
    ),
    "TI": Ingredient(
        "TI", "Ti  Ti(a)", 4.51, cea_name="Ti(a)",
        notes="Titanium. Sparky grains do not burn the metal at equilibrium; CEA over-predicts Tc.",
    ),
    "KNO3": Ingredient(
        "KNO3", "KNO3(a)", 2.109, cea_name="KNO3(a)",
        notes="Potassium nitrate. The NASA library names the crystal KNO3(a), not KNO3(I).",
    ),
    "SUCROSE": Ingredient(
        "SUCROSE", "Sucrose", 1.587,
        formula=_formula(("C", 12.0), ("H", 22.0), ("O", 11.0)),
        enthalpy=-2226.1, enthalpy_units="kJ/mol",
        notes="Crystalline sucrose, ΔfH° = −2226.1 kJ/mol. Not in the NASA thermo library.",
    ),
    "SORBITOL": Ingredient(
        "SORBITOL", "Sorbitol", 1.489,
        formula=_formula(("C", 6.0), ("H", 14.0), ("O", 6.0)),
        enthalpy=-1353.7, enthalpy_units="kJ/mol",
        notes=(
            "Crystalline D-sorbitol, ΔfH° = −1353.7 kJ/mol adopted here. "
            "65/35 KNSB then comes out near Nakka's ~1600 K combustion temperature."
        ),
    ),
    "AN": Ingredient(
        "AN", "AN  NH4NO3(I)", 1.725, cea_name="NH4NO3(I)",
        notes="Ammonium nitrate, phase I.",
    ),
    "C": Ingredient("C", "C(gr)", 2.26, cea_name="C(gr)", notes="Graphite."),
    "S": Ingredient(
        "S", "S(cr)", 2.07, cea_name="S(a)",
        notes="Crystalline sulfur. CEA names the alpha crystal S(a); the editor label is S(cr).",
    ),
}


def _at_preset(label: str, confidence: str, parts: Mapping[str, float], source: str) -> Dict[str, Any]:
    ingredients = [{"key": key, "weightPercent": 100.0 * float(fraction)} for key, fraction in parts.items()]
    return {
        "id": "at-" + label.split("(")[0].strip().lower().replace(" ", "-"),
        "label": f"AeroTech SDS surrogate — {label}",
        "surrogate": True,
        "confidence": confidence,
        "notes": (
            f"SURROGATE, not the proprietary AeroTech formula. Confidence: {confidence}. {source}"
        ),
        "ingredients": ingredients,
    }


# Weight fractions match the verified cea 3.x sweep (uploads/run_cea_sweep.py).
_AT_FAMILIES = (
    ("Blue Thunder (T)", "medium", {"AP": 0.79, "HTPB": 0.19, "FE2O3": 0.02},
     "SDS: AP + rubber, low smoke; density near 1625 kg/m³ fits about 79% AP."),
    ("White Lightning (W)", "medium-low", {"AP": 0.70, "HTPB": 0.12, "AL": 0.16, "MG": 0.02},
     "SDS: AP + rubber + metal fuels; density near 1820 kg/m³ implies about 18% metal."),
    ("Mojave Green (G)", "low", {"AP": 0.55, "BAN": 0.15, "HTPB": 0.12, "MG": 0.10, "AL": 0.08},
     "SDS: barium nitrate and a green flame. Barium plus magnesium surrogate."),
    ("Redline (R)", "low", {"AP": 0.62, "SRN": 0.14, "HTPB": 0.14, "MG": 0.10},
     "SDS: strontium nitrate; scarlet flame surrogate with magnesium."),
    ("Propellant X (X)", "low", {"AP": 0.70, "HTPB": 0.13, "AL": 0.17},
     "No public assay. High-aluminum AP/HTPB consistent with the built-in openMotor temperature."),
    ("Warp 9 (N)", "low", {"AP": 0.80, "HTPB": 0.17, "FE2O3": 0.03},
     "Fast, low-smoke; assumed catalysed non-metal AP/HTPB."),
    ("Super Thunder (ST)", "low", {"AP": 0.81, "HTPB": 0.16, "FE2O3": 0.03},
     "Faster Blue Thunder variant; assumed non-metal."),
    ("New Blue Thunder (NT)", "low", {"AP": 0.75, "HTPB": 0.15, "AL": 0.08, "FE2O3": 0.02},
     "Some aluminum relative to Blue Thunder, consistent with the built-in temperature."),
    ("Dark Matter (DM)", "very low", {"AP": 0.65, "HTPB": 0.20, "TI": 0.15},
     "Sparky dark flame. Titanium sparks are not equilibrium-burned, so CEA over-predicts Tc."),
)

PRESETS: List[Dict[str, Any]] = [
    {
        "id": "apcp-70-14-16",
        "label": "AP/HTPB/Al 70/14/16",
        "surrogate": False,
        "notes": "Textbook aluminized AP composite. At 1000 psi, CEA gives Tc ≈ 3398 K and c* ≈ 1590 m/s.",
        "ingredients": [
            {"key": "AP", "weightPercent": 70.0},
            {"key": "HTPB", "weightPercent": 14.0},
            {"key": "AL", "weightPercent": 16.0},
        ],
    },
    {
        "id": "knsu-65-35",
        "label": "KNO3/Sucrose 65/35",
        "surrogate": False,
        "notes": "KNSU. CEA chamber temperature is about 1720 K, in line with Nakka and the built-in openMotor tab.",
        "ingredients": [
            {"key": "KNO3", "weightPercent": 65.0},
            {"key": "SUCROSE", "weightPercent": 35.0},
        ],
    },
    {
        "id": "knsb-65-35",
        "label": "KNO3/Sorbitol 65/35",
        "surrogate": False,
        "notes": "KNSB. With the sorbitol heat of formation used here, Tc is about 1600 K.",
        "ingredients": [
            {"key": "KNO3", "weightPercent": 65.0},
            {"key": "SORBITOL", "weightPercent": 35.0},
        ],
    },
]
PRESETS.extend(_at_preset(*family) for family in _AT_FAMILIES)


def preset_by_label(label: str) -> Dict[str, Any]:
    for preset in PRESETS:
        if preset["label"] == label or preset["id"] == label:
            return preset
    raise KeyError(label)


def cea_element_symbol(symbol: str) -> str:
    """Return the NASA CEA element symbol for ``symbol``.

    Thermo-library cards use uppercase symbols. ``CU`` and ``CR`` are copper
    and chromium. ``Cu`` and ``Cr`` are not rejected by ``cea``: those atoms
    are omitted from the element balance and the solve still returns a number.
    The same is true of ``Sr``, ``Al``, ``Cl``, and the other mixed-case forms.
    """
    text = str(symbol).strip()
    if not text.isalpha():
        raise CeaError(
            f"Bad element symbol {symbol!r}. "
            "Use CEA symbols such as C, H, O, N, CU, CR, SR, BA, AL, CL."
        )
    return text.upper()


def normalize_formula(formula: Mapping[str, float]) -> Dict[str, float]:
    """Merge a formula onto uppercase CEA element symbols."""
    merged: Dict[str, float] = {}
    for symbol, count in formula.items():
        key = cea_element_symbol(symbol)
        amount = float(count)
        if amount < 0:
            raise CeaError(f"Bad atom count for {symbol!r}.")
        merged[key] = merged.get(key, 0.0) + amount
    return merged


def formula_weight(formula: Mapping[str, float], explicit: Optional[float] = None) -> float:
    """Molecular weight in g/mol. ``explicit`` wins when the card quotes a value."""
    if explicit is not None and float(explicit) > 0:
        return float(explicit)
    total = 0.0
    for symbol, count in normalize_formula(formula).items():
        if symbol not in _AW:
            raise CeaError(
                f"No atomic weight on file for element {symbol!r}. "
                "Set molecularWeight on the custom reactant (CEA symbols such as CU, CR, BA, AL, CL)."
            )
        total += _AW[symbol] * float(count)
    if total <= 0:
        raise CeaError("Custom reactant formula has no atoms.")
    return total


def parse_formula(text: str) -> Dict[str, float]:
    """Parse ``C=7.075 H=10.65`` or ``C7.075 H10.65`` into a formula dict.

    Symbols are rewritten to the uppercase NASA form (``CU``, ``CR``, ``SR``,
    ``BA``, ``AL``, ``CL``). Mixed-case ``Cu`` or ``Cr`` would otherwise be
    dropped from the element balance.
    """
    raw = (text or "").replace(",", " ").replace(":", "=").split()
    formula: Dict[str, float] = {}
    for token in raw:
        if "=" in token:
            symbol, number = token.split("=", 1)
            count = float(number) if number else 1.0
        else:
            match = re.fullmatch(r"([A-Za-z]+)([0-9]*\.?[0-9]*)", token)
            if not match:
                raise CeaError(f"Cannot read formula token {token!r}. Use C=7.075 H=10.65.")
            symbol = match.group(1)
            count = float(match.group(2)) if match.group(2) else 1.0
        if not symbol or count < 0:
            raise CeaError(f"Bad formula token {token!r}.")
        formula[symbol] = formula.get(symbol, 0.0) + count
    if not formula:
        raise CeaError("Enter a chemical formula, for example C=7.075 H=10.65 O=0.223 N=0.063.")
    return normalize_formula(formula)


def _as_float(mapping: Mapping[str, Any], *names: str, default: Optional[float] = None) -> Optional[float]:
    for name in names:
        if name in mapping and mapping[name] is not None and mapping[name] != "":
            return float(mapping[name])
    return default


def normalize_ingredients(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Copy ingredients and rescale so weight fractions sum to 1 (percents to 100)."""
    if not items:
        raise CeaError("Add at least one ingredient before running CEA.")
    weights: List[float] = []
    for item in items:
        if "weight" in item and item["weight"] is not None:
            weights.append(max(0.0, float(item["weight"])))
        else:
            weights.append(max(0.0, float(item.get("weightPercent", 0.0))) / 100.0)
    total = sum(weights)
    if total <= 0:
        raise CeaError("Ingredient weight percents must sum to a positive number.")
    normalized: List[Dict[str, Any]] = []
    for item, weight in zip(items, weights):
        copied = {
            "key": str(item.get("key") or CUSTOM_KEY),
            "weight": weight / total,
            "weightPercent": 100.0 * weight / total,
        }
        if copied["key"] == CUSTOM_KEY or item.get("custom"):
            copied["key"] = CUSTOM_KEY
            custom = dict(item.get("custom") or {})
            copied["custom"] = custom
        normalized.append(copied)
    return normalized


def _resolved_custom(custom: Mapping[str, Any]) -> Dict[str, Any]:
    formula = custom.get("formula") or {}
    if isinstance(formula, str):
        formula = parse_formula(formula)
    formula = normalize_formula({str(k): float(v) for k, v in dict(formula).items()})
    enthalpy = _as_float(custom, "enthalpy", "enthalpyOfFormation")
    if enthalpy is None:
        raise CeaError("Custom reactant needs an enthalpy of formation.")
    density = _as_float(custom, "density")
    explicit_mw = _as_float(custom, "molecularWeight", "molecular_weight")
    mw = formula_weight(formula, explicit_mw)
    units = str(custom.get("enthalpyUnits") or custom.get("enthalpy_units") or "kJ/mol")
    name = str(custom.get("name") or "CUSTOM").strip() or "CUSTOM"
    reference_t = _as_float(custom, "temperature", "referenceTemperature", default=DEFAULT_T0)
    return {
        "name": name,
        "formula": formula,
        "molecularWeight": mw,
        "enthalpy": float(enthalpy),
        "enthalpyUnits": units,
        "density": None if density is None else float(density),
        "temperature": float(reference_t or DEFAULT_T0),
    }


def _ingredient_density(item: Mapping[str, Any]) -> float:
    """Solid density in g/cm^3."""
    if item["key"] == CUSTOM_KEY:
        custom = _resolved_custom(item.get("custom") or {})
        if custom["density"] is None or custom["density"] <= 0:
            raise CeaError(f"Custom reactant {custom['name']} needs a density in g/cm³ for ρ_theo.")
        return float(custom["density"])
    spec = INGREDIENTS.get(item["key"])
    if spec is None:
        raise CeaError(f"Unknown ingredient {item['key']!r}.")
    return float(spec.density)


def theoretical_density(items: Sequence[Mapping[str, Any]]) -> float:
    """Ideal solid density in kg/m³ from weight fractions and ingredient densities.

    Voids, plasticizer loss, and cure shrinkage are not included. This is not a
    replacement for a measured propellant density unless the user asks for it.
    """
    normalized = normalize_ingredients(items)
    specific_volume = 0.0
    for item in normalized:
        specific_volume += item["weight"] / _ingredient_density(item)
    if specific_volume <= 0:
        raise CeaError("Cannot compute a theoretical density from these ingredients.")
    return 1000.0 / specific_volume


def mixture_solid_cp(recipe: Mapping[str, Any], normalized: Sequence[Mapping[str, Any]]) -> float:
    """Mass-weighted solid heat capacity in J/(kg·K).

    A recipe-level ``solidHeatCapacity`` overrides the ingredients. Otherwise
    each ingredient uses its own ``solid_cp`` (default 1250).
    """
    explicit = recipe.get("solidHeatCapacity") if isinstance(recipe, Mapping) else None
    if explicit:
        return float(explicit)
    total = 0.0
    for item in normalized:
        heat = DEFAULT_CP_SOLID
        if item["key"] == CUSTOM_KEY:
            custom = item.get("custom") or {}
            if custom.get("solidHeatCapacity"):
                heat = float(custom["solidHeatCapacity"])
        else:
            spec = INGREDIENTS.get(item["key"])
            if spec is not None:
                heat = float(spec.solid_cp)
        total += float(item["weight"]) * heat
    return total or DEFAULT_CP_SOLID


def _cache_key(normalized: Sequence[Mapping[str, Any]], t0: float, mode: str,
               pmin: float, pmax: float, points: int, solid_cp: float) -> tuple:
    rows = []
    for item in normalized:
        custom_key: tuple = ()
        if item["key"] == CUSTOM_KEY:
            custom = _resolved_custom(item.get("custom") or {})
            formula = tuple(sorted((str(k), round(float(v), 8)) for k, v in custom["formula"].items()))
            custom_key = (
                custom["name"], formula, round(custom["molecularWeight"], 6),
                round(custom["enthalpy"], 6), custom["enthalpyUnits"], round(custom["temperature"], 4),
            )
        rows.append((item["key"], round(float(item["weight"]), 8), custom_key))
    return (
        tuple(rows), round(float(t0), 4), mode, round(float(pmin), 1),
        round(float(pmax), 1), int(points), round(float(solid_cp), 3),
    )


def _require_cea():
    if not cea_available():
        raise CeaUnavailable(availability_message())
    try:
        return _load_nasa_cea()
    except ImportError as exc:
        raise CeaUnavailable(availability_message()) from exc


def _library_name(item: Mapping[str, Any]) -> Optional[str]:
    """NASA library species for this line, or None for a custom card."""
    if item.get("key") == CUSTOM_KEY:
        return None
    spec = INGREDIENTS.get(str(item.get("key")))
    if spec is None or not spec.cea_name:
        return None
    return spec.cea_name


def _coalesce_library_species(normalized: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Sum the weights of ingredients that share one NASA library species.

    AP, AP (200 µm), and AP (90 µm) are all ``NH4CLO4(I)``. Listing that name
    twice makes CEA abort with a duplicate-reactant error on some versions.
    Custom cards stay on their own lines; their names are uniqued later.
    """
    merged: List[Dict[str, Any]] = []
    index_by_name: Dict[str, int] = {}
    for item in normalized:
        cea_name = _library_name(item)
        if cea_name and cea_name in index_by_name:
            target = merged[index_by_name[cea_name]]
            target["weight"] = float(target["weight"]) + float(item["weight"])
            target["weightPercent"] = float(target.get("weightPercent", 0.0)) + float(
                item.get("weightPercent", 0.0)
            )
            continue
        merged.append(dict(item))
        if cea_name:
            index_by_name[cea_name] = len(merged) - 1
    return merged


def _mixture_reactants(cea, normalized: Sequence[Mapping[str, Any]]):
    """Coalesce identical library species, then build the CEA reactant list.

    Library names are reserved first, so a custom card cannot reuse
    ``NH4CLO4(I)`` and land on a second copy of that reactant.
    """
    merged = _coalesce_library_species(normalized)
    library_names = [name for name in (_library_name(item) for item in merged) if name]
    if len(library_names) != len(set(library_names)):
        raise CeaError(
            "Two ingredients resolved to the same NASA library reactant. "
            "Their weights have to be combined before CEA runs."
        )
    used: set = set(library_names)
    species = [_reactant_for(cea, item, used) for item in merged]
    return merged, species


def _reactant_for(cea, item: Mapping[str, Any], used_names: set):
    """Return a CEA library name or a ``cea.Reactant`` for one ingredient line."""
    if item["key"] == CUSTOM_KEY:
        custom = _resolved_custom(item.get("custom") or {})
        name = _unique_name(custom["name"], used_names)
        return cea.Reactant(
            name=name,
            formula=custom["formula"],
            molecular_weight=custom["molecularWeight"],
            enthalpy=custom["enthalpy"],
            enthalpy_units=custom["enthalpyUnits"],
            temperature=custom["temperature"],
        )
    spec = INGREDIENTS.get(item["key"])
    if spec is None:
        raise CeaError(f"Unknown ingredient {item['key']!r}.")
    if spec.cea_name:
        # Do not rename a library species. A second copy is merged by
        # ``_coalesce_library_species`` before this is called from the solver.
        # ``used_names`` already contains the name when the solver reserved it.
        if spec.cea_name not in used_names:
            used_names.add(spec.cea_name)
        return spec.cea_name
    name = _unique_name(spec.key, used_names)
    formula = spec.formula_dict()
    mw = formula_weight(formula, spec.molecular_weight)
    if spec.enthalpy is None:
        raise CeaError(f"Ingredient {spec.label} has no enthalpy of formation.")
    return cea.Reactant(
        name=name,
        formula=formula,
        molecular_weight=mw,
        enthalpy=spec.enthalpy,
        enthalpy_units=spec.enthalpy_units,
        temperature=DEFAULT_T0,
    )


def _unique_name(name: str, used: set) -> str:
    base = name
    candidate = base
    index = 2
    while candidate in used:
        candidate = f"{base}_{index}"
        index += 1
    used.add(candidate)
    return candidate


def _is_condensed(name: str) -> bool:
    return bool(_CONDENSED.search(name))


def _fraction(table: Mapping[str, Any], species: str, index: int) -> float:
    values = table.get(species) if table is not None else None
    if values is None:
        return 0.0
    try:
        return float(values[index])
    except (IndexError, TypeError, ValueError):
        return 0.0


def usable_gamma(gamma_equilibrium: float, gamma_frozen: float) -> Tuple[float, str]:
    """Gamma for the ideal-rocket nozzle relations, which require γ > 1.

    Shifting equilibrium reports CEA's isentropic exponent γ_s. Across a
    condensed-phase boundary that exponent is not a gas heat-capacity ratio:
    the equilibrium heat capacity spikes with the latent heat and γ_s can fall
    through 1. Redline does this above about 6 MPa, where Tc sticks at 3100 K
    on the MgO melt line (MgO(cr) and MgO(L) together, with a little Sr(OH)2)
    and γ_s is about 0.99. The thrust coefficient divides by (γ − 1), so that
    value makes the nozzle solve degenerate.

    When γ_s is finite and greater than 1 it is used as-is. Otherwise the
    frozen heat-capacity ratio cp/cv is used. That ratio stays above 1 for an
    ideal gas and is the right substitute for the algebraic nozzle relations.
    c* and temperature still come from the equilibrium solution. If cp/cv is
    also unusable, the last resort is 1.2 so the algebra stays defined.

    The second return value is ``equilibrium``, ``frozen``, or ``floor``.
    """
    def _ok(value: float) -> bool:
        return math.isfinite(value) and value > 1.0

    if _ok(gamma_equilibrium):
        return float(gamma_equilibrium), "equilibrium"
    if _ok(gamma_frozen):
        return float(gamma_frozen), "frozen"
    return 1.2, "floor"


def _station(sol, index: int) -> Dict[str, Any]:
    """Chamber or throat scalars, with gas-phase mole fractions and total mass fractions."""
    mole = sol.mole_fractions
    mass = sol.mass_fractions
    gas_names = [name for name in mole if not _is_condensed(name)]
    gas_moles = sum(_fraction(mole, name, index) for name in gas_names)
    gas_mass = sum(_fraction(mass, name, index) for name in gas_names)
    if gas_moles <= 0:
        gas_moles = 1.0
    gamma_fr = float(sol.cp_fr[index] / sol.cv_fr[index])
    # gamma_s is the equilibrium isentropic exponent. With n_frz = 1 (frozen at
    # the chamber) CEA reports the frozen exponent here instead.
    gamma_s = float(sol.gamma_s[index])
    gamma, gamma_source = usable_gamma(gamma_s, gamma_fr)
    condensed = min(1.0, max(0.0, 1.0 - gas_mass))
    return {
        "tc": float(sol.T[index]),
        "gamma": gamma,
        "gammaEquilibrium": gamma_s,
        "gammaFrozen": gamma_fr,
        "gammaSource": gamma_source,
        # Gas molecular weight in g/mol, identical to kg/kmol. openMotor's
        # gasConstant is J/(kmol·K), so R/M stays in J/(kg·K).
        "molarMass": float(sol.MW[index]),
        "mixtureMolarMass": float(sol.M[index]),
        "xH2O": _fraction(mole, "H2O", index) / gas_moles,
        "yH2O": _fraction(mass, "H2O", index),
        "yOH": _fraction(mass, "OH", index),
        "xCO2": _fraction(mole, "CO2", index) / gas_moles,
        # CEA transport viscosity is in millipoise; cp is kJ/(kg·K).
        "mu": float(sol.viscosity[index]) * 1.0e-4,
        "pr": float(sol.Pr_fr[index]),
        "cp": float(sol.cp_fr[index]) * 1000.0,
        "condensedMassFraction": condensed,
    }


def _solve_grid(normalized: Sequence[Mapping[str, Any]], pressures_pa: np.ndarray,
                t0: float, mode: str, solid_cp: float = DEFAULT_CP_SOLID
                ) -> Tuple[List[Dict[str, float]], List[Dict[str, float]], List[str]]:
    """Run one RocketSolver across the pressure grid. Returns chamber, throat, warnings."""
    cea = _require_cea()
    normalized, species = _mixture_reactants(cea, normalized)
    weights = np.array([item["weight"] for item in normalized], dtype=float)
    weights /= weights.sum()
    try:
        reactants = cea.Mixture(species)
        products = cea.Mixture(species, products_from_reactants=True)
        solver = cea.RocketSolver(products, reactants=reactants, transport=True)
        solution = cea.RocketSolution(solver)
    except Exception as exc:
        raise CeaError(f"CEA could not build this reactant set: {exc}") from exc

    # cea 3.3.4 Mixture.calc_property(ENTHALPY) returns specific enthalpy in J/kg
    # (AP/HTPB/Al 70/14/16 is about −1.75e6 J/kg). cea.R is J/(kmol·K), so
    # h/R is the (kmol·K)/kg assignment the rocket solver expects.
    # Solid sensible heat uses the same J/kg: c_p [J/(kg·K)] * ΔT [K].
    # At T0 = 298.15 K the offset is zero. A +100 K soak then raises Tc by
    # roughly c_p,solid / c_p,gas * 100 K, about 35 K for this cp (equilibrium
    # gas cp is ~3.5 kJ/(kg·K), not the frozen ~2 kJ/(kg·K)).
    try:
        h_ref = float(reactants.calc_property(cea.ENTHALPY, weights, DEFAULT_T0))
    except Exception as exc:
        raise CeaError(f"CEA could not evaluate the reactant enthalpy at 298.15 K ({exc})") from exc
    sensible = float(solid_cp) * (float(t0) - DEFAULT_T0)
    hc = (h_ref + sensible) / float(cea.R)

    chambers: List[Dict[str, float]] = []
    throats: List[Dict[str, float]] = []
    warnings: List[str] = []
    for pressure in pressures_pa:
        p_bar = float(pressure) * 1.0e-5
        kwargs = {"iac": True, "hc": hc}
        if mode == "frozen":
            # Freeze composition at the chamber (RP-1311 rocket point 1).
            kwargs["n_frz"] = 1
        try:
            solver.solve(
                solution, weights, p_bar,
                pi_p=[max(p_bar / 1.01325, 1.05)],
                **kwargs,
            )
        except Exception as exc:
            raise CeaError(f"CEA did not solve at {pressure / 1e6:.3f} MPa: {exc}") from exc
        if not (math.isfinite(float(solution.T[0])) and float(solution.T[0]) > 0
                and math.isfinite(float(solution.c_star[0])) and float(solution.c_star[0]) > 0):
            raise CeaError(f"CEA returned a non-physical chamber state at {pressure / 1e6:.3f} MPa.")
        if not bool(solution.converged):
            warnings.append(f"CEA reported no full convergence at {pressure / 1e6:.3f} MPa; chamber values were kept.")
        throat_index = 1 if int(solution.num_pts) > 1 else 0
        if throat_index == 0:
            warnings.append(
                f"No throat station at {pressure / 1e6:.3f} MPa; throat properties copied from the chamber."
            )
        chamber = _station(solution, 0)
        chamber["cstar"] = float(solution.c_star[0])
        throat = _station(solution, throat_index)
        _note_gamma_fallback(warnings, float(pressure), chamber)
        chambers.append(chamber)
        throats.append(throat)
    return chambers, throats, warnings


def _note_gamma_fallback(warnings: List[str], pressure: float, station: Mapping[str, Any]) -> None:
    """Record when nozzle γ was not the equilibrium isentropic exponent."""
    source = station.get("gammaSource") or "equilibrium"
    if source == "equilibrium":
        return
    raw = station.get("gammaEquilibrium")
    used = station.get("gamma")
    try:
        raw_text = f"{float(raw):.4f}"
    except (TypeError, ValueError):
        raw_text = "n/a"
    try:
        used_text = f"{float(used):.4f}"
    except (TypeError, ValueError):
        used_text = "n/a"
    if source == "frozen":
        detail = (
            f"using the frozen heat-capacity ratio cp/cv = {used_text} so nozzle γ stays above 1. "
            "γ_s can fall through 1 across a condensed-phase boundary, where the equilibrium "
            "heat capacity is dominated by latent heat."
        )
    else:
        detail = (
            f"frozen cp/cv was also unusable, so nozzle γ was set to {used_text}. "
            "The ideal-rocket relations need γ > 1."
        )
    warnings.append(
        f"Equilibrium isentropic exponent γ_s={raw_text} is not greater than 1 "
        f"at {pressure / 1e6:.3f} MPa; {detail}"
    )


class PressureTable:
    """Log-pressure table of chamber ballistics and throat transport."""

    def __init__(self, pressures: np.ndarray, columns: Mapping[str, np.ndarray], rho_theo: float,
                 equilibrium: str, initial_temperature: float, warnings: Sequence[str]):
        self.pressures = np.asarray(pressures, dtype=float)
        self.columns = {name: np.asarray(values, dtype=float) for name, values in columns.items()}
        self.rho_theo = float(rho_theo)
        self.equilibrium = equilibrium
        self.initial_temperature = float(initial_temperature)
        self.warnings = list(warnings)

    def interpolate(self, pressure: float) -> Dict[str, Any]:
        """Linear interpolation in ln(P). Pressures outside the grid are clamped."""
        requested = float(pressure)
        if not math.isfinite(requested) or requested <= 0:
            requested = float(self.pressures[0])
        lo = float(self.pressures[0])
        hi = float(self.pressures[-1])
        x = math.log(min(max(requested, lo), hi))
        xp = np.log(self.pressures)
        row: Dict[str, Any] = {"pressure": requested, "clampedPressure": min(max(requested, lo), hi)}
        for name, values in self.columns.items():
            row[name] = float(np.interp(x, xp, values))
        row["rhoTheo"] = self.rho_theo
        row["equilibrium"] = self.equilibrium
        row["initialTemperature"] = self.initial_temperature
        return row


def _column_matrix(chambers: Sequence[Mapping[str, float]],
                   throats: Sequence[Mapping[str, float]]) -> Dict[str, np.ndarray]:
    def col(rows: Sequence[Mapping[str, float]], key: str) -> np.ndarray:
        return np.array([float(row[key]) for row in rows], dtype=float)

    return {
        "tc": col(chambers, "tc"),
        "gamma": col(chambers, "gamma"),
        "gammaEquilibrium": col(chambers, "gammaEquilibrium"),
        "gammaFrozen": col(chambers, "gammaFrozen"),
        "molarMass": col(chambers, "molarMass"),
        "mixtureMolarMass": col(chambers, "mixtureMolarMass"),
        "cstar": col(chambers, "cstar"),
        "xH2O": col(chambers, "xH2O"),
        "yH2O": col(chambers, "yH2O"),
        "yOH": col(chambers, "yOH"),
        "xCO2": col(chambers, "xCO2"),
        "condensedMassFraction": col(chambers, "condensedMassFraction"),
        "chamberMu": col(chambers, "mu"),
        "chamberPr": col(chambers, "pr"),
        "chamberCp": col(chambers, "cp"),
        # Throat quantities are what Bartz / Evans actually evaluate.
        "mu": col(throats, "mu"),
        "pr": col(throats, "pr"),
        "cp": col(throats, "cp"),
        "throatTc": col(throats, "tc"),
        "throatXH2O": col(throats, "xH2O"),
        "throatYH2O": col(throats, "yH2O"),
        "throatYOH": col(throats, "yOH"),
        "throatXCO2": col(throats, "xCO2"),
        "throatCondensedMassFraction": col(throats, "condensedMassFraction"),
    }


def pressure_grid(pmin: float = DEFAULT_P_MIN, pmax: float = DEFAULT_P_MAX,
                  points: int = DEFAULT_POINTS) -> np.ndarray:
    """Log-spaced chamber pressures in pascal."""
    points = int(points)
    if points < 2:
        raise CeaError("The CEA pressure grid needs at least 2 points.")
    if not (math.isfinite(pmin) and math.isfinite(pmax) and pmax > pmin > 0):
        raise CeaError("CEA pressure limits must be positive and max must be above min.")
    return np.logspace(math.log10(pmin), math.log10(pmax), points)


def _recipe_options(recipe: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], float, str, float, float, int]:
    if not isinstance(recipe, Mapping):
        raise CeaError("CEA recipe must be a dictionary.")
    normalized = normalize_ingredients(recipe.get("ingredients") or [])
    t0 = float(recipe.get("initialTemperature", DEFAULT_T0) or DEFAULT_T0)
    # Motor grain temperature, set only while Enable Temperature Effects is on.
    from .temperatureEffects import grain_temperature_override
    override = grain_temperature_override()
    if override is not None:
        t0 = float(override)
    if not math.isfinite(t0) or t0 <= 0:
        raise CeaError("Initial reactant temperature must be a positive value in kelvin.")
    mode = str(recipe.get("equilibrium") or "shifting").strip().lower()
    if mode not in ("shifting", "frozen"):
        raise CeaError("Equilibrium mode must be 'shifting' or 'frozen'.")
    pmin = float(recipe.get("pressureMin", DEFAULT_P_MIN) or DEFAULT_P_MIN)
    pmax = float(recipe.get("pressureMax", DEFAULT_P_MAX) or DEFAULT_P_MAX)
    points = int(recipe.get("pressurePoints", DEFAULT_POINTS) or DEFAULT_POINTS)
    points = min(max(points, 4), 24)
    return normalized, t0, mode, pmin, pmax, points


def build_pressure_table(recipe: Mapping[str, Any]) -> PressureTable:
    """Return the cached CEA pressure table for a propellant recipe.

    The cache key is the normalized recipe, reactant temperature, equilibrium
    mode, and pressure grid. Repeated simulations of the same propellant do
    not call CEA again.
    """
    normalized, t0, mode, pmin, pmax, points = _recipe_options(recipe)
    solid_cp = mixture_solid_cp(recipe, normalized)
    key = _cache_key(normalized, t0, mode, pmin, pmax, points, solid_cp)
    cached = _TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    grid = pressure_grid(pmin, pmax, points)
    chambers, throats, warnings = _solve_grid(normalized, grid, t0, mode, solid_cp)
    try:
        rho = theoretical_density(normalized)
    except CeaError as exc:
        rho = float("nan")
        warnings.append(str(exc))
    table = PressureTable(grid, _column_matrix(chambers, throats), rho, mode, t0, warnings)
    _TABLE_CACHE[key] = table
    return table


def solve_at_pressure(recipe: Mapping[str, Any], pressure: float) -> Dict[str, Any]:
    """One direct CEA solve, not the interpolant. Used to check the pressure table."""
    normalized, t0, mode, _, _, _ = _recipe_options(recipe)
    pressures = np.array([float(pressure)], dtype=float)
    chambers, throats, warnings = _solve_grid(
        normalized, pressures, t0, mode, mixture_solid_cp(recipe, normalized)
    )
    row = dict(chambers[0])
    row["cstar"] = chambers[0]["cstar"]
    for name, value in throats[0].items():
        if name in ("mu", "pr", "cp"):
            row[name] = value
        else:
            row["throat" + name[0].upper() + name[1:]] = value
    row["throatYH2O"] = throats[0]["yH2O"]
    row["throatYOH"] = throats[0]["yOH"]
    row["throatXH2O"] = throats[0]["xH2O"]
    row["throatXCO2"] = throats[0]["xCO2"]
    row["mu"] = throats[0]["mu"]
    row["pr"] = throats[0]["pr"]
    row["cp"] = throats[0]["cp"]
    row["warnings"] = warnings
    try:
        row["rhoTheo"] = theoretical_density(normalized)
    except CeaError:
        row["rhoTheo"] = float("nan")
    return row


def cstar_efficiency(recipe: Optional[Mapping[str, Any]]) -> float:
    """Delivered c* / CEA c*. Non-positive values are treated as 1."""
    if not recipe:
        return 1.0
    try:
        efficiency = float(recipe.get("cstarEfficiency", 1.0) or 1.0)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(efficiency) or efficiency <= 0:
        return 1.0
    return efficiency


def evaluate(recipe: Mapping[str, Any], pressure: Optional[float] = None) -> Dict[str, Any]:
    """Interpolated CEA state at ``pressure`` (default 1000 psi), with c* efficiency applied."""
    table = build_pressure_table(recipe)
    row = table.interpolate(P_REF_PA if pressure is None else float(pressure))
    efficiency = cstar_efficiency(recipe)
    row["cstarIdeal"] = row["cstar"]
    row["cstar"] = row["cstarIdeal"] * efficiency
    row["cstarDelivered"] = row["cstar"]
    row["cstarEfficiency"] = efficiency
    row["warnings"] = list(table.warnings)
    return row


def _fmt(value: Any, digits: str, unit: str = "") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(number):
        return "n/a"
    return format(number, digits) + unit


def format_preview(row: Mapping[str, Any]) -> str:
    """Multi-line preview used by the propellant editor."""
    rho = row.get("rhoTheo")
    rho_text = _fmt(rho, ".1f", " kg/m³")
    header = (
        f"Tc {_fmt(row.get('tc'), '.1f', ' K')}    "
        f"γ {_fmt(row.get('gamma'), '.4f')}    "
        f"M {_fmt(row.get('molarMass'), '.2f', ' g/mol')}    "
        f"c* {_fmt(row.get('cstarDelivered', row.get('cstar')), '.1f', ' m/s')}    "
        f"ρ_theo {rho_text}"
    )
    chamber = (
        "Chamber  "
        f"X_H2O {_fmt(row.get('xH2O'), '.4f')}   "
        f"Y_H2O {_fmt(row.get('yH2O'), '.4f')}   "
        f"Y_OH {_fmt(row.get('yOH'), '.4g')}   "
        f"X_CO2 {_fmt(row.get('xCO2'), '.4f')}   "
        f"condensed {_fmt(100.0 * float(row.get('condensedMassFraction') or 0.0), '.2f', '%')}"
    )
    throat = (
        "Throat   "
        f"μ {_fmt(row.get('mu'), '.3e', ' Pa·s')}   "
        f"Pr {_fmt(row.get('pr'), '.4f')}   "
        f"cp {_fmt(row.get('cp'), '.1f', ' J/(kg·K)')}   "
        f"Y_H2O {_fmt(row.get('throatYH2O'), '.4f')}   "
        f"Y_OH {_fmt(row.get('throatYOH'), '.4g')}"
    )
    mode = str(row.get("equilibrium") or "shifting")
    t0 = _fmt(row.get("initialTemperature"), ".2f", " K")
    footer = f"{mode} equilibrium, T0 {t0}, gas-phase X, total-stream Y. c* includes the efficiency factor."
    lines = [header, chamber, throat, footer]
    for warning in row.get("warnings") or []:
        lines.append("Warning: " + str(warning))
    return "\n".join(lines)
