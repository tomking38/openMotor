"""RCS single-throat nozzle detail drawings → full openMotor nozzle geometry.

Assembly drawings name a nozzle PN (e.g. 01770-5). The matching RCS
``Single-Throat Nozzles`` detail drawing gives the molded blank throat, exit,
cone angles, cylindrical throat land ``L0``, and — when the inlet is blended —
the converging fillet radius ``R``. Dash numbers are drilled throats.

Drilling opens the throat, so the cylindrical land lengthens (the divergent
cone and the convergent inlet are cut back):

    Δr = (d_drilled - d_blank) / 2
    L_new = L0 + ΔL_div + ΔL_conv          when d_drilled > d_blank
    L_new = L0                             when d_drilled <= d_blank

    ΔL_div = Δr / tan(α_div)

    inlet fillet R:
        Δr_tan = R * (1 - cos(α_conv))
        ΔL_conv = sqrt(R² - (R - Δr)²)                         if Δr <= Δr_tan
        ΔL_conv = R*sin(α_conv) + (Δr - Δr_tan) / tan(α_conv)  otherwise
    sharp inlet (no R):
        ΔL_conv = Δr / tan(α_conv)

Half-angles α come from the drawing (30° included → 15°, 120° → 60°,
90° → 45°). Drawings that do not dimension the land (``01000``, ``01050``,
``01800``, ``ISP12-500``, ``ISP28-601901``) have ``L0 = None`` and
``drilled_throat_length`` returns None.

Blank dimensions below are the verified reads of the 21 RCS single-throat
drawings (not catalog estimates).
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .drawings import _parse_inch_token, _pdf_text

INCH = 0.0254

# Candidate filenames under erosion_fit_cache/nozzles/. The first hit is used.
# Report names are listed first; older cache names are kept so a local mirror
# still contributes its dash-drill table.
_PDF_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "01000": ("rcs-01000_nozzle_1724872239603.pdf", "rcs_01000_nozzle_dwg.pdf"),
    "01050": ("rcs_01050_nozzle_dwg.pdf",),
    "01100": ("rcs_01100_nozzle_1724872425261.pdf", "rcs_01100_nozzle_dwg.pdf"),
    "01150": ("rcs_01150_nozzle_dwg.pdf",),
    "01250": ("rcs_01250_nozzle_dwg.pdf",),
    "01300": ("rcs_01300_nozzle_dwg.pdf",),
    "01350": ("rcs_01350_nozzle_dwg.pdf",),
    "01400": ("rcs_01400_nozzle_dwg_1746116462493.pdf",),
    "01450": ("rcs_01450_nozzle_dwg.pdf",),
    "01500": ("rcs_01500_nozzle_dwg_1723678699691.pdf",),
    "01550": ("29mm_l2_hp_nozzle_01550_d_1712939381457.pdf", "rcs_01550_nozzle_dwg.pdf"),
    "01600": ("rcs_01600_nozzle_dwg.pdf",),
    "01650": ("rcs_54mm_hybrid_nozzle__01650_.pdf",),
    "01670": ("rcs_01670_nozzle_dwg.pdf",),
    "01770": ("rcs_01770_nozzle_dwg.pdf",),
    "01780": ("75mm_hp_small_nozzle__01780_.pdf",),
    "01800": ("rcs_01800_nozzle_dwg.pdf",),
    "018003": ("rcs_018003_nozzle_dwg.pdf",),
    "01880": ("rcs_01880_nozzle_dwg.pdf",),
    "ISP12-500": ("rcs-isp12-500_nozzle_b_1629555910138.pdf",),
    "ISP28-601901": ("38mm_large_throat_molded_nozzle_isp28-601901__1634249640427.pdf",),
}

# Assembly PNs that share a drawn blank. 03040 / 01850 are not aliased: the
# enlarged 98 mm blank (2.737 in exit) is drawing 01880, and the base 01800
# drawing is a different, smaller nozzle.
_FAMILY_ALIASES: Dict[str, str] = {
    "03035": "01770",  # 75 mm HP single-throat (same blank as 01770)
}

# Verified blank geometry. throat_length_in is None when the drawing does not
# dimension the land. inlet_radius_in is None for a sharp converging corner.
# Angles are half-angles in degrees.
_VERIFIED_BLANKS: Dict[str, Dict[str, Any]] = {
    "01000": {
        "name": "D8 NOZZLE",
        "blank_throat_in": 0.064,
        "throat_length_in": None,
        "exit_in": 0.188,
        "div_half_deg": 15.0,
        "conv_half_deg": 45.0,
        "inlet_radius_in": None,
        "drawing": "rcs-01000_nozzle_1724872239603.pdf",
    },
    "01050": {
        "name": "D21 NOZZLE",
        "blank_throat_in": 0.12,
        "throat_length_in": None,
        "exit_in": 0.272,
        "div_half_deg": 15.0,
        "conv_half_deg": 45.0,
        "inlet_radius_in": None,
        "drawing": "rcs_01050_nozzle_dwg.pdf",
    },
    "01100": {
        "name": "E6/E15 .808 NOZZLE",
        "blank_throat_in": 0.086,
        "throat_length_in": 0.25,
        "exit_in": 0.19,
        "div_half_deg": 15.4,
        "conv_half_deg": 45.0,
        "inlet_radius_in": None,
        "drawing": "rcs_01100_nozzle_1724872425261.pdf",
    },
    "01150": {
        "name": "E15/E28 .808 NOZZLE",
        "blank_throat_in": 0.104,
        "throat_length_in": 0.18,
        "exit_in": 0.25,
        "div_half_deg": 15.25,
        "conv_half_deg": 45.0,
        "inlet_radius_in": None,
        "drawing": "rcs_01150_nozzle_dwg.pdf",
    },
    "01250": {
        "name": "E6/E15 .865 NOZZLE",
        "blank_throat_in": 0.086,
        "throat_length_in": 0.25,
        "exit_in": 0.19,
        "div_half_deg": 15.4,
        "conv_half_deg": 45.0,
        "inlet_radius_in": None,
        "drawing": "rcs_01250_nozzle_dwg.pdf",
    },
    "01300": {
        "name": "E15/E28 .865 NOZZLE",
        "blank_throat_in": 0.104,
        "throat_length_in": 0.18,
        "exit_in": 0.25,
        "div_half_deg": 15.25,
        "conv_half_deg": 45.0,
        "inlet_radius_in": None,
        "drawing": "rcs_01300_nozzle_dwg.pdf",
    },
    "01350": {
        "name": "E30/E50 .865 NOZZLE",
        "blank_throat_in": 0.141,
        "throat_length_in": 0.14,
        "exit_in": 0.313,
        "div_half_deg": 15.0,
        "conv_half_deg": 45.0,
        "inlet_radius_in": None,
        "drawing": "rcs_01350_nozzle_dwg.pdf",
    },
    "01400": {
        "name": "F10/F30 NOZZLE",
        "blank_throat_in": 0.104,
        "throat_length_in": 0.076,
        "exit_in": 0.25,
        "div_half_deg": 15.0,
        "conv_half_deg": 60.0,
        "inlet_radius_in": 0.5,
        "drawing": "rcs_01400_nozzle_dwg_1746116462493.pdf",
    },
    "01450": {
        "name": "G45/F60 NOZZLE",
        "blank_throat_in": 0.141,
        "throat_length_in": 0.11,
        "exit_in": 0.313,
        "div_half_deg": 15.0,
        "conv_half_deg": 60.0,
        "inlet_radius_in": 0.375,
        "drawing": "rcs_01450_nozzle_dwg.pdf",
    },
    "01500": {
        "name": "F60/G80 NOZZLE",
        "blank_throat_in": 0.18,
        "throat_length_in": 0.033,
        "exit_in": 0.438,
        "div_half_deg": 15.0,
        "conv_half_deg": 60.0,
        "inlet_radius_in": 0.25,
        "drawing": "rcs_01500_nozzle_dwg_1723678699691.pdf",
    },
    "01550": {
        "name": '"L2" NEW STYLE NOZZLE',
        "blank_throat_in": 0.291,
        "throat_length_in": 0.063,
        "exit_in": 0.688,
        "div_half_deg": 15.0,
        "conv_half_deg": 45.0,
        "inlet_radius_in": None,
        "drawing": "29mm_l2_hp_nozzle_01550_d_1712939381457.pdf",
    },
    "01600": {
        "name": "H & I 38MM SINGLE USE",
        "blank_throat_in": 0.137,
        "throat_length_in": 0.13,
        "exit_in": 0.289,
        "div_half_deg": 15.0,
        "conv_half_deg": 45.0,
        "inlet_radius_in": None,
        "drawing": "rcs_01600_nozzle_dwg.pdf",
    },
    "01650": {
        "name": "54MM HYBRID NOZZLE",
        "blank_throat_in": 0.313,
        "throat_length_in": 0.063,
        "exit_in": 0.812,
        "div_half_deg": 15.0,
        "conv_half_deg": 45.0,
        "inlet_radius_in": None,
        "drawing": "rcs_54mm_hybrid_nozzle__01650_.pdf",
    },
    "01670": {
        "name": "54MM HP NOZZLE",
        "blank_throat_in": 0.455,
        "throat_length_in": 0.125,
        "exit_in": 1.25,
        "div_half_deg": 15.0,
        "conv_half_deg": 60.0,
        "inlet_radius_in": 0.375,
        "drawing": "rcs_01670_nozzle_dwg.pdf",
    },
    "01770": {
        "name": "HIGH POWER 75MM NOZZLE",
        "blank_throat_in": 0.685,
        "throat_length_in": 0.188,
        "exit_in": 1.875,
        "div_half_deg": 15.0,
        "conv_half_deg": 60.0,
        "inlet_radius_in": 0.563,
        "drawing": "rcs_01770_nozzle_dwg.pdf",
    },
    "01780": {
        "name": "HIGH POWER SINGLE-THROAT 75MM NOZZLE, SMALL",
        "blank_throat_in": 0.485,
        "throat_length_in": 0.063,
        "exit_in": 1.25,
        "div_half_deg": 15.0,
        "conv_half_deg": 60.0,
        "inlet_radius_in": 0.375,
        "drawing": "75mm_hp_small_nozzle__01780_.pdf",
    },
    "01800": {
        "name": "KLMN 98MM NOZZLE",
        "blank_throat_in": 0.344,
        "throat_length_in": None,
        "exit_in": 0.9,
        "div_half_deg": 15.0,
        "conv_half_deg": 45.0,
        "inlet_radius_in": None,
        "drawing": "rcs_01800_nozzle_dwg.pdf",
    },
    "018003": {
        "name": 'KLMN MOLDED NOZZLE, 1.750" EXIT / .734" THROAT',
        "blank_throat_in": 0.734,
        "throat_length_in": 0.061,
        "exit_in": 1.75,
        "div_half_deg": 15.0,
        "conv_half_deg": 60.0,
        "inlet_radius_in": 0.25,
        "drawing": "rcs_018003_nozzle_dwg.pdf",
    },
    "01880": {
        "name": 'NOZZLE, MOLDED, 98MM ENLARGED, 1" THROAT',
        "blank_throat_in": 1.0,
        "throat_length_in": 0.063,
        "exit_in": 2.737,
        "div_half_deg": 15.0,
        "conv_half_deg": 60.0,
        "inlet_radius_in": 0.5,
        "drawing": "rcs_01880_nozzle_dwg.pdf",
    },
    "ISP12-500": {
        "name": '54MM NOZZLE 1.870" OD x .192" THROAT',
        "blank_throat_in": 0.192,
        "throat_length_in": None,
        "exit_in": 0.5,
        "div_half_deg": 15.0,
        "conv_half_deg": 45.0,
        "inlet_radius_in": None,
        "drawing": "rcs-isp12-500_nozzle_b_1629555910138.pdf",
    },
    "ISP28-601901": {
        "name": "38MM LARGE THROAT PHENOLIC NOZZLE",
        "blank_throat_in": 0.375,
        "throat_length_in": None,
        "exit_in": 0.75,
        "div_half_deg": 15.0,
        "conv_half_deg": 45.0,
        "inlet_radius_in": None,
        "drawing": "38mm_large_throat_molded_nozzle_isp28-601901__1634249640427.pdf",
    },
}


def converging_land_growth(
    delta_r: float,
    conv_half_deg: float,
    inlet_radius_in: Optional[float],
) -> float:
    """Axial land growth on the converging side for a radial opening ``delta_r``.

    ``conv_half_deg`` is the converging half-angle in degrees. ``inlet_radius_in``
    is the drawing fillet radius; None or 0 is a sharp cone.
    """
    alpha = math.radians(float(conv_half_deg))
    tan_alpha = math.tan(alpha)
    if tan_alpha <= 0.0:
        raise ValueError(f"converging half-angle must be in (0, 90) degrees, got {conv_half_deg}")
    radius = None if inlet_radius_in is None else float(inlet_radius_in)
    if radius is not None and radius > 0.0:
        delta_r_tan = radius * (1.0 - math.cos(alpha))
        if delta_r <= delta_r_tan:
            return math.sqrt(max(0.0, radius * radius - (radius - delta_r) ** 2))
        return radius * math.sin(alpha) + (delta_r - delta_r_tan) / tan_alpha
    return delta_r / tan_alpha


@dataclass
class NozzleBlank:
    family: str
    name: str = ""
    blank_throat_in: Optional[float] = None
    throat_length_in: Optional[float] = None  # molded cylindrical land L0
    exit_in: Optional[float] = None
    div_half_deg: float = 15.0
    conv_half_deg: float = 60.0
    inlet_radius_in: Optional[float] = None  # converging fillet; None = sharp
    dash_throats: Dict[str, float] = field(default_factory=dict)  # "01770-5" → 0.719
    source: str = ""
    notes: List[str] = field(default_factory=list)

    def drilled_throat_length(self, throat_in: float) -> Optional[float]:
        """Cylindrical throat length after drilling to ``throat_in`` (inches).

        Returns ``L0`` when the drill is no larger than the blank throat.
        Returns None when ``L0`` is not dimensioned, the blank throat is
        unknown, or ``throat_in`` is not a positive diameter.
        """
        if self.blank_throat_in is None or self.throat_length_in is None:
            return None
        if throat_in is None or float(throat_in) <= 0.0:
            return None
        d0 = float(self.blank_throat_in)
        l0 = float(self.throat_length_in)
        drilled = float(throat_in)
        if drilled <= d0 + 1e-9:
            return l0
        delta_r = (drilled - d0) / 2.0
        tan_div = math.tan(math.radians(float(self.div_half_deg)))
        if tan_div <= 0.0:
            return None
        try:
            delta_l_conv = converging_land_growth(delta_r, self.conv_half_deg, self.inlet_radius_in)
        except ValueError:
            return None
        return l0 + delta_r / tan_div + delta_l_conv


def blank_from_verified(drawing_id: str) -> NozzleBlank:
    """Copy one verified drawing into a :class:`NozzleBlank`."""
    spec = _VERIFIED_BLANKS[drawing_id]
    notes: List[str] = []
    if spec["throat_length_in"] is None:
        notes.append(f"{drawing_id} L0 is not dimensioned on the drawing")
    return NozzleBlank(
        family=drawing_id,
        name=str(spec["name"]),
        blank_throat_in=spec["blank_throat_in"],
        throat_length_in=spec["throat_length_in"],
        exit_in=spec["exit_in"],
        div_half_deg=float(spec["div_half_deg"]),
        conv_half_deg=float(spec["conv_half_deg"]),
        inlet_radius_in=spec["inlet_radius_in"],
        source=str(spec["drawing"]),
        notes=notes,
    )


def verified_blank(pn: Optional[str]) -> Optional[NozzleBlank]:
    """Verified blank for an assembly part number or drawing id, if we have one."""
    fam = resolve_family(pn)
    if fam not in _VERIFIED_BLANKS:
        return None
    return blank_from_verified(fam)


def _apply_verified(blank: NozzleBlank, drawing_id: str) -> None:
    """Overwrite parsed dimensions with the verified drawing, keeping dash drills."""
    spec = blank_from_verified(drawing_id)
    dashes = dict(blank.dash_throats)
    source = blank.source or spec.source
    extra = [n for n in blank.notes if n not in spec.notes]
    blank.family = spec.family
    blank.name = spec.name
    blank.blank_throat_in = spec.blank_throat_in
    blank.throat_length_in = spec.throat_length_in
    blank.exit_in = spec.exit_in
    blank.div_half_deg = spec.div_half_deg
    blank.conv_half_deg = spec.conv_half_deg
    blank.inlet_radius_in = spec.inlet_radius_in
    blank.dash_throats = dashes
    blank.source = source
    blank.notes = spec.notes + extra


_INCH = r"(\.?[0-9]+(?:\.[0-9]+)?)"
_DASH_ROW_RE = re.compile(
    rf"\b(0\d{{4}}-\d)\s*\n\s*NOZZLE\s+DRILLED\s+{_INCH}\s*\"?",
    re.I,
)
_DASH_ROW_FLAT_RE = re.compile(
    rf"\b(0\d{{4}}-\d)\s+NOZZLE\s+DRILLED\s+{_INCH}\s*\"?",
    re.I,
)
_PAREN_LEN_RE = re.compile(r"\(\s*(0?\.\d+)\s*\)")
_ANGLE_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*°")
_EXIT_CANDIDATES = [
    (r"\b2\.737\s*DIA\b", 2.737),
    (r"\b1\.875\s*DIA\b", 1.875),
    (r"\b1\.750\s*DIA\b", 1.750),
    (r"Ø\s*1\.750\b", 1.750),
    (r"\b1\.250\s*DIA\b", 1.250),
    (r"Ø\s*1\.250\b", 1.250),
    (r"\b0\.688\s*DIA\b", 0.688),
    (r"\b0\.313\s*DIA\b", 0.313),
    (r"\b0\.188\s*DIA\b", 0.188),
    (r"\.19\s*DIA\b", 0.190),
]


def resolve_family(pn: Optional[str]) -> Optional[str]:
    """Map an assembly nozzle PN to a verified drawing id.

    The molded 01800-3 sheet (1.750 in exit / 0.734 in throat, inlet R 0.25)
    is drawing ``018003``. Drills of that blank — ``01800-3``, ``01800-3M``,
    ``01800-4(M)``, ``01800M-1``, and the other molded suffixes — resolve
    there. Base ``01800``, ``01800-1``, and ``01800-2`` stay on drawing
    ``01800``, whose land length is not dimensioned.
    """
    if not pn:
        return None
    token = str(pn).strip().upper().replace(" ", "")
    if token.startswith("01800") and ("-3" in token or "M" in token):
        return "018003"
    if token.startswith("01880"):
        return "01880"
    if token.startswith("ISP12"):
        return "ISP12-500"
    if token.startswith("ISP28"):
        return "ISP28-601901"
    fam = token.split("-")[0].split("(")[0]
    return _FAMILY_ALIASES.get(fam, fam)


def _detect_family(text: str, family_hint: Optional[str]) -> str:
    """Prefer an explicit hint, then the molded 01800-3 title, then the title block."""
    if family_hint:
        hinted = family_hint if family_hint in _VERIFIED_BLANKS else resolve_family(family_hint)
        if hinted in _VERIFIED_BLANKS:
            return hinted
    if re.search(r"01800\s*-\s*3|018003", text, re.I) or re.search(
        r"1\.750\s*\"?\s*EXIT\s*/\s*\.734", text, re.I
    ):
        return "018003"
    if re.search(r"\bISP12-500\b", text, re.I):
        return "ISP12-500"
    if re.search(r"\bISP28-601901\b", text, re.I):
        return "ISP28-601901"
    fam = family_hint or ""
    m2 = re.search(r"(?m)^(0\d{4})\s*$", text)
    m = re.search(r"\b(0\d{4})(?:-\d)?\b", text)
    if m2:
        fam = m2.group(1)
    elif m and not fam:
        fam = m.group(1)
    resolved = resolve_family(fam) if fam else None
    return resolved or fam


def parse_nozzle_detail_pdf(path: str, family_hint: Optional[str] = None) -> NozzleBlank:
    """Parse an RCS single-throat nozzle detail drawing PDF.

    Dimensions for the 21 verified drawings come from ``_VERIFIED_BLANKS``.
    The PDF is still read for the dash-drill table.
    """
    text = _pdf_text(path)
    fam = _detect_family(text, family_hint)
    blank = NozzleBlank(family=fam, source=os.path.basename(path))

    title = re.search(
        r"(?im)^((?:HIGH POWER|HP|.*)?\s*(?:SINGLE-THROAT\s*)?(?:\d+\s*MM\s*)?NOZZLE[^\n]*)",
        text,
    )
    if title:
        blank.name = re.sub(r"\s+", " ", title.group(1)).strip()

    for cre in (_DASH_ROW_RE, _DASH_ROW_FLAT_RE):
        for dm in cre.finditer(text):
            pn = dm.group(1)
            thr = _parse_inch_token(dm.group(2))
            if 0.04 <= thr <= 2.5:
                blank.dash_throats[pn] = thr

    if fam in _VERIFIED_BLANKS:
        _apply_verified(blank, fam)
        return blank

    # Unknown drawing: keep the text heuristics. Do not invent an undimensioned land.
    throat_cands: List[float] = []
    for tm in re.finditer(r"Ø\s*(0?\.\d+)", text):
        v = _parse_inch_token(tm.group(1))
        if 0.05 <= v <= 1.2:
            throat_cands.append(v)
    for tm in re.finditer(rf"{_INCH}\s*DIA", text):
        v = _parse_inch_token(tm.group(1))
        if 0.05 <= v <= 1.2:
            throat_cands.append(v)
    tm = re.search(rf"{_INCH}\s*\"?\s*THROAT", text, re.I)
    if tm:
        throat_cands.insert(0, _parse_inch_token(tm.group(1)))

    if blank.dash_throats:
        dmin = min(blank.dash_throats.values())
        below = [v for v in throat_cands if v <= dmin + 1e-6]
        blank.blank_throat_in = max(below) if below else min(throat_cands) if throat_cands else None
        if blank.blank_throat_in is None and throat_cands:
            blank.blank_throat_in = min(throat_cands, key=lambda v: abs(v - dmin * 0.9))
    elif throat_cands:
        blank.blank_throat_in = throat_cands[0]

    lens = [_parse_inch_token(x) for x in _PAREN_LEN_RE.findall(text)]
    lens = [v for v in lens if 0.02 <= v <= 0.5]
    if lens:
        blank.throat_length_in = min(lens, key=lambda v: abs(v - 0.12))

    angs = [float(a) for a in _ANGLE_RE.findall(text)]
    if any(abs(a - 30.0) < 0.2 or abs(a - 30.8) < 0.2 for a in angs):
        blank.div_half_deg = 15.0
    if any(abs(a - 120.0) < 0.2 for a in angs):
        blank.conv_half_deg = 60.0
    elif any(abs(a - 90.0) < 0.2 for a in angs):
        blank.conv_half_deg = 45.0

    for pat, val in _EXIT_CANDIDATES:
        if re.search(pat, text, re.I):
            blank.exit_in = val
            break
    em = re.search(rf"{_INCH}\s*\"?\s*EXIT", text, re.I)
    if em:
        blank.exit_in = _parse_inch_token(em.group(1))

    return blank


def _cached_pdf(cache_dir: str, drawing_id: str) -> Optional[str]:
    for name in _PDF_CANDIDATES.get(drawing_id, ()):
        path = os.path.join(cache_dir, name)
        if os.path.isfile(path):
            return path
    return None


def load_nozzle_library(cache_dir: str) -> Dict[str, NozzleBlank]:
    """Verified blanks for every RCS drawing, plus dash tables from cached PDFs."""
    lib: Dict[str, NozzleBlank] = {drawing_id: blank_from_verified(drawing_id) for drawing_id in _VERIFIED_BLANKS}
    if not cache_dir or not os.path.isdir(cache_dir):
        return lib
    for drawing_id in _VERIFIED_BLANKS:
        path = _cached_pdf(cache_dir, drawing_id)
        if path is None:
            continue
        try:
            parsed = parse_nozzle_detail_pdf(path, family_hint=drawing_id)
        except Exception as e:  # noqa: BLE001
            lib[drawing_id].notes.append(f"parse failed: {e}")
            continue
        if parsed.dash_throats:
            lib[drawing_id].dash_throats.update(parsed.dash_throats)
        lib[drawing_id].notes.append(f"dash table read from {os.path.basename(path)}")
    return lib


def apply_nozzle_detail(
    nozzle: Dict[str, Any],
    lib: Dict[str, NozzleBlank],
    *,
    prefer_drawing_exit: bool = True,
) -> Tuple[Dict[str, Any], List[str]]:
    """Fill exit, angles, inlet radius, and throat length from the nozzle PN."""
    notes: List[str] = []
    out = dict(nozzle)
    pn = out.get("part_number")
    fam = resolve_family(pn if isinstance(pn, str) else None)
    if not fam or fam not in lib:
        return out, notes

    blank = lib[fam]
    notes.append(f"nozzle detail family {fam} from {blank.source or blank.name}")

    if out.get("throat_in") is None and isinstance(pn, str) and pn in blank.dash_throats:
        out["throat_in"] = blank.dash_throats[pn]
        notes.append(f"throat_in from dash table {pn}={blank.dash_throats[pn]}")

    if prefer_drawing_exit and blank.exit_in is not None:
        out["exit_in"] = blank.exit_in
    elif out.get("exit_in") is None and blank.exit_in is not None:
        out["exit_in"] = blank.exit_in

    out["div_half_deg"] = blank.div_half_deg
    out["conv_half_deg"] = blank.conv_half_deg
    out["blank_throat_in"] = blank.blank_throat_in
    out["inlet_radius_in"] = blank.inlet_radius_in

    throat = out.get("throat_in")
    if blank.throat_length_in is None:
        out["throat_length_in"] = None
        notes.append(f"{fam} L0 is not dimensioned; throat_length_in left unset")
    elif throat is not None:
        lt = blank.drilled_throat_length(float(throat))
        if lt is not None:
            out["throat_length_in"] = round(lt, 4)
            inlet = (
                f"inlet R={blank.inlet_radius_in}"
                if blank.inlet_radius_in
                else "sharp inlet"
            )
            notes.append(
                f"throat_length_in={out['throat_length_in']} from L0={blank.throat_length_in} "
                f"D0={blank.blank_throat_in} drilled {throat} "
                f"(div={blank.div_half_deg}° conv={blank.conv_half_deg}° half, {inlet})"
            )
    elif out.get("throat_length_in") is None:
        out["throat_length_in"] = blank.throat_length_in
        notes.append(f"throat_length_in=blank land {blank.throat_length_in} (no drill delta)")

    out["nozzle_pdf"] = blank.source
    notes.extend(blank.notes)
    return out, notes


def dump_library_json(lib: Dict[str, NozzleBlank], path: str) -> None:
    payload = {k: asdict(v) for k, v in sorted(lib.items())}
    for fam, blank in lib.items():
        samples = {}
        for pn, thr in sorted(blank.dash_throats.items()):
            length = blank.drilled_throat_length(thr)
            samples[pn] = {
                "throat_in": thr,
                "throat_length_in": None if length is None else round(length, 4),
            }
        payload[fam]["drill_samples"] = samples
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
