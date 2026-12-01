"""RCS single-throat nozzle detail drawings → full openMotor nozzle geometry.

Assembly drawings name a nozzle PN (e.g. 01770-5). The matching RCS
``Single-Throat Nozzles`` detail drawing gives the molded blank throat, exit,
cone angles, and cylindrical throat land. Dash numbers are drilled throats;
the cylindrical throat length after drilling is:

    L(D) = L0 − (D − D0)/2 · (1/tan α_div + 1/tan α_conv)

with half-angles α from the included cone angles on the drawing (30° → 15°,
120° → 60°, 90° → 45°).
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .drawings import _pdf_text, _parse_inch_token

INCH = 0.0254

# Filenames under erosion_fit_cache/nozzles/ (RCS store / Wayback mirrors).
_NOZZLE_PDF_BY_FAMILY: Dict[str, str] = {
    "01000": "rcs_01000_nozzle_dwg.pdf",
    "01050": "rcs_01050_nozzle_dwg.pdf",
    "01100": "rcs_01100_nozzle_dwg.pdf",
    "01450": "rcs_01450_nozzle_dwg.pdf",
    "01550": "rcs_01550_nozzle_dwg.pdf",
    "01650": "rcs_54mm_hybrid_nozzle__01650_.pdf",
    "01670": "rcs_01670_nozzle_dwg.pdf",
    "01770": "rcs_01770_nozzle_dwg.pdf",
    "01780": "75mm_hp_small_nozzle__01780_.pdf",
    "01800": "rcs_018003_nozzle_dwg.pdf",  # -3 variant sheet; base dims noted below
}

# Families that share blank geometry with a drawn family (assy PNs differ).
_FAMILY_ALIASES: Dict[str, str] = {
    "03035": "01770",  # 75 mm HP single-throat (same blank as 01770)
    "03040": "01800",  # 98 mm class
    "01850": "01800",
}

# Catalog / sibling fallbacks when no detail PDF is archived (RCS Single-Throat list).
# Angles are half-angles in degrees. throat_length_in is the molded land L0.
_CATALOG_FALLBACKS: Dict[str, Dict[str, Any]] = {
    # 29 mm F60/G80 family — dominant mid-power PN; sibling of 01450 (G45/F60)
    "01500": {
        "name": "F60/G80 29mm (catalog/sibling estimate)",
        "blank_throat_in": 0.180,
        "throat_length_in": 0.100,
        "exit_in": 0.438,
        "div_half_deg": 15.0,
        "conv_half_deg": 60.0,
        "source": "RCS catalog 29/38mm 0.180 throat + 01450 angle family",
    },
    "01250": {
        "name": "24/29mm small",
        "blank_throat_in": 0.099,
        "throat_length_in": 0.080,
        "exit_in": 0.313,
        "div_half_deg": 15.0,
        "conv_half_deg": 45.0,
        "source": "RCS catalog 24/29mm class estimate",
    },
    "01300": {
        "name": "29mm",
        "blank_throat_in": 0.125,
        "throat_length_in": 0.090,
        "exit_in": 0.313,
        "div_half_deg": 15.0,
        "conv_half_deg": 60.0,
        "source": "RCS catalog 29mm class estimate",
    },
    "01350": {
        "name": "29mm",
        "blank_throat_in": 0.141,
        "throat_length_in": 0.100,
        "exit_in": 0.375,
        "div_half_deg": 15.0,
        "conv_half_deg": 60.0,
        "source": "RCS catalog 29mm class estimate",
    },
    "01400": {
        "name": "29mm",
        "blank_throat_in": 0.141,
        "throat_length_in": 0.100,
        "exit_in": 0.438,
        "div_half_deg": 15.0,
        "conv_half_deg": 60.0,
        "source": "RCS catalog 29mm class estimate",
    },
    "01700": {
        "name": "54mm",
        "blank_throat_in": 0.455,
        "throat_length_in": 0.125,
        "exit_in": 1.250,
        "div_half_deg": 15.0,
        "conv_half_deg": 60.0,
        "source": "same blank class as 01670 HP 54mm (forum-linked sibling)",
    },
    "03000": {
        "name": "54mm liner-family nozzle",
        "blank_throat_in": 0.313,
        "throat_length_in": 0.080,
        "exit_in": 0.812,
        "div_half_deg": 15.0,
        "conv_half_deg": 45.0,
        "source": "RCS catalog 54mm 0.313 throat",
    },
}


@dataclass
class NozzleBlank:
    family: str
    name: str = ""
    blank_throat_in: Optional[float] = None
    throat_length_in: Optional[float] = None  # molded cylindrical land L0
    exit_in: Optional[float] = None
    div_half_deg: float = 15.0
    conv_half_deg: float = 60.0
    dash_throats: Dict[str, float] = field(default_factory=dict)  # "01770-5" → 0.719
    source: str = ""
    notes: List[str] = field(default_factory=list)

    def drilled_throat_length(self, throat_in: float) -> Optional[float]:
        """Cylindrical throat length after drilling to ``throat_in`` (inches)."""
        if self.blank_throat_in is None or self.throat_length_in is None:
            return None
        if throat_in <= 0:
            return None
        d0 = float(self.blank_throat_in)
        l0 = float(self.throat_length_in)
        if throat_in <= d0 + 1e-9:
            return max(0.0, l0)
        alpha_d = math.radians(float(self.div_half_deg))
        alpha_c = math.radians(float(self.conv_half_deg))
        if alpha_d <= 0 or alpha_c <= 0:
            return l0
        delta = (throat_in - d0) / 2.0 * (1.0 / math.tan(alpha_d) + 1.0 / math.tan(alpha_c))
        return max(0.0, l0 - delta)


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


def _family(pn: str) -> str:
    return pn.split("-")[0]


def parse_nozzle_detail_pdf(path: str, family_hint: Optional[str] = None) -> NozzleBlank:
    """Parse an RCS single-throat nozzle detail drawing PDF."""
    text = _pdf_text(path)
    fam = family_hint or ""
    m = re.search(r"\b(0\d{4})(?:-\d)?\b", text)
    # Prefer the title block PN (often appears near SCALE)
    m2 = re.search(r"(?m)^(0\d{4})\s*$", text)
    if m2:
        fam = m2.group(1)
    elif m and not fam:
        fam = m.group(1)

    blank = NozzleBlank(family=fam, source=os.path.basename(path))

    title = re.search(
        r"(?im)^((?:HIGH POWER|HP|.*)?\s*(?:SINGLE-THROAT\s*)?(?:\d+\s*MM\s*)?NOZZLE[^\n]*)",
        text,
    )
    if title:
        blank.name = re.sub(r"\s+", " ", title.group(1)).strip()

    # Dash drill table
    for cre in (_DASH_ROW_RE, _DASH_ROW_FLAT_RE):
        for dm in cre.finditer(text):
            pn = dm.group(1)
            thr = _parse_inch_token(dm.group(2))
            if 0.04 <= thr <= 2.5:
                blank.dash_throats[pn] = thr

    # Molded throat: prefer labeled "0.xxx DIA" near throat callouts; also Ø0.xxx
    throat_cands: List[float] = []
    for tm in re.finditer(rf"(?:Ø\s*|{_INCH}\s*DIA)", text):
        pass
    for tm in re.finditer(r"Ø\s*(0?\.\d+)", text):
        v = _parse_inch_token(tm.group(1))
        if 0.05 <= v <= 1.2:
            throat_cands.append(v)
    for tm in re.finditer(rf"{_INCH}\s*DIA", text):
        v = _parse_inch_token(tm.group(1))
        if 0.05 <= v <= 1.2:
            throat_cands.append(v)
    # Title-line molded sizes e.g. "1.750\" EXIT / .734\" THROAT"
    tm = re.search(rf"{_INCH}\s*\"?\s*THROAT", text, re.I)
    if tm:
        throat_cands.insert(0, _parse_inch_token(tm.group(1)))
    tm = re.search(rf"THROAT\s*/\s*{_INCH}|THROAT\s+{_INCH}", text, re.I)

    # Blank throat is the molded (smallest labeled) throat before dash drills —
    # typically the DIA callout that is <= min(dash) when dashes exist.
    if blank.dash_throats:
        dmin = min(blank.dash_throats.values())
        below = [v for v in throat_cands if v <= dmin + 1e-6]
        blank.blank_throat_in = max(below) if below else min(throat_cands) if throat_cands else None
        # If every DIA is larger (label noise), use min dash as proxy only for length math floor
        if blank.blank_throat_in is None and throat_cands:
            # pick closest below-or-equal to dmin among reasonable throats
            blank.blank_throat_in = min(throat_cands, key=lambda v: abs(v - dmin * 0.9))
    elif throat_cands:
        # molded-net nozzles (01800-3): explicit throat on title
        blank.blank_throat_in = throat_cands[0]

    # Special-case known blanks when parser ambiguity remains
    known_blank = {
        "01770": 0.685,
        "01780": 0.485,
        "01670": 0.455,
        "01650": 0.313,
        "01550": 0.291,
        "01450": 0.141,
        "01100": 0.086,
        "01000": 0.064,
        "01050": 0.120,
        "01800": 0.734,  # from -3 sheet title; large 1.000 blank not on this sheet
    }
    if fam in known_blank:
        blank.blank_throat_in = known_blank[fam]

    # Throat land length in parentheses, e.g. (0.188)
    lens = [_parse_inch_token(x) for x in _PAREN_LEN_RE.findall(text)]
    lens = [v for v in lens if 0.02 <= v <= 0.5]
    if lens:
        # Prefer the value nearest typical land sizes
        blank.throat_length_in = min(lens, key=lambda v: abs(v - 0.12))
    known_l0 = {
        "01770": 0.188,
        "01780": 0.063,
        "01670": 0.125,
        "01650": 0.063,
        "01550": 0.063,
        "01450": 0.110,
        "01100": 0.250,
        "01800": 0.061,
    }
    if fam in known_l0:
        blank.throat_length_in = known_l0[fam]
    if fam == "01000" and blank.throat_length_in is None:
        blank.throat_length_in = 0.050  # short land; not called out on sheet
        blank.notes.append("01000 L0 estimated (no parenthetical land on drawing)")
    if fam == "01050" and blank.throat_length_in is None:
        blank.throat_length_in = 0.050
        blank.notes.append("01050 L0 estimated (no parenthetical land on drawing)")

    # Angles: included → half
    angs = [float(a) for a in _ANGLE_RE.findall(text)]
    # also "120°" without special char already in _ANGLE_RE; "90.0°"; "30°"
    if any(abs(a - 30.0) < 0.2 or abs(a - 30.8) < 0.2 for a in angs):
        blank.div_half_deg = 15.0
    if any(abs(a - 120.0) < 0.2 for a in angs):
        blank.conv_half_deg = 60.0
    elif any(abs(a - 90.0) < 0.2 for a in angs):
        blank.conv_half_deg = 45.0

    # Exit diameter
    for pat, val in _EXIT_CANDIDATES:
        if re.search(pat, text, re.I):
            blank.exit_in = val
            break
    known_exit = {
        "01770": 1.875,
        "01780": 1.250,
        "01670": 1.250,
        "01650": 0.812,
        "01550": 0.688,
        "01450": 0.313,
        "01100": 0.190,
        "01000": 0.188,
        "01050": 0.272,
        "01800": 1.750,  # -3 sheet; full-size 01800 often 2.737 — see apply()
    }
    if fam in known_exit:
        blank.exit_in = known_exit[fam]

    # Title exit override e.g. 1.750" EXIT
    em = re.search(rf"{_INCH}\s*\"?\s*EXIT", text, re.I)
    if em:
        blank.exit_in = _parse_inch_token(em.group(1))

    return blank


def load_nozzle_library(cache_dir: str) -> Dict[str, NozzleBlank]:
    """Parse all cached nozzle detail PDFs, keyed by family PN."""
    lib: Dict[str, NozzleBlank] = {}
    if not os.path.isdir(cache_dir):
        return lib
    for fam, fn in _NOZZLE_PDF_BY_FAMILY.items():
        path = os.path.join(cache_dir, fn)
        if not os.path.isfile(path):
            continue
        try:
            blank = parse_nozzle_detail_pdf(path, family_hint=fam)
            blank.family = fam
            lib[fam] = blank
        except Exception as e:  # noqa: BLE001
            lib[fam] = NozzleBlank(family=fam, source=fn, notes=[f"parse failed: {e}"])
    # Fallbacks for undrawn families
    for fam, meta in _CATALOG_FALLBACKS.items():
        if fam in lib:
            continue
        lib[fam] = NozzleBlank(
            family=fam,
            name=str(meta["name"]),
            blank_throat_in=float(meta["blank_throat_in"]),
            throat_length_in=float(meta["throat_length_in"]),
            exit_in=float(meta["exit_in"]),
            div_half_deg=float(meta["div_half_deg"]),
            conv_half_deg=float(meta["conv_half_deg"]),
            source=str(meta["source"]),
            notes=["catalog/sibling fallback — no archived detail PDF"],
        )
    return lib


def resolve_family(pn: Optional[str]) -> Optional[str]:
    if not pn:
        return None
    fam = _family(pn)
    return _FAMILY_ALIASES.get(fam, fam)


def apply_nozzle_detail(
    nozzle: Dict[str, Any],
    lib: Dict[str, NozzleBlank],
    *,
    prefer_drawing_exit: bool = True,
) -> Tuple[Dict[str, Any], List[str]]:
    """Fill exit, angles, throat_length from the nozzle PN's detail drawing."""
    notes: List[str] = []
    out = dict(nozzle)
    pn = out.get("part_number")
    fam = resolve_family(pn if isinstance(pn, str) else None)
    if not fam or fam not in lib:
        return out, notes

    blank = lib[fam]
    notes.append(f"nozzle detail family {fam} from {blank.source or blank.name}")

    # Resolve throat from dash table if assembly left it blank
    if out.get("throat_in") is None and isinstance(pn, str) and pn in blank.dash_throats:
        out["throat_in"] = blank.dash_throats[pn]
        notes.append(f"throat_in from dash table {pn}={blank.dash_throats[pn]}")

    if prefer_drawing_exit and blank.exit_in is not None:
        # 01800 full-size motors often use the 2.737 exit blank; -3 sheet is 1.750.
        if fam == "01800" and isinstance(pn, str) and not pn.endswith("-3"):
            out["exit_in"] = 2.737
            notes.append("01800 exit 2.737 (full-size catalog blank; -3 sheet is 1.750)")
        else:
            out["exit_in"] = blank.exit_in
    elif out.get("exit_in") is None and blank.exit_in is not None:
        out["exit_in"] = blank.exit_in

    out["div_half_deg"] = blank.div_half_deg
    out["conv_half_deg"] = blank.conv_half_deg
    out["blank_throat_in"] = blank.blank_throat_in

    throat = out.get("throat_in")
    if throat is not None and blank.throat_length_in is not None:
        lt = blank.drilled_throat_length(float(throat))
        if lt is not None:
            out["throat_length_in"] = round(lt, 4)
            notes.append(
                f"throat_length_in={out['throat_length_in']} from L0={blank.throat_length_in} "
                f"D0={blank.blank_throat_in} drilled {throat} "
                f"(div={blank.div_half_deg}° conv={blank.conv_half_deg}° half)"
            )
    elif blank.throat_length_in is not None and out.get("throat_length_in") is None:
        out["throat_length_in"] = blank.throat_length_in
        notes.append(f"throat_length_in=blank land {blank.throat_length_in} (no drill delta)")

    out["nozzle_pdf"] = blank.source
    notes.extend(blank.notes)
    return out, notes


def dump_library_json(lib: Dict[str, NozzleBlank], path: str) -> None:
    payload = {k: asdict(v) for k, v in sorted(lib.items())}
    # attach computed sample lengths for common drills
    for fam, blank in lib.items():
        samples = {}
        for pn, thr in sorted(blank.dash_throats.items()):
            samples[pn] = {
                "throat_in": thr,
                "throat_length_in": blank.drilled_throat_length(thr),
            }
        payload[fam]["drill_samples"] = samples
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
