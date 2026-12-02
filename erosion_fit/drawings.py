"""Download and parse AeroTech / RCS assembly & nozzle drawings.

Live cloudfront hosts often fail from some networks; Wayback Machine mirrors of the
RCS store / customersite PDFs are used as a fallback.
"""

from __future__ import annotations

import math
import os
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

INCH = 0.0254

# Common RCS store CDN path used by AeroTech assembly drawings.
_CDN = "https://d11fdyfhxcs9cr.cloudfront.net/templates/170652/myimages"

# Fallback exit diameters (inches) by nozzle PN family. Verified RCS detail
# drawings are applied first in exit_for_nozzle(); this table matches those
# exits and keeps a few undrawn families (Medusa 01750, 01700, 03000).
# 01800 is the KLMN detail (0.900). The enlarged 2.737 exit is drawing 01880,
# and the molded 1.750 exit is drawing 018003.
_EXIT_BY_PN_FAMILY: Dict[str, float] = {
    "01000": 0.188,
    "01050": 0.272,
    "01100": 0.190,
    "01150": 0.250,
    "01250": 0.190,
    "01300": 0.250,
    "01350": 0.313,
    "01400": 0.250,
    "01450": 0.313,  # G45/F60 detail drawing
    "01500": 0.438,  # F60/G80 detail drawing
    "01550": 0.688,  # L2 NEW STYLE detail drawing
    "01600": 0.289,
    "01650": 0.812,  # 54 mm hybrid detail
    "01670": 1.250,  # 54 mm HP detail
    "01700": 1.250,
    "01750": 1.500,  # Medusa blanks — not a single-throat drawing
    "01770": 1.875,  # 75 mm HP detail
    "01780": 1.250,  # 75 mm HP small detail
    "01800": 0.900,
    "018003": 1.750,
    "01850": 2.737,
    "01880": 2.737,
    "03000": 0.812,
    "03035": 1.875,  # alias of 01770
    "03040": 2.737,
}

# Fallback exit by motor case diameter (mm) when PN family unknown.
_EXIT_BY_DIAMETER_MM: Dict[int, float] = {
    18: 0.312,
    24: 0.406,
    29: 0.562,
    38: 0.812,
    54: 1.250,
    75: 1.875,
    98: 2.250,
}

# Common BATES core sizes used by AeroTech (inches) — snap inferred cores here.
_COMMON_CORES = [
    0.125, 0.187, 0.250, 0.312, 0.375, 0.437, 0.500, 0.562, 0.625,
    0.687, 0.750, 0.812, 0.875, 1.000, 1.125, 1.250, 1.375, 1.500,
]


@dataclass
class ParsedGeometry:
    designation: str = ""
    grain_count: Optional[int] = None
    grain_od_in: Optional[float] = None
    grain_length_in: Optional[float] = None
    grain_core_in: Optional[float] = None
    throat_in: Optional[float] = None
    exit_in: Optional[float] = None
    nozzle_pn: Optional[str] = None
    liner_length_in: Optional[float] = None
    div_half_deg: float = 15.0
    conv_half_deg: float = 60.0
    throat_length_in: Optional[float] = None
    likely_medusa: bool = False
    notes: List[str] = field(default_factory=list)
    source: str = ""


def _http_get(url: str, dest: str, timeout: float = 60.0) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "openMotor-erosion-fit/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
        out.write(resp.read())


def _wayback_candidates(url: str, timestamps: Optional[List[str]] = None) -> List[str]:
    timestamps = timestamps or [
        "20210921074805",
        "20210615000000",
        "20220101000000",
        "20230101000000",
        "20190101000000",
    ]
    # Encode spaces etc. but keep URL structure
    safe = urllib.parse.quote(url, safe=":/?&=%#")
    out = []
    for ts in timestamps:
        out.append(f"https://web.archive.org/web/{ts}id_/{safe}")
        out.append(f"https://web.archive.org/web/{ts}/{safe}")
    out.append(safe)
    if url.startswith("http://"):
        out.append(url.replace("http://", "https://", 1))
    return out


def fetch_pdf(filename: str, cache_dir: str, wayback_ts: str = "2022") -> str:
    """Fetch a PDF by RCS image filename or absolute URL into cache_dir; return local path."""
    os.makedirs(cache_dir, exist_ok=True)
    if str(filename).startswith("http"):
        base = os.path.basename(urllib.parse.urlparse(filename).path) or "download.pdf"
        dest = os.path.join(cache_dir, base)
        if os.path.isfile(dest) and os.path.getsize(dest) > 1000 and open(dest, "rb").read(4) == b"%PDF":
            return dest
        errors = []
        for url in _wayback_candidates(filename):
            try:
                _http_get(url, dest)
                if os.path.getsize(dest) > 1000 and open(dest, "rb").read(4) == b"%PDF":
                    return dest
                errors.append(f"{url}: not a PDF")
            except Exception as e:  # noqa: BLE001
                errors.append(f"{url}: {e}")
        raise FileNotFoundError("Could not download {}: {}".format(filename, " | ".join(errors[:4])))

    dest = os.path.join(cache_dir, os.path.basename(filename))
    if os.path.isfile(dest) and os.path.getsize(dest) > 1000:
        return dest

    cdn_url = f"{_CDN}/{filename}"
    errors = []
    for url in (
        cdn_url,
        f"https://web.archive.org/web/{wayback_ts}id_/{cdn_url}",
        f"https://web.archive.org/web/{wayback_ts}/{cdn_url}",
    ):
        try:
            _http_get(url, dest)
            if os.path.getsize(dest) > 1000 and open(dest, "rb").read(4) == b"%PDF":
                return dest
            errors.append(f"{url}: not a PDF")
        except Exception as e:  # noqa: BLE001 — collect and try next mirror
            errors.append(f"{url}: {e}")
    raise FileNotFoundError("Could not download {}: {}".format(filename, " | ".join(errors)))


def _pdf_text(path: str) -> str:
    import fitz  # pymupdf

    doc = fitz.open(path)
    try:
        return "\n".join(page.get_text("text") for page in doc)
    finally:
        doc.close()


# Inch tokens on AeroTech drawings are often written ".875" (leading-dot form).
_INCH = r"(\.?[0-9]+(?:\.[0-9]+)?)"
_GRAIN_RE = re.compile(
    rf"(?:PROP(?:ELLANT)?\s+)?GRAINS?\s*\(\s*{_INCH}\s*\"?\s*O\.?D\.?\s*[Xx×]\s*{_INCH}\s*\"?"
    rf"(?:\s*[Xx×]\s*{_INCH}\s*\"?\s*CORE)?\s*\)",
    re.I,
)
# Some sheets say PROPELLANT (od X len) without GRAINS / CORE
_PROP_DIM_RE = re.compile(
    rf"PROPELLANT\s*\(\s*{_INCH}\s*\"?\s*O\.?D\.?\s*[Xx×]\s*{_INCH}\s*\"?"
    rf"(?:\s*[Xx×]\s*{_INCH}\s*\"?\s*CORE)?\s*\)",
    re.I,
)
_LINER_RE = re.compile(
    rf"(?:PHENOLIC\s+)?LINER\s*\(\s*{_INCH}\s*\"?\s*O\.?D\.?\s*[Xx×]\s*{_INCH}\s*\"?\s*\)",
    re.I,
)
# Throat patterns:
#   HP 75MM NOZZLE (.719" DT DRILLED)
#   54MM H/P NOZZLE (.615 DT DRILLED)
#   NOZZLE (NEW L2) DRILLED .359"
_THROAT_DT_RE = re.compile(
    rf"NOZZLE[^\n]{{0,80}}\(\s*{_INCH}\s*\"?\s*DT\s*DRILLED\s*\)",
    re.I,
)
_THROAT_DRILLED_RE = re.compile(
    rf"NOZZLE[^\n]{{0,100}}(?<!UN)DRILLED\s+{_INCH}\s*\"?",
    re.I,
)
_NOZZLE_PN_RE = re.compile(r"\b(0\d{4}-\d)\b")
_NOZZLE_PN_BLANK_RE = re.compile(r"\b(0\d{4})\b")
_ANGLE_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)°")
_MEDUSA_RE = re.compile(r"MEDUSA|MULTI(?:PLE)?[-\s]?THROAT|\bMT\b", re.I)


def _parse_inch_token(token: str) -> float:
    """Parse an inch token from drawing text ('.875', '0.875', or '2.557')."""
    token = token.strip()
    if token.startswith("."):
        return float("0" + token)
    return float(token)


def _find_grain_match(text: str):
    """Match propellant grain dims; skip DELAY GRAIN lines."""
    for cre in (_GRAIN_RE, _PROP_DIM_RE):
        for m in cre.finditer(text):
            prefix = text[max(0, m.start() - 12) : m.start()].upper()
            if "DELAY" in prefix:
                continue
            return m
    return None


def _parse_throat(text: str) -> Optional[float]:
    for cre in (_THROAT_DT_RE, _THROAT_DRILLED_RE):
        m = cre.search(text)
        if m:
            return _parse_inch_token(m.group(1))
    return None


def _infer_grain_count(liner_len: Optional[float], grain_len: Optional[float]) -> Optional[int]:
    if not liner_len or not grain_len or grain_len <= 0:
        return None
    # Small positive bias so 3.15 → 3, 4.14 → 4, 6.20 → 6, 9.30 → 9
    n = int(liner_len / grain_len + 0.15)
    if n < 1 or n > 20:
        return None
    # Sanity: stacked grains should fit in liner (allow spacer o-rings)
    if n * grain_len > liner_len * 1.08:
        n = max(1, n - 1)
    return n


def snap_core_in(core: float) -> float:
    """Snap an inferred core diameter to the nearest common AeroTech size."""
    return min(_COMMON_CORES, key=lambda c: abs(c - core))


def infer_core_from_mass(
    od_in: float,
    length_in: float,
    count: int,
    prop_mass_g: float,
    density_kg_m3: float,
) -> Optional[float]:
    """Solve BATES core diameter (inches) from propellant mass and density."""
    if count < 1 or od_in <= 0 or length_in <= 0 or prop_mass_g <= 0 or density_kg_m3 <= 0:
        return None
    od_m = od_in * INCH
    length_m = length_in * INCH
    mass_kg = prop_mass_g / 1000.0
    # mass = count * π/4 * (od² − core²) * length * density
    area = mass_kg / (count * length_m * density_kg_m3)
    core2 = od_m**2 - 4.0 * area / math.pi
    if core2 <= 0:
        return None
    core_in = math.sqrt(core2) / INCH
    if core_in <= 0 or core_in >= od_in * 0.95:
        return None
    return snap_core_in(core_in)


def exit_for_nozzle(pn: Optional[str], diameter_mm: Optional[int] = None) -> Optional[float]:
    if pn:
        # Local import: nozzles loads this module for PDF text helpers.
        from .nozzles import verified_blank

        blank = verified_blank(pn)
        if blank is not None and blank.exit_in is not None:
            return float(blank.exit_in)
        family = pn.split("-")[0].split("(")[0]
        if family in _EXIT_BY_PN_FAMILY:
            return _EXIT_BY_PN_FAMILY[family]
    if diameter_mm is not None:
        # nearest known diameter bucket
        keys = sorted(_EXIT_BY_DIAMETER_MM)
        best = min(keys, key=lambda k: abs(k - int(diameter_mm)))
        if abs(best - int(diameter_mm)) <= 6:
            return _EXIT_BY_DIAMETER_MM[best]
    return None


def parse_assembly_pdf(path: str) -> ParsedGeometry:
    """Extract grain/nozzle fields from an AeroTech HP assembly drawing PDF."""
    text = _pdf_text(path)
    g = ParsedGeometry(source=path)

    m = re.search(r"(?:WITH\s+)?([A-O]\d+[A-Z0-9-]*)\s+RELOAD", text, re.I)
    if m:
        g.designation = m.group(1).replace("-", "")

    gm = _find_grain_match(text)
    if gm:
        g.grain_od_in = _parse_inch_token(gm.group(1))
        g.grain_length_in = _parse_inch_token(gm.group(2))
        if gm.group(3):
            g.grain_core_in = _parse_inch_token(gm.group(3))

    lm = _LINER_RE.search(text)
    if lm:
        g.liner_length_in = _parse_inch_token(lm.group(2))

    # Prefer liner/grain geometry for count — BOM item numbers (e.g. "10") sit
    # immediately above the grain row and falsely match "N GRAINS" across newlines.
    g.grain_count = _infer_grain_count(g.liner_length_in, g.grain_length_in)
    if g.grain_count is not None:
        g.notes.append(
            f"grain count inferred from liner {g.liner_length_in}\" / grain {g.grain_length_in}\""
        )
    else:
        # Same-line only: "3 PROP GRAINS (...)" 
        mcount = re.search(
            r"(?m)^[^\n]*\b([1-8])\s+(?:PROP(?:ELLANT)?\s+)?GRAINS?\s*\(",
            text,
            re.I,
        )
        if mcount:
            g.grain_count = int(mcount.group(1))

    throat = _parse_throat(text)
    if throat is not None:
        g.throat_in = throat

    # Nozzle part number near the nozzle line, else first 01xxx-n in BOM
    for block in re.finditer(r"NOZZLE[\s\S]{0,160}", text, re.I):
        pn = _NOZZLE_PN_RE.search(block.group(0))
        if pn:
            g.nozzle_pn = pn.group(1)
            break
    if not g.nozzle_pn:
        for pn in _NOZZLE_PN_RE.findall(text):
            if pn.startswith("01") or pn.startswith("03"):
                g.nozzle_pn = pn
                break
    if not g.nozzle_pn:
        # undrilled blank listed as 01550 without dash
        for block in re.finditer(r"NOZZLE[\s\S]{0,160}", text, re.I):
            blank = _NOZZLE_PN_BLANK_RE.search(block.group(0))
            if blank and blank.group(1).startswith("01"):
                g.nozzle_pn = blank.group(1)
                break

    if _MEDUSA_RE.search(text) or (g.nozzle_pn or "").startswith("01750"):
        g.likely_medusa = True
        g.notes.append("drawing indicates Medusa / multi-throat nozzle")

    angles = [float(a) for a in _ANGLE_RE.findall(text)]
    if 30.0 in angles:
        g.div_half_deg = 15.0
        g.notes.append("div half-angle from 30° included cone on drawing")
    if 120.0 in angles:
        g.conv_half_deg = 60.0
        g.notes.append("conv half-angle from 120° included cone on drawing")

    if re.search(r"\b1\.875\s*DIA\b", text):
        g.exit_in = 1.875
    if re.search(r"\b1\.250\s*DIA\b", text):
        g.exit_in = 1.250
    if re.search(r"\b2\.250\s*DIA\b", text):
        g.exit_in = 2.250

    if re.search(r"\(0\.188\)", text):
        g.throat_length_in = 0.188

    # Common 38 mm "NEW L2" blank is 01550 when undrilled (no dash on drawing).
    if not g.nozzle_pn and re.search(r"NEW\s*L2|NOZZLE\s*\(NEW", text, re.I):
        if re.search(r"\b01550\b", text):
            g.nozzle_pn = "01550"
            g.notes.append("nozzle blank PN 01550 from NEW L2 assembly")

    if g.exit_in is None and g.nozzle_pn:
        ex = exit_for_nozzle(g.nozzle_pn)
        if ex is not None:
            g.exit_in = ex
            g.notes.append(f"exit diameter assumed from nozzle family {g.nozzle_pn.split('-')[0]}")

    return g


def parse_nozzle_pdf(path: str, geom: Optional[ParsedGeometry] = None) -> ParsedGeometry:
    """Augment geometry from an RCS single-throat nozzle detail drawing."""
    from .nozzles import parse_nozzle_detail_pdf

    g = geom or ParsedGeometry(source=path)
    blank = parse_nozzle_detail_pdf(path)
    if blank.exit_in is not None:
        g.exit_in = blank.exit_in
    if blank.throat_length_in is not None:
        g.throat_length_in = blank.throat_length_in
    g.div_half_deg = blank.div_half_deg
    g.conv_half_deg = blank.conv_half_deg
    if blank.family and not g.nozzle_pn:
        g.nozzle_pn = blank.family
    g.notes.append(f"parsed nozzle detail {os.path.basename(path)}")
    g.notes.extend(blank.notes)
    g.source = path
    return g

def inch_to_m(value_in: float) -> float:
    return value_in * INCH
