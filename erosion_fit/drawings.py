"""Download and parse AeroTech / RCS assembly & nozzle drawings.

Live cloudfront hosts often fail from some networks; Wayback Machine mirrors of the
RCS store PDFs are used as a fallback.
"""

from __future__ import annotations

import os
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

INCH = 0.0254

# Common RCS store CDN path used by AeroTech assembly drawings.
_CDN = "https://d11fdyfhxcs9cr.cloudfront.net/templates/170652/myimages"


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
    div_half_deg: float = 15.0
    conv_half_deg: float = 60.0
    throat_length_in: Optional[float] = None
    notes: List[str] = field(default_factory=list)
    source: str = ""


def _http_get(url: str, dest: str, timeout: float = 60.0) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "openMotor-erosion-fit/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
        out.write(resp.read())


def fetch_pdf(filename: str, cache_dir: str, wayback_ts: str = "2022") -> str:
    """Fetch a PDF by RCS image filename into cache_dir; return local path."""
    os.makedirs(cache_dir, exist_ok=True)
    dest = os.path.join(cache_dir, os.path.basename(filename))
    if os.path.isfile(dest) and os.path.getsize(dest) > 1000:
        return dest

    cdn_url = filename if filename.startswith("http") else f"{_CDN}/{filename}"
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


_GRAIN_RE = re.compile(
    r"PROP(?:ELLANT)?\s*GRAINS?\s*\(\s*([0-9.]+)\"?\s*O\.?D\.?\s*X\s*([0-9.]+)\"?"
    r"(?:\s*X\s*([0-9.]+)\"?\s*CORE)?\s*\)",
    re.I,
)
_THROAT_RE = re.compile(r"NOZZLE[^\n]*\(\s*\.?([0-9.]+)\s*\"?\s*DT\s*DRILLED\s*\)", re.I)
_NOZZLE_PN_RE = re.compile(r"\b(0\d{4}-\d)\b")
_EXIT_RE = re.compile(r"([0-9.]+)\s*DIA(?![^\n]{0,20}O\.?D)", re.I)
_THROAT_LEN_RE = re.compile(r"\(\s*0?\.?([0-9.]+)\s*\)")
_ANGLE_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)°")


def parse_assembly_pdf(path: str) -> ParsedGeometry:
    """Extract grain/nozzle fields from an AeroTech HP assembly drawing PDF."""
    text = _pdf_text(path)
    g = ParsedGeometry(source=path)

    m = re.search(r"(?:WITH\s+)?([A-O]\d+[A-Z0-9-]*)\s+RELOAD", text, re.I)
    if m:
        g.designation = m.group(1).replace("-", "")

    # QTY of propellant grains often appears as a lone "3" / "4" near the grain line.
    gm = _GRAIN_RE.search(text)
    if gm:
        g.grain_od_in = float(gm.group(1))
        g.grain_length_in = float(gm.group(2))
        if gm.group(3):
            g.grain_core_in = float(gm.group(3))

    # Count from BOM: look for "<n>\nPROP...GRAINS" or "PROP...GRAINS" then nearby qty.
    qty = re.search(r"(?m)^(\d+)\s*$\n(?:.*\n){0,3}PROP(?:ELLANT)?\s*GRAINS?", text)
    if not qty:
        qty = re.search(r"PROP(?:ELLANT)?\s*GRAINS?[^\n]*\n(?:.*\n){0,5}^(\d+)\s*$", text, re.M)
    # From earlier L1520 BOM layout the qty "3" sits in the QTY column near the grain row.
    for m in re.finditer(r"(?m)^([1-9]\d*)\s*$", text):
        # Heuristic filled below if still None
        pass
    # Prefer explicit "N grains" style from instructions-style sheets
    mcount = re.search(r"\b([1-9]\d*)\s+PROP(?:ELLANT)?\s+GRAINS?\b", text, re.I)
    if mcount:
        g.grain_count = int(mcount.group(1))

    tm = _THROAT_RE.search(text)
    if tm:
        g.throat_in = float(tm.group(1))

    # Nozzle part number near the nozzle line
    for block in re.finditer(r"NOZZLE[\s\S]{0,120}", text, re.I):
        pn = _NOZZLE_PN_RE.search(block.group(0))
        if pn:
            g.nozzle_pn = pn.group(1)
            break
    if not g.nozzle_pn:
        # BOM often lists 01770-5 etc. on its own
        for pn in _NOZZLE_PN_RE.findall(text):
            if pn.startswith("01"):
                g.nozzle_pn = pn
                break

    # Angles on nozzle detail drawings: 30° included => 15° half; 120° => 60° half
    angles = [float(a) for a in _ANGLE_RE.findall(text)]
    if 30.0 in angles:
        g.div_half_deg = 15.0
        g.notes.append("div half-angle from 30° included cone on drawing")
    if 120.0 in angles:
        g.conv_half_deg = 60.0
        g.notes.append("conv half-angle from 120° included cone on drawing")

    # Exit diameter callout common on nozzle detail sheets
    if "1.875 DIA" in text or re.search(r"\b1\.875\s*DIA\b", text):
        g.exit_in = 1.875
    if "1.250 DIA" in text or re.search(r"\b1\.250\s*DIA\b", text):
        g.exit_in = 1.250

    # Throat length reference on 01770-style drawings
    if re.search(r"\(0\.188\)", text):
        g.throat_length_in = 0.188

    # Grain count fallback from known patterns in BOM qty column near grains
    if g.grain_count is None and gm:
        # Look for a small integer before PROP GRAINS in flattened text
        m = re.search(r"(\d)\s+PROP(?:ELLANT)?\s*GRAINS?\s*\(", text, re.I)
        if m:
            g.grain_count = int(m.group(1))

    return g


def parse_nozzle_pdf(path: str, geom: Optional[ParsedGeometry] = None) -> ParsedGeometry:
    """Augment geometry from a nozzle detail drawing (e.g. rcs_01770_nozzle_dwg.pdf)."""
    g = geom or ParsedGeometry(source=path)
    text = _pdf_text(path)
    if re.search(r"\b1\.875\s*DIA\b", text):
        g.exit_in = 1.875
    if re.search(r"\b1\.250\s*DIA\b", text):
        g.exit_in = 1.250
    if re.search(r"\(0\.188\)", text):
        g.throat_length_in = 0.188
    angles = [float(a) for a in _ANGLE_RE.findall(text)]
    if 30.0 in angles:
        g.div_half_deg = 15.0
    if 120.0 in angles:
        g.conv_half_deg = 60.0
    # As-molded throat on the blank (before dash-number drilling)
    m = re.search(r"\b0\.(\d{3})\s*DIA\b", text)
    # Prefer explicit drilled dash table if present — leave throat to assembly drawing.
    g.notes.append(f"parsed nozzle detail {os.path.basename(path)}")
    g.source = path
    return g


def inch_to_m(value_in: float) -> float:
    return value_in * INCH
