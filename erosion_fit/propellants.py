"""Map AeroTech designation suffix letters to openMotor built-in RCS propellants."""

from __future__ import annotations

import re
from typing import Dict, Optional

from uilib.defaults import (
    BJ_PROPS,
    BM_PROPS,
    BT_PROPS,
    C_PROPS,
    M_PROPS,
    MD_PROPS,
    MG_PROPS,
    NBT_PROPS,
    PX_PROPS,
    R_PROPS,
    ST_PROPS,
    SSWL_PROPS,
    SWL_PROPS,
    WL_PROPS,
    WN_PROPS,
)

# Longest-match first on the designation suffix after the impulse digits.
_SUFFIX_MAP = [
    ("NT", WN_PROPS),          # Warp 9 / "Warp Nine"
    ("WN", WN_PROPS),
    ("ST", ST_PROPS),          # Super Thunder
    ("DM", MD_PROPS),          # Dark Matter / Metalstorm DM
    ("FJ", BJ_PROPS),          # Fast Jack ~ Black Jack family ballistics in library
    ("WS", WL_PROPS),          # White Lightning with smoke
    ("NW", WL_PROPS),
    ("X", PX_PROPS),           # Propellant X
    ("T", BT_PROPS),           # Blue Thunder
    ("W", WL_PROPS),           # White Lightning
    ("R", R_PROPS),            # Redline
    ("J", BJ_PROPS),           # Black Jack
    ("M", BM_PROPS),           # Black Max (Metalstorm uses M in some names — override in catalog)
    ("G", MG_PROPS),           # Mojave Green
    ("C", C_PROPS),            # Classic
    ("N", WN_PROPS),           # Warp 9 short form
]

# Optional overrides when the letter is ambiguous (e.g. Metalstorm).
_NAME_OVERRIDES = {
    "Metalstorm": M_PROPS,
    "Metalstorm DM": MD_PROPS,
    "New Blue Thunder": NBT_PROPS,
    "Slow White Lightning": SWL_PROPS,
    "Slower White Lightning": SSWL_PROPS,
    "Blue Thunder": BT_PROPS,
    "White Lightning": WL_PROPS,
    "Propellant X": PX_PROPS,
}


def propellant_from_designation(designation: str, prop_info: Optional[str] = None) -> Dict:
    """Return an openMotor propellant property dict for a motor designation."""
    if prop_info:
        for key, props in _NAME_OVERRIDES.items():
            if key.lower() in prop_info.lower():
                return props

    des = designation.upper().replace("-", "")
    m = re.search(r"[A-O]\d+([A-Z]+)", des)
    if not m:
        raise ValueError(f"Cannot parse propellant suffix from designation {designation!r}")
    suffix = m.group(1)
    for token, props in _SUFFIX_MAP:
        if suffix.startswith(token) or suffix == token or suffix.endswith(token):
            # Prefer exact / longest prefix match already ordered longest-first
            if suffix == token or suffix.startswith(token):
                return props
    raise ValueError(f"No built-in propellant mapping for suffix {suffix!r} ({designation})")


def propellant_name(props: Dict) -> str:
    return props.get("name", "unknown")
