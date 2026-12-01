"""Load motors.yaml and merge with optional PDF-parsed geometry."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import yaml

from .drawings import ParsedGeometry, fetch_pdf, inch_to_m, parse_assembly_pdf, parse_nozzle_pdf


def load_catalog(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def select_motors(
    catalog: Dict[str, Any],
    names: Optional[List[str]] = None,
    test_set_only: bool = False,
    include_disabled: bool = False,
) -> List[Dict[str, Any]]:
    motors = catalog.get("motors") or []
    out = []
    for m in motors:
        des = m["designation"]
        if names and des not in names and des.upper() not in [n.upper() for n in names]:
            continue
        if test_set_only and not m.get("test_set"):
            continue
        if not include_disabled and not m.get("enabled", True):
            continue
        out.append(m)
    return out


def geometry_complete(motor: Dict[str, Any]) -> bool:
    g = motor.get("grains") or {}
    n = motor.get("nozzle") or {}
    need = [g.get("count"), g.get("od_in"), g.get("length_in"), g.get("core_in"), n.get("throat_in"), n.get("exit_in"), n.get("throat_length_in")]
    return all(v is not None for v in need)


def enrich_from_pdfs(motor: Dict[str, Any], cache_dir: str) -> Dict[str, Any]:
    """Fill missing geometry fields from assembly / nozzle PDFs when possible."""
    motor = dict(motor)
    grains = dict(motor.get("grains") or {})
    nozzle = dict(motor.get("nozzle") or {})
    parsed: Optional[ParsedGeometry] = None

    assy = motor.get("assembly_pdf_url") or motor.get("assembly_pdf")
    if assy:
        try:
            if str(assy).startswith("http"):
                # Direct URL download into cache
                os.makedirs(cache_dir, exist_ok=True)
                dest = os.path.join(cache_dir, os.path.basename(str(assy).split("?")[0]) or "assembly.pdf")
                if not (os.path.isfile(dest) and os.path.getsize(dest) > 1000):
                    from .drawings import _http_get

                    _http_get(str(assy), dest)
                path = dest
            else:
                path = fetch_pdf(str(assy), cache_dir)
            parsed = parse_assembly_pdf(path)
        except Exception as e:  # noqa: BLE001
            motor.setdefault("notes", []).append(f"assembly PDF parse failed: {e}")

    if motor.get("nozzle_pdf"):
        try:
            npath = fetch_pdf(str(motor["nozzle_pdf"]), cache_dir)
            parsed = parse_nozzle_pdf(npath, parsed)
        except Exception as e:  # noqa: BLE001
            motor.setdefault("notes", []).append(f"nozzle PDF parse failed: {e}")

    if parsed:
        grains.setdefault("od_in", parsed.grain_od_in)
        grains.setdefault("length_in", parsed.grain_length_in)
        if grains.get("core_in") is None and parsed.grain_core_in is not None:
            grains["core_in"] = parsed.grain_core_in
        if grains.get("count") is None and parsed.grain_count is not None:
            grains["count"] = parsed.grain_count
        if nozzle.get("throat_in") is None and parsed.throat_in is not None:
            nozzle["throat_in"] = parsed.throat_in
        if nozzle.get("exit_in") is None and parsed.exit_in is not None:
            nozzle["exit_in"] = parsed.exit_in
        if nozzle.get("throat_length_in") is None and parsed.throat_length_in is not None:
            nozzle["throat_length_in"] = parsed.throat_length_in
        nozzle.setdefault("div_half_deg", parsed.div_half_deg)
        nozzle.setdefault("conv_half_deg", parsed.conv_half_deg)
        if parsed.nozzle_pn:
            nozzle.setdefault("part_number", parsed.nozzle_pn)
        motor.setdefault("notes", []).extend(parsed.notes)

    motor["grains"] = grains
    motor["nozzle"] = nozzle
    return motor


def motor_to_si(motor: Dict[str, Any], defaults: Dict[str, Any]) -> Dict[str, Any]:
    """Convert catalog inches into an SI geometry dict for the simulator."""
    g = motor["grains"]
    n = motor["nozzle"]
    throat = float(n["throat_in"])
    throat_len = n.get("throat_length_in")
    if throat_len is None:
        throat_len = 0.35 * throat  # openMotor fileIO migration default
    return {
        "designation": motor["designation"],
        "prop_info": motor.get("prop_info"),
        "inhibited_ends": motor.get("inhibited_ends", defaults.get("inhibited_ends", "Neither")),
        "efficiency": float(n.get("efficiency", defaults.get("nozzle_efficiency", 0.90))),
        "grain_count": int(g["count"]),
        "grain_diameter_m": inch_to_m(float(g["od_in"])),
        "grain_length_m": inch_to_m(float(g["length_in"])),
        "grain_core_m": inch_to_m(float(g["core_in"])),
        "throat_m": inch_to_m(throat),
        "exit_m": inch_to_m(float(n["exit_in"])),
        "throat_length_m": inch_to_m(float(throat_len)),
        "div_half_deg": float(n.get("div_half_deg", defaults.get("div_half_deg", 15.0))),
        "conv_half_deg": float(n.get("conv_half_deg", defaults.get("conv_half_deg", 60.0))),
    }
