#!/usr/bin/env python3
"""Populate motors.yaml grain/nozzle geometry from cached AeroTech assembly PDFs.

Run from the openMotor repo root:
  python -m erosion_fit.build_geometry
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

import yaml

from .drawings import (
    exit_for_nozzle,
    infer_core_from_mass,
    parse_assembly_pdf,
)
from .nozzles import apply_nozzle_detail, dump_library_json, load_nozzle_library
from .propellants import propellant_from_designation

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CATALOG_PATH = os.path.join(os.path.dirname(__file__), "motors.yaml")
CACHE = os.path.join(ROOT, "erosion_fit_cache", "assy")
NOZZLE_CACHE = os.path.join(ROOT, "erosion_fit_cache", "nozzles")
TC_CACHE = os.path.join(ROOT, "erosion_fit_cache", "tc_motors.json")


def _bases(des: str) -> List[str]:
    d = des.upper()
    out = [d, d.replace("-", "")]
    out.append(re.sub(r"-(PS|P)$", "", d))
    m = re.match(r"([A-O]\d+(?:\.\d+)?)([A-Z]+)", d.replace("-", ""))
    if m:
        out.append(m.group(1) + m.group(2))
    return list(dict.fromkeys(out))


def _load_tc() -> Dict[str, Any]:
    if os.path.isfile(TC_CACHE):
        return json.load(open(TC_CACHE, encoding="utf-8"))
    import urllib.request

    url = "https://www.thrustcurve.org/api/v1/search.json?manufacturer=AeroTech&maxResults=500"
    req = urllib.request.Request(url, headers={"User-Agent": "openMotor-erosion-fit/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.load(resp)
    mass = {}
    for m in data.get("results") or []:
        des = (m.get("designation") or "").upper().replace(" ", "")
        if not des:
            continue
        mass[des] = {
            "propWeightG": m.get("propWeightG"),
            "totalWeightG": m.get("totalWeightG"),
            "diameter": m.get("diameter"),
            "caseInfo": m.get("caseInfo"),
            "propInfo": m.get("propInfo"),
            "totImpulseNs": m.get("totImpulseNs"),
            "burnTimeS": m.get("burnTimeS"),
            "availability": m.get("availability"),
            "motorId": m.get("motorId"),
        }
    os.makedirs(os.path.dirname(TC_CACHE), exist_ok=True)
    json.dump(mass, open(TC_CACHE, "w", encoding="utf-8"), indent=2)
    return mass


def _tc_lookup(tc: Dict[str, Any], des: str) -> Optional[Dict[str, Any]]:
    for b in _bases(des):
        if b in tc:
            return tc[b]
    m = re.match(r"([A-O]\d+(?:\.\d+)?[A-Z]+)", des.upper().replace("-", ""))
    if not m:
        return None
    key = m.group(1)
    if key in tc:
        return tc[key]
    for k, v in tc.items():
        if k.startswith(key):
            return v
    return None


def _index_cache() -> Dict[str, List[str]]:
    cached: Dict[str, List[str]] = {}
    if not os.path.isdir(CACHE):
        return cached
    for fn in os.listdir(CACHE):
        if not fn.lower().endswith(".pdf"):
            continue
        des = fn.split("__")[0]
        cached.setdefault(des, []).append(os.path.join(CACHE, fn))
    return cached


def _find_pdf(cached: Dict[str, List[str]], des: str) -> Optional[str]:
    if des in cached:
        return max(cached[des], key=os.path.getsize)
    for b in _bases(des):
        for k, paths in cached.items():
            if k.upper().replace("-", "") == b.replace("-", ""):
                return max(paths, key=os.path.getsize)
    return None


def _geometry_complete(grains: Dict[str, Any], nozzle: Dict[str, Any]) -> bool:
    return all(grains.get(k) is not None for k in ("count", "od_in", "length_in", "core_in")) and all(
        nozzle.get(k) is not None for k in ("throat_in", "exit_in", "throat_length_in")
    )


def build(catalog_path: str = CATALOG_PATH) -> Counter:
    cat = yaml.safe_load(open(catalog_path, encoding="utf-8"))
    tc = _load_tc()
    cached = _index_cache()
    motor_urls = {}
    urls_path = "/tmp/motor_urls.json"
    if os.path.isfile(urls_path):
        motor_urls = json.load(open(urls_path, encoding="utf-8"))

    stats: Counter = Counter()
    parsed_by_des: Dict[str, Any] = {}
    throat_by_pn: Dict[str, float] = {}
    nozzle_lib = load_nozzle_library(NOZZLE_CACHE)
    dump_library_json(nozzle_lib, os.path.join(ROOT, "erosion_fit_cache", "nozzle_library.json"))
    stats["nozzle_families"] = len(nozzle_lib)
    # Seed throat map from detail-drawing dash tables
    for blank in nozzle_lib.values():
        for pn, thr in blank.dash_throats.items():
            throat_by_pn[pn] = thr

    # Pass 1: parse PDFs
    for motor in cat["motors"]:
        des = motor["designation"]
        path = _find_pdf(cached, des)
        if not path:
            stats["no_pdf"] += 1
            continue
        try:
            geom = parse_assembly_pdf(path)
            stats["parsed"] += 1
        except Exception as e:  # noqa: BLE001
            stats["parse_fail"] += 1
            motor.setdefault("notes", [])
            motor["notes"].append(f"parse failed: {e}")
            continue
        parsed_by_des[des] = geom
        if (
            geom.nozzle_pn
            and geom.throat_in is not None
            and "-" in geom.nozzle_pn
            and 0.05 <= float(geom.throat_in) <= 2.5
        ):
            throat_by_pn[geom.nozzle_pn] = geom.throat_in

    # Pass 2: merge into catalog
    curated = {"L1520T", "K1103X"}
    for motor in cat["motors"]:
        des = motor["designation"]
        grains = dict(motor.get("grains") or {})
        nozzle = dict(motor.get("nozzle") or {})
        notes: List[str] = []
        keep_curated = des in curated and motor.get("enabled")

        geom = parsed_by_des.get(des)
        if geom and not keep_curated:
            if geom.grain_od_in is not None:
                grains["od_in"] = geom.grain_od_in
            if geom.grain_length_in is not None:
                grains["length_in"] = geom.grain_length_in
            if geom.grain_core_in is not None:
                grains["core_in"] = geom.grain_core_in
            if geom.grain_count is not None:
                grains["count"] = geom.grain_count
            if geom.throat_in is not None:
                # Reject nonsense parses (e.g. UNDRILLED matched as DRILLED + PN)
                if 0.05 <= float(geom.throat_in) <= 2.5:
                    nozzle["throat_in"] = geom.throat_in
                else:
                    notes.append(f"ignored implausible throat_in={geom.throat_in} from drawing")
            if geom.exit_in is not None:
                nozzle["exit_in"] = geom.exit_in
            if geom.throat_length_in is not None:
                nozzle["throat_length_in"] = geom.throat_length_in
            if geom.nozzle_pn:
                nozzle["part_number"] = geom.nozzle_pn
            nozzle.setdefault("div_half_deg", geom.div_half_deg)
            nozzle.setdefault("conv_half_deg", geom.conv_half_deg)
            notes.extend(geom.notes)
            if geom.likely_medusa:
                motor["likely_medusa"] = True
            motor["assembly_pdf"] = os.path.basename(geom.source)
            if des in motor_urls:
                motor["assembly_pdf_url"] = motor_urls[des]
        elif geom and keep_curated:
            # Still attach source metadata / medusa flag without overwriting gold values
            notes.extend([n for n in geom.notes if "inferred" in n or "Medusa" in n])
            if geom.likely_medusa:
                motor["likely_medusa"] = True

        tcm = _tc_lookup(tc, des)
        if tcm:
            if tcm.get("caseInfo"):
                motor["case"] = tcm["caseInfo"]
            if tcm.get("propInfo"):
                motor["prop_info"] = tcm["propInfo"]
            if tcm.get("diameter") is not None:
                motor["diameter_mm"] = tcm["diameter"]
            tc_block = dict(motor.get("thrustcurve") or {})
            if tcm.get("totImpulseNs") is not None:
                tc_block["tot_impulse_Ns"] = tcm["totImpulseNs"]
            if tcm.get("burnTimeS") is not None:
                tc_block["burn_time_s"] = tcm["burnTimeS"]
            if tcm.get("availability"):
                tc_block["availability"] = tcm["availability"]
            if tcm.get("propWeightG") is not None:
                tc_block["prop_weight_g"] = tcm["propWeightG"]
            motor["thrustcurve"] = tc_block

        # Transfer throat from identical drilled PN on another drawing
        if not keep_curated and nozzle.get("throat_in") is None and nozzle.get("part_number"):
            pn = nozzle["part_number"]
            if pn in throat_by_pn:
                nozzle["throat_in"] = throat_by_pn[pn]
                notes.append(f"throat_in copied from other assembly with PN {pn}")
                stats["throat_from_pn"] += 1

        # Infer core from propellant mass
        if not keep_curated and grains.get("core_in") is None:
            need = [grains.get("od_in"), grains.get("length_in"), grains.get("count")]
            pw = (motor.get("thrustcurve") or {}).get("prop_weight_g")
            if all(v is not None for v in need) and pw:
                try:
                    props = propellant_from_designation(des, motor.get("prop_info"))
                    dens = float(props["density"])
                    core = infer_core_from_mass(
                        float(grains["od_in"]),
                        float(grains["length_in"]),
                        int(grains["count"]),
                        float(pw),
                        dens,
                    )
                    if core is not None:
                        grains["core_in"] = core
                        notes.append(
                            f"core_in inferred from prop mass {pw}g "
                            f"@ {props.get('name', '')} dens={dens:.0f}, snapped to {core}"
                        )
                        stats["core_inferred"] += 1
                except Exception as e:  # noqa: BLE001
                    notes.append(f"core inference skipped: {e}")

        if not keep_curated and nozzle.get("exit_in") is None:
            ex = exit_for_nozzle(nozzle.get("part_number"), motor.get("diameter_mm"))
            if ex is not None:
                nozzle["exit_in"] = ex
                notes.append(f"exit_in from PN/diameter default ({ex})")
                stats["exit_default"] += 1

        # RCS single-throat detail drawing → exit, angles, drilled throat length
        nozzle, nnotes = apply_nozzle_detail(nozzle, nozzle_lib)
        if nnotes:
            notes.extend(nnotes)
            stats["nozzle_detail_applied"] += 1
            if nozzle.get("throat_length_in") is not None:
                stats["throat_length_set"] += 1
        if nozzle.get("nozzle_pdf"):
            motor["nozzle_pdf"] = nozzle["nozzle_pdf"]

        motor["grains"] = grains
        motor["nozzle"] = nozzle

        # Preserve prior human notes that aren't auto-generated incompleteness lines
        prior = [n for n in (motor.get("notes") or []) if not str(n).startswith("incomplete geometry")]
        # Drop stale auto notes from previous runs
        auto_prefixes = (
            "grain count inferred",
            "core_in inferred",
            "exit_in from",
            "exit diameter assumed",
            "throat_in copied",
            "throat_in from dash",
            "throat_length_in",
            "nozzle detail family",
            "drawing indicates Medusa",
            "nozzle blank PN",
            "01800 exit",
            "incomplete geometry",
            "parse failed",
            "ignored implausible",
        )
        prior = [n for n in prior if not any(str(n).startswith(p) for p in auto_prefixes)]
        merged = prior + notes
        seen = set()
        uniq = []
        for n in merged:
            if n and n not in seen:
                seen.add(n)
                uniq.append(n)

        complete = _geometry_complete(grains, nozzle)
        if keep_curated:
            motor["enabled"] = True
            stats["enabled"] += 1
        elif motor.get("likely_medusa"):
            motor["enabled"] = False
            stats["medusa_disabled"] += 1
        elif complete:
            motor["enabled"] = True
            stats["enabled"] += 1
        else:
            motor["enabled"] = False
            missing = []
            for k in ("count", "od_in", "length_in", "core_in"):
                if grains.get(k) is None:
                    missing.append(f"grains.{k}")
            for k in ("throat_in", "exit_in", "throat_length_in"):
                if nozzle.get(k) is None:
                    missing.append(f"nozzle.{k}")
            if missing:
                uniq.append("incomplete geometry: " + ", ".join(missing))
            stats["incomplete"] += 1

        if uniq:
            motor["notes"] = uniq
        elif "notes" in motor:
            del motor["notes"]

    header = """# AeroTech / RCS reload motors for erosion fitting (from thrustcurve.org).
# Geometry fields are inches unless noted.
#
# enabled:true  → geometry complete enough to simulate/fit
# enabled:false → listed for expansion; fill grains/nozzle (or assembly_pdf) then enable
# test_set:true → included by `python fit_erosion.py --smoke`
#
# v1 fitter assumes single-throat BATES. Entries flagged likely_medusa stay disabled
# until a single-throat drawing is confirmed.
#
# Regenerate geometry from cached assy PDFs with:
#   python -m erosion_fit.build_geometry
#
"""
    with open(catalog_path, "w", encoding="utf-8") as fh:
        fh.write(header)
        yaml.safe_dump(
            {"defaults": cat["defaults"], "motors": cat["motors"]},
            fh,
            sort_keys=False,
            default_flow_style=False,
            width=100,
        )

    report = {
        "stats": dict(stats),
        "throat_by_pn": throat_by_pn,
        "enabled": [m["designation"] for m in cat["motors"] if m.get("enabled")],
    }
    os.makedirs(os.path.join(ROOT, "erosion_fit_cache"), exist_ok=True)
    json.dump(report, open(os.path.join(ROOT, "erosion_fit_cache", "geometry_build_report.json"), "w"), indent=2)
    return stats


def main(argv: Optional[List[str]] = None) -> int:
    stats = build()
    print("geometry build:", dict(stats))
    report = json.load(open(os.path.join(ROOT, "erosion_fit_cache", "geometry_build_report.json")))
    print("enabled:", len(report["enabled"]), report["enabled"][:50])
    print("throat_by_pn sample:", dict(list(report["throat_by_pn"].items())[:15]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
