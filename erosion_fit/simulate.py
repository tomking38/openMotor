"""Build and run an openMotor simulation for a catalog motor."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from motorlib.grains.bates import BatesGrain
from motorlib.motor import Motor
from motorlib.propellant import Propellant
from motorlib.simResult import SimAlertLevel

from .propellants import propellant_from_designation, propellant_name


def build_motor(
    si: Dict[str, Any],
    prop_props: Optional[Dict] = None,
    erosion_coeff: float = 0.0,
    timestep: Optional[float] = None,
) -> Motor:
    """Construct a Motor with hump + igniter transient forced off."""
    if prop_props is None:
        prop_props = propellant_from_designation(si["designation"], si.get("prop_info"))

    motor = Motor()
    # Force off fork-specific models for erosion isolation
    if "humpModel" in motor.config.props:
        # Enum may store Python None for the "None" choice; multiplier treats non-matching as K=1.
        try:
            motor.config.props["humpModel"].setValue("None")
        except Exception:  # noqa: BLE001
            pass
    if "transientPressure" in motor.config.props:
        motor.config.props["transientPressure"].setValue(False)
    if timestep is not None and "timestep" in motor.config.props:
        motor.config.props["timestep"].setValue(float(timestep))

    grains = []
    for _ in range(int(si["grain_count"])):
        g = BatesGrain()
        g.setProperties(
            {
                "diameter": si["grain_diameter_m"],
                "length": si["grain_length_m"],
                "coreDiameter": si["grain_core_m"],
                "inhibitedEnds": si.get("inhibited_ends", "Neither"),
            }
        )
        grains.append(g)
    motor.grains = grains
    motor.propellant = Propellant(prop_props)
    motor.nozzle.setProperties(
        {
            "throat": si["throat_m"],
            "exit": si["exit_m"],
            "efficiency": si.get("efficiency", 0.90),
            "divAngle": si.get("div_half_deg", 15.0),
            "convAngle": si.get("conv_half_deg", 60.0),
            "throatLength": si["throat_length_m"],
            "slagCoeff": 0.0,
            "erosionCoeff": float(erosion_coeff),
        }
    )
    return motor


def run_sim(
    si: Dict[str, Any],
    erosion_coeff: float = 0.0,
    prop_props: Optional[Dict] = None,
    timestep: Optional[float] = None,
) -> Tuple[Any, Dict[str, Any]]:
    motor = build_motor(si, prop_props=prop_props, erosion_coeff=erosion_coeff, timestep=timestep)
    res = motor.runSimulation()
    if not res.success:
        errs = [a.description for a in res.getAlertsByLevel(SimAlertLevel.ERROR)]
        raise RuntimeError("Simulation failed: " + "; ".join(errs) if errs else "unknown error")

    t = np.asarray(res.channels["time"].getData(), dtype=float)
    f = np.asarray(res.channels["force"].getData(), dtype=float)
    p = np.asarray(res.channels["pressure"].getData(), dtype=float)
    d_throat = np.asarray(res.channels["dThroat"].getData(), dtype=float)
    used_props = prop_props or propellant_from_designation(si["designation"], si.get("prop_info"))
    stats = {
        "burn_time": float(res.getBurnTime()),
        "impulse": float(res.getImpulse()),
        "peak": float(np.max(f)) if len(f) else 0.0,
        "avg_thrust": float(res.getAverageForce()),
        "avg_pressure": float(res.getAveragePressure()),
        "peak_pressure": float(res.getMaxPressure()),
        "final_d_throat": float(d_throat[-1]) if len(d_throat) else 0.0,
        "propellant": motor.propellant.getProperty("name") or propellant_name(used_props),
    }
    return {"t": t, "f": f, "p": p, "d_throat": d_throat, "result": res}, stats
