"""Erosive-burning corrections for the propellant regression rate.

Both models default to off. With the motor selector on ``Off``, callers must
not use these rates, so the simulation keeps the original ``a P^n`` step.

References
----------
Lenoir, J. M. and Robillard, G., "A Mathematical Method to Predict the Effects
of Erosive Burning in Solid-Propellant Rockets," Sixth Symposium (International)
on Combustion, 1957, pp. 663–667.
Sutton, G. P. and Biblarz, O., Rocket Propulsion Elements, 9th ed., Ch. 12.
Mukunda, H. S. and Paul, P. J., "Universal Behaviour in Erosive Burning of
Solid Propellants," Combustion and Flame 109 (1997), pp. 224–236.
"""

from __future__ import annotations

import math
from typing import Optional

from .constants import gasConstant

MODEL_OFF = "Off"
MODEL_LENOIR = "Lenoir-Robillard"
MODEL_MUKUNDA = "Mukunda-Paul"
MODELS = (MODEL_OFF, MODEL_LENOIR, MODEL_MUKUNDA)

# Lenoir–Robillard literature defaults.
DEFAULT_BETA = 53.0
DEFAULT_SOLID_CP = 1250.0  # J/(kg·K), also the solid sensible-heat used with CEA
DEFAULT_SURFACE_TEMPERATURE = 900.0  # K
DEFAULT_REFERENCE_TEMPERATURE = 298.15  # K
# Mukunda–Paul universal correlation.
MUKUNDA_G_THRESHOLD = 35.0
MUKUNDA_K1 = 0.023
_MIN_HYDRAULIC_DIAMETER = 1.0e-4  # m
_MIN_PORT_AREA = 1.0e-8  # m²


def model_is_active(model: Optional[str]) -> bool:
    """True when a real erosive-burning model is selected."""
    return model not in (None, "", MODEL_OFF, "none", "None")


def estimate_transport(temp_k: float, gamma: float, molar_mass: float) -> tuple:
    """Manual-mode gas cp [J/(kg·K)], viscosity [Pa·s], and Prandtl number.

    Same power-law viscosity and Eucken Prandtl number the throat-erosion
    models use when CEA is off.
    """
    molar = max(float(molar_mass), 1e-6)
    gamma = max(float(gamma), 1.0 + 1e-6)
    r_spec = gasConstant / molar
    cp = gamma * r_spec / (gamma - 1.0)
    mu = 1.8e-5 * (max(float(temp_k), 300.0) / 300.0) ** 0.65 * math.sqrt(28.97 / max(molar, 1.0))
    pr = max(0.5, min(1.0, 4.0 * gamma / (9.0 * gamma - 5.0)))
    return cp, max(mu, 1e-6), pr


def alpha_from_heat_transfer(cp: float, mu: float, prandtl: float, density: float, solid_cp: float,
                             flame_temperature: float, surface_temperature: float,
                             reference_temperature: float) -> float:
    """Lenoir–Robillard heat-transfer coefficient α, SI.

    α = 0.0288 cp μ^0.2 Pr^(-2/3) / (ρ_p c_s) · (T_f − T_s) / (T_s − T_0)
    """
    if min(cp, mu, prandtl, density, solid_cp) <= 0.0:
        return 0.0
    if surface_temperature <= reference_temperature or flame_temperature <= surface_temperature:
        return 0.0
    blowing = (flame_temperature - surface_temperature) / (surface_temperature - reference_temperature)
    return (
        0.0288 * cp * (mu ** 0.2) * (prandtl ** (-2.0 / 3.0))
        / (density * solid_cp)
        * blowing
    )


def lenoir_robillard_rate(base_rate: float, mass_flux: float, length: float, alpha: float, beta: float,
                          density: float, scale: float = 1.0) -> float:
    """Total burn rate r = r0 + scale · r_e from the implicit Lenoir–Robillard law.

    r_e = α G^0.8 L^(-0.2) exp(−β ρ_p r / G). Returns r0 when there is no
    cross-flow, no length, or no heat-transfer coefficient.
    """
    r0 = float(base_rate)
    if r0 <= 0.0 or mass_flux <= 0.0 or length <= 0.0 or alpha <= 0.0 or scale == 0.0 or density <= 0.0:
        return max(r0, 0.0)
    gain = float(alpha) * (float(mass_flux) ** 0.8) * (float(length) ** -0.2)
    if gain <= 0.0 or not math.isfinite(gain):
        return r0
    beta = max(float(beta), 0.0)
    scale = max(float(scale), 0.0)
    rate = r0
    for _ in range(40):
        exponent = -beta * density * rate / mass_flux
        # Keep the exponential in a finite range. A huge negative argument is just r → r0.
        exponent = max(exponent, -80.0)
        erosive = scale * gain * math.exp(exponent)
        residual = rate - r0 - erosive
        derivative = 1.0 + (beta * density / mass_flux) * erosive
        step = residual / derivative if derivative != 0.0 else residual
        updated = rate - step
        if updated < r0:
            updated = r0
        if not math.isfinite(updated):
            return r0
        if abs(updated - rate) <= 1e-12 * max(r0, 1.0):
            return updated
        rate = updated
    return rate if rate >= r0 else r0


def mukunda_mass_flux_parameter(mass_flux: float, base_rate: float, density: float,
                                hydraulic_diameter: float, viscosity: float) -> float:
    """Mukunda–Paul g, with Re_0 clamped away from zero."""
    if base_rate <= 0.0 or density <= 0.0 or mass_flux <= 0.0:
        return 0.0
    diameter = max(float(hydraulic_diameter), _MIN_HYDRAULIC_DIAMETER)
    viscosity = max(float(viscosity), 1e-8)
    reynolds = density * base_rate * diameter / viscosity
    reynolds = max(reynolds, 1e-6)
    return (mass_flux / (density * base_rate)) * (reynolds / 1000.0) ** -0.125


def mukunda_paul_ratio(mass_flux_parameter: float, scale: float = 1.0,
                       threshold: float = MUKUNDA_G_THRESHOLD, k1: float = MUKUNDA_K1) -> float:
    """r / r0. Exactly 1 at and below the threshold."""
    if mass_flux_parameter <= threshold or scale == 0.0 or k1 == 0.0:
        return 1.0
    augmentation = max(float(scale), 0.0) * float(k1) * (
        mass_flux_parameter ** 0.8 - threshold ** 0.8
    )
    return 1.0 + max(augmentation, 0.0)


def mukunda_paul_rate(base_rate: float, mass_flux: float, density: float, hydraulic_diameter: float,
                      viscosity: float, scale: float = 1.0) -> float:
    """Total burn rate from the Mukunda–Paul correlation."""
    r0 = max(float(base_rate), 0.0)
    if r0 <= 0.0 or mass_flux <= 0.0:
        return r0
    parameter = mukunda_mass_flux_parameter(mass_flux, r0, density, hydraulic_diameter, viscosity)
    return r0 * mukunda_paul_ratio(parameter, scale=scale)


def hydraulic_diameter(port_area: float, perimeter: Optional[float]) -> float:
    """D_h = 4A/P, or the equal-area circle when the perimeter is unknown. Clamped."""
    if port_area <= 0.0:
        return _MIN_HYDRAULIC_DIAMETER
    if perimeter is not None and perimeter > 1e-8:
        diameter = 4.0 * port_area / perimeter
    else:
        diameter = math.sqrt(4.0 * port_area / math.pi)
    if not math.isfinite(diameter) or diameter <= 0.0:
        return _MIN_HYDRAULIC_DIAMETER
    return max(diameter, _MIN_HYDRAULIC_DIAMETER)


def _port_area(grain, regression: float) -> Optional[float]:
    try:
        area = grain.getPortArea(regression)
    except Exception:
        return None
    if area is None:
        return None
    try:
        area = float(area)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(area) or area <= _MIN_PORT_AREA:
        return None
    return area


def _grain_length(grain, regression: float) -> float:
    try:
        length = float(grain.getRegressedLength(regression))
    except Exception:
        try:
            length = float(grain.getProperty("length"))
        except Exception:
            return 0.0
    if not math.isfinite(length) or length < 0.0:
        return 0.0
    return length


def _perimeter(grain, regression: float) -> Optional[float]:
    getter = getattr(grain, "getCorePerimeter", None)
    if getter is None:
        return None
    try:
        perimeter = float(getter(regression))
    except Exception:
        return None
    if not math.isfinite(perimeter) or perimeter <= 0.0:
        return None
    return perimeter


def distance_from_head(motor, grain_index: int, reg_depth) -> float:
    """Port length from the head end to the aft end of grain ``grain_index``."""
    total = 0.0
    for index, grain in enumerate(motor.grains):
        if index > grain_index:
            break
        total += _grain_length(grain, reg_depth[index])
    return total


def port_mass_flux(grain, mass_in: float, timestep: float, regression: float, regression_step: float,
                   density: float, port_area: float) -> float:
    """Aft-port mass flux. Falls back to inlet mass flow over port area."""
    if timestep > 0.0:
        try:
            flux = grain.getPeakMassFlux(mass_in, timestep, regression, max(regression_step, 0.0), density)
            flux = float(flux)
            if math.isfinite(flux) and flux >= 0.0:
                return flux
        except Exception:
            pass
    if port_area <= 0.0:
        return 0.0
    return max(float(mass_in), 0.0) / port_area


def gas_state(motor, pressure: float) -> dict:
    """Flame temperature and transport for α and for the Mukunda Reynolds number."""
    propellant = motor.propellant
    gamma, temp, molar = 1.25, 2800.0, 25.0
    if propellant is not None and pressure > 0.0:
        try:
            _, _, gamma, temp, molar = propellant.getCombustionProperties(pressure)
        except Exception:
            pass
    cp, mu, prandtl = estimate_transport(temp, gamma, molar)
    if propellant is not None and getattr(propellant, "ceaIsActive", None) and propellant.ceaIsActive():
        try:
            row = propellant.getCeaTable().interpolate(pressure)
            temp = float(row["tc"])
            cp = float(row["chamberCp"])
            mu = float(row["chamberMu"])
            prandtl = float(row["chamberPr"])
        except Exception:
            pass
    return {"flameTemperature": temp, "cp": cp, "mu": max(mu, 1e-8), "prandtl": max(prandtl, 0.2), "gamma": gamma}


def _settings(motor) -> dict:
    config = motor.config
    def _value(name, default):
        prop = config.props.get(name)
        if prop is None or prop.getValue() is None:
            return default
        return prop.getValue()

    return {
        "model": _value("erosiveModel", MODEL_OFF),
        "scale": float(_value("erosiveScale", 1.0) or 0.0),
        "beta": float(_value("erosiveBeta", DEFAULT_BETA) or DEFAULT_BETA),
        "surfaceTemperature": float(_value("erosiveSurfaceTemperature", DEFAULT_SURFACE_TEMPERATURE)),
        "solidHeat": float(_value("erosiveSolidHeat", DEFAULT_SOLID_CP) or DEFAULT_SOLID_CP),
        "alpha": float(_value("erosiveAlpha", 0.0) or 0.0),
    }


def burn_rate(motor, base_rate: float, mass_flux: float, length: float, hydraulic_d: float,
              pressure: float) -> float:
    """Erosive total burn rate. ``base_rate`` already includes temperature and hump."""
    settings = _settings(motor)
    if not model_is_active(settings["model"]) or base_rate <= 0.0:
        return base_rate
    density = float(motor.propellant.getProperty("density"))
    if settings["model"] == MODEL_LENOIR:
        gas = gas_state(motor, pressure)
        alpha = settings["alpha"]
        if alpha <= 0.0:
            reference = DEFAULT_REFERENCE_TEMPERATURE
            temp_prop = motor.config.props.get("grainTemperature")
            if temp_prop is not None and temp_prop.getValue():
                reference = float(temp_prop.getValue())
            # The driving temperature in the classic formula is the propellant
            # initial temperature, which is the motor grain temperature when the
            # temperature-effects switch is on and 298.15 K otherwise.
            if not _temperature_enabled(motor):
                reference = DEFAULT_REFERENCE_TEMPERATURE
            alpha = alpha_from_heat_transfer(
                gas["cp"], gas["mu"], gas["prandtl"], density, settings["solidHeat"],
                gas["flameTemperature"], settings["surfaceTemperature"], reference,
            )
        return lenoir_robillard_rate(
            base_rate, mass_flux, length, alpha, settings["beta"], density, settings["scale"]
        )
    if settings["model"] == MODEL_MUKUNDA:
        gas = gas_state(motor, pressure)
        return mukunda_paul_rate(
            base_rate, mass_flux, density, hydraulic_d, gas["mu"], settings["scale"]
        )
    return base_rate


def _temperature_enabled(motor) -> bool:
    prop = motor.config.props.get("enableTemperatureEffects")
    return bool(prop is not None and prop.getValue())


def grain_augmentation(motor, grain_index: int, reg_depth, mass_in: float, timestep: float,
                       base_rate: float, pressure: float):
    """Return (total rate, r/r0) for one grain, or None when the grain has no port flow."""
    if not model_is_active(_settings(motor)["model"]):
        return None
    grain = motor.grains[grain_index]
    regression = reg_depth[grain_index]
    area = _port_area(grain, regression)
    if area is None or base_rate <= 0.0:
        return None
    length = distance_from_head(motor, grain_index, reg_depth)
    if length <= 0.0:
        return None
    density = float(motor.propellant.getProperty("density"))
    guess = max(base_rate, 0.0) * max(timestep, 0.0)
    flux = port_mass_flux(grain, mass_in, timestep, regression, guess, density, area)
    diameter = hydraulic_diameter(area, _perimeter(grain, regression))
    total = burn_rate(motor, base_rate, flux, length, diameter, pressure)
    # One update so the aft flux sees the augmented regression.
    if timestep > 0.0 and total > 0.0:
        flux = port_mass_flux(grain, mass_in, timestep, regression, total * timestep, density, area)
        total = burn_rate(motor, base_rate, flux, length, diameter, pressure)
    ratio = total / base_rate if base_rate > 0.0 else 1.0
    return total, ratio


def equilibrium_pressure(motor, reg_depth, throat_area: float, kn: float, baseline: float) -> Optional[float]:
    """Steady pressure including erosive burn rate. None when no grain has port flow.

    Mass balance at fixed geometry: P = ρ Kn c* r, with r from the aft port of
    the last perforated grain and r0 = a P^n (temperature factor included).
    """
    if not model_is_active(_settings(motor)["model"]):
        return None
    if throat_area <= 0.0 or kn <= 0.0 or baseline <= 0.0 or motor.propellant is None:
        return None
    aft = None
    for index, grain in enumerate(motor.grains):
        if _port_area(grain, reg_depth[index]) is not None:
            aft = index
    if aft is None:
        return None
    density = float(motor.propellant.getProperty("density"))
    pressure = float(baseline)
    for _ in range(12):
        base = motor.propellant.getBurnRate(pressure)
        if base <= 0.0:
            return baseline
        mass_flow = density * kn * throat_area * base
        area = _port_area(motor.grains[aft], reg_depth[aft])
        length = distance_from_head(motor, aft, reg_depth)
        if area is None or length <= 0.0:
            return None
        flux = mass_flow / area
        diameter = hydraulic_diameter(area, _perimeter(motor.grains[aft], reg_depth[aft]))
        total = burn_rate(motor, base, flux, length, diameter, pressure)
        cstar = motor.propellant.getCStar(max(pressure, 1.0))
        if cstar <= 0.0:
            return baseline
        updated = density * kn * cstar * total
        if not math.isfinite(updated) or updated <= 0.0:
            return baseline
        if abs(updated - pressure) <= 1e-4 * updated:
            return updated
        pressure = 0.5 * pressure + 0.5 * updated
    return pressure
