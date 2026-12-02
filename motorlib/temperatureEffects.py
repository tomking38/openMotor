"""Initial grain-temperature effects on burn rate.

The motor switch defaults to off. While it is off, ``temperature_scale`` is
``None`` and the burn-rate and pressure formulas are not modified.

The exponential sensitivity is the standard solid-propellant relation
(Sutton and Biblarz, Rocket Propulsion Elements, Ch. 12; NASA SP-8039;
Fry, 2004):

    r(P, T0) = r(P, T_ref) · exp(σ_p · (T0 − T_ref))

At constant Kn the chamber-pressure sensitivity is π_K = σ_p / (1 − n).
"""

from __future__ import annotations

import contextlib
from typing import Iterator, Optional

DEFAULT_SIGMA_P = 0.002  # 1/K, about 0.20 %/K for an AP composite
DEFAULT_REFERENCE_TEMPERATURE = 298.15  # K
# None means the effect is off. A float is the multiplier exp(σ_p ΔT).
_scale: Optional[float] = None
# None means CEA should use the recipe initial temperature.
_grain_temperature: Optional[float] = None


def temperature_scale() -> Optional[float]:
    """Burn-rate multiplier for the active grain temperature, or None when the effect is off."""
    return _scale


def grain_temperature_override() -> Optional[float]:
    """Grain temperature in kelvin while temperature effects are on, else None."""
    return _grain_temperature


def pressure_exponent_sensitivity(sigma_p: float, exponent: float) -> Optional[float]:
    """π_K = σ_p / (1 − n). None when the burn-rate exponent leaves the expression singular."""
    if exponent >= 0.999:
        return None
    return float(sigma_p) / (1.0 - float(exponent))


def rate_factor(sigma_p: float, temperature: float, reference: float = DEFAULT_REFERENCE_TEMPERATURE) -> float:
    """exp(σ_p (T0 − T_ref)). Exactly 1 when the two temperatures are equal."""
    import math
    delta = float(temperature) - float(reference)
    if delta == 0.0 or float(sigma_p) == 0.0:
        return 1.0
    return math.exp(float(sigma_p) * delta)


def _config_flag(motor, name: str) -> bool:
    prop = motor.config.props.get(name)
    if prop is None or prop.getValue() is None:
        return False
    return bool(prop.getValue())


def _config_value(motor, name: str, default: float) -> float:
    prop = motor.config.props.get(name)
    if prop is None or prop.getValue() is None:
        return default
    return float(prop.getValue())


@contextlib.contextmanager
def temperature_scope(motor) -> Iterator[None]:
    """Apply this motor's grain temperature for the enclosed burn-rate and CEA calls.

    When Enable Temperature Effects is off, the surrounding state is left alone.
    """
    global _scale, _grain_temperature
    if motor is None or motor.propellant is None or not _config_flag(motor, "enableTemperatureEffects"):
        yield
        return
    temperature = _config_value(motor, "grainTemperature", DEFAULT_REFERENCE_TEMPERATURE)
    sigma = DEFAULT_SIGMA_P
    reference = DEFAULT_REFERENCE_TEMPERATURE
    propellant = motor.propellant
    if "sigmaP" in propellant.props and propellant.getProperty("sigmaP") is not None:
        sigma = float(propellant.getProperty("sigmaP"))
    if "burnRateReferenceTemp" in propellant.props and propellant.getProperty("burnRateReferenceTemp") is not None:
        reference = float(propellant.getProperty("burnRateReferenceTemp"))
    previous_scale = _scale
    previous_temperature = _grain_temperature
    _scale = rate_factor(sigma, temperature, reference)
    _grain_temperature = temperature
    try:
        yield
    finally:
        _scale = previous_scale
        _grain_temperature = previous_temperature
