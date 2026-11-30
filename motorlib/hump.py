"""BURN RATE HUMP MODEL
====================

Burn rate that varies through the web of each grain (the "hump effect" / BARF). Everything specific to it lives
in this file. motor.py and igniter.py only call burnRateMultiplier() and effectiveBurnArea() (see the blocks marked
"HUMP" there).

Model (Maggi, DeLuca, Bandera, Subith & Annovazzi, "Burn-rate Measurement on Small-scale Rocket Motors",
Defence Science Journal 56(3), 2006, eqs. 7-8):

    r = a * P^n * K(xi)

    xi    = web fraction burned in that grain: regression depth / initial web, 0 at ignition, 1 at burnout
    K(xi) = burn rate multiplier

Inputs (Motor Config, editable in the GUI and saved in the .ric file)
----------------------------------------------------------------------
humpModel    "None"        - K = 1, original openMOTOR behaviour
             "Hump Factor" - symmetric parabola set by one number, HF (below)
             "Table"       - your own K vs xi, from HUMP_TABLE in this file
humpFactor   HF, the burn rate multiplier at both ends of the web. HF < 1 gives the classic hump (slow near core
             and case, fast mid-web). HF = 1 is no hump. Maggi et al. found HF = 0.85-0.95 fitted their motors.

Hump Factor profile
-------------------
    K(xi) = HF + 6 (1 - HF) xi (1 - xi)

K = HF at xi = 0 and 1, K = 1.5 - 0.5 HF at mid-web, and its average over the web is exactly 1, so a and n keep
their meaning as web-averaged values. NOTE: Maggi et al. describe K as a symmetric parabola with unit integral set
by HF; their eq. 8 could not be read cleanly, and this form was reconstructed from that description - check it
against the paper.
"""

import numpy as np

# ---------------------------------------------------------------------------------------------------------------
# Tunable settings
# ---------------------------------------------------------------------------------------------------------------
# Your own profile for humpModel = "Table": (xi, K) points, xi from 0 to 1, linearly interpolated.
HUMP_TABLE = [
    (0.0, 1.0),
    (1.0, 1.0),
]

# How "Table" profiles are scaled:
#   "none"       - use K exactly as entered
#   "arithmetic" - scale so the average of K over the web is 1 (keeps a, n as web-averaged values; same as
#                  Maggi et al.'s unit-integral condition)
#   "harmonic"   - scale so the time to burn the web is unchanged (keeps burn time)
TABLE_NORMALISATION = "arithmetic"


# ---------------------------------------------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------------------------------------------
def _hfProfile(xi, hf):
    return hf + 6 * (1 - hf) * xi * (1 - xi)


def _tableRaw(xi):
    pts = np.array(HUMP_TABLE, dtype=float)
    return float(np.interp(xi, pts[:, 0], pts[:, 1]))


def _tableScale():
    samples = np.array([_tableRaw(x) for x in np.linspace(0, 1, 1001)])
    if TABLE_NORMALISATION == "arithmetic":
        return 1 / samples.mean()
    if TABLE_NORMALISATION == "harmonic":
        return np.mean(1 / samples)
    return 1.0


def multiplierAtFraction(xi, config):
    """K at web fraction xi for the model selected in config."""
    model = config.getProperty("humpModel")
    xi = min(max(xi, 0.0), 1.0)
    if model == "Hump Factor":
        return _hfProfile(xi, config.getProperty("humpFactor"))
    if model == "Table":
        return _tableRaw(xi) * _tableScale()
    return 1.0


# ---------------------------------------------------------------------------------------------------------------
# Used by motor.py / igniter.py
# ---------------------------------------------------------------------------------------------------------------
def burnRateMultiplier(motor, grain, regression):
    """K for one grain at its current regression depth."""
    if motor.config.getProperty("humpModel") == "None":
        return 1.0
    initialWeb = grain.getWebLeft(0)
    if initialWeb <= 0:
        return 1.0
    return multiplierAtFraction(regression / initialWeb, motor.config)


def effectiveBurnArea(motor, regDepth):
    """Burning area weighted by each grain's K: sum(A_i * K_i). Equals the plain burning area when the model is off.
    Mass generation = rho_p * a P^n * effectiveBurnArea."""
    burnoutThres = motor.config.getProperty("burnoutWebThres")
    total = 0.0
    for grain, reg in zip(motor.grains, regDepth):
        if grain.isWebLeft(reg, burnoutThres):
            total += grain.getSurfaceAreaAtRegression(reg) * burnRateMultiplier(motor, grain, reg)
    return total


def knFactor(motor, regDepth):
    """Ratio effective/plain burning area, used to scale Kn for the equilibrium (non-transient) pressure."""
    plain = motor.calcBurningSurfaceArea(regDepth)
    return effectiveBurnArea(motor, regDepth) / plain if plain > 0 else 1.0
