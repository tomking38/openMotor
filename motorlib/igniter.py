"""IGNITER / CHAMBER-FILLING TRANSIENT MODEL
=========================================

Everything specific to the igniter and transient chamber pressure lives in this file, so the equations and
assumptions can be changed in one place. motor.py only calls integratePressure() (see the blocks marked
"IGNITER TRANSIENT" there).

Inputs (Motor Config, editable in the GUI and saved in the .ric file)
----------------------------------------------------------------------
transientPressure          on/off switch. Off = original openMOTOR behaviour (instant equilibrium pressure).
igniterMass                total igniter composition mass [kg] (e.g. 8 e-matches x 0.04 g = 3.2e-4 kg)
igniterBurnTime            time the igniter takes to burn [s]. Not on most datasheets - a key sensitivity input.
igniterCondensedFraction   fraction of igniter products that are solid/liquid and don't pressurise the chamber
                           [0-1]. 0 = all gas.
igniterImpetus             igniter impetus F = R*T/M of its gas [J/kg] (e.g. J-Tek e-match ~4e5 J/kg).
                           0 = assume igniter gas has the same R*T as the propellant gas.
igniterPropMass            mass of extra loose motor propellant added with the igniter [kg]. 0 = none.
igniterPropDiameter        diameter of those propellant pieces, treated as spheres [m].
nozzleClosurePressure      pressure at which a nozzle plug/closure is ejected [Pa]. 0 = no plug.

Equations
---------
1. Chamber mass balance (NASA SP-8051 eq. 38; Reilley's 2019 openMOTOR prototype for the (rho_p - rho_g) term):

       (V / (R T)) dP/dt = r(P) * Ab * (rho_p - rho_g) + mdot_ig,eq - P * At / c*

   V = free volume, R T = propellant gas, Ab = burning area, At = throat area. Gas is assumed to stay at the
   propellant combustion temperature (no heat loss, no separate igniter gas species).

2. Igniter gas expressed as an equivalent propellant-gas flow, so its pressurising effect scales with its energy:

       mdot_ig,eq = mdot_ig(t) * (1 - condensedFraction) * (F_ig / (R T)_propellant)

   If igniterImpetus = 0 the last factor is 1. If your impetus figure is already per unit TOTAL charge mass
   (most datasheets), set condensedFraction = 0 to avoid counting the solids twice.

3. Igniter mass flow vs time - constant rate over the burn time (see igniterMassFlow, easy to swap for a
   different profile).

4. Extra igniter propellant (pellet model after Scheier, JPL TR 32-33, 1960: all pieces ignite together at t = 0
   and burn normal to their surface). Here the pieces are the motor's own propellant, so they burn at the main
   propellant's rate r(P) at chamber pressure (the propellant term of NASA SP-8051 eq. 39). For N spheres of
   initial diameter d, regressed depth x:

       N = m / (rho_p * pi d^3 / 6)      A(x) = N * pi * (d - 2x)^2      mdot = rho_p * r(P) * A(x)

   The shrinking surface gives a gradual decay rather than a sudden cut-off. Burns out when x = d/2.

5. Nozzle closure: no flow through the nozzle until chamber pressure first reaches nozzleClosurePressure, then
   the nozzle stays open (closure ejected). Before that the chamber is a closed vessel.

6. Integration - explicit Euler, sub-stepped inside each openMOTOR timestep so each sub-step is a fraction of the
   chamber filling time constant tau = V c* / (R T At). Burning area and free volume are held constant across
   one openMOTOR timestep.
"""

import numpy as np

from .constants import gasConstant
from . import hump

# ---------------------------------------------------------------------------------------------------------------
# Tunable numerical settings
# ---------------------------------------------------------------------------------------------------------------
SUBSTEP_FRACTION_OF_TAU = 0.1  # each sub-step = this fraction of tau. Smaller = more accurate, slower.


# ---------------------------------------------------------------------------------------------------------------
# Igniter source term
# ---------------------------------------------------------------------------------------------------------------
def igniterMassFlow(time, config):
    """Raw igniter product mass flow [kg/s] at a given time. Currently a constant rate (top-hat) over the burn
    time - replace this function to try other burn profiles (e.g. triangular, exponential decay)."""
    mass = config.getProperty("igniterMass")
    burnTime = config.getProperty("igniterBurnTime")
    if mass <= 0 or burnTime <= 0 or time >= burnTime:
        return 0.0
    return mass / burnTime


def igniterEquivalentGasFlow(time, config, propellantRT):
    """Igniter gas flow converted to an equivalent propellant-gas mass flow [kg/s] (equation 2 above)."""
    gasFlow = igniterMassFlow(time, config) * (1 - config.getProperty("igniterCondensedFraction"))
    impetus = config.getProperty("igniterImpetus")
    if impetus > 0:
        gasFlow *= impetus / propellantRT
    return gasFlow


class IgniterState:
    """Things that change during a simulation: regression of the extra igniter propellant and whether the
    nozzle closure has been ejected. A fresh one is created at the start of each simulation."""

    def __init__(self):
        self.propRegression = 0.0  # [m]
        self.closureOpen = False


def igniterPropellantFlow(pressure, config, propellant, state):
    """Mass flow [kg/s] from the extra loose propellant pieces (equation 4 above). Same gas as the propellant,
    so no conversion is needed."""
    mass = config.getProperty("igniterPropMass")
    diameter = config.getProperty("igniterPropDiameter")
    if mass <= 0 or diameter <= 0 or state.propRegression >= diameter / 2:
        return 0.0, 0.0
    density = propellant.getProperty("density")
    pieces = mass / (density * np.pi * diameter ** 3 / 6)
    area = pieces * np.pi * (diameter - 2 * state.propRegression) ** 2
    burnRate = propellant.getBurnRate(pressure)
    return density * burnRate * area, burnRate


# ---------------------------------------------------------------------------------------------------------------
# Chamber pressure
# ---------------------------------------------------------------------------------------------------------------
def pressureRate(motor, pressure, burnArea, freeVolume, dThroat, igniterFlow, nozzleOpen=True):
    """dP/dt [Pa/s] from the chamber mass balance (equation 1 above)."""
    prop = motor.propellant
    _, _, _, temp, molarMass = prop.getCombustionProperties(pressure)
    rGas = gasConstant / molarMass
    gasDensity = pressure / (rGas * temp)
    massIn = prop.getBurnRate(pressure) * burnArea * (prop.getProperty("density") - gasDensity) + igniterFlow
    massOut = pressure * motor.nozzle.getThroatArea(dThroat) / prop.getCStar(pressure) if nozzleOpen else 0.0
    return (rGas * temp / freeVolume) * (massIn - massOut)


def integratePressure(motor, lastPressure, regDepth, dThroat, dTime, time, state):
    """Advances chamber pressure across one openMOTOR timestep and returns the new pressure [Pa]."""
    config = motor.config
    # >>> HUMP (burning area weighted by each grain's burn rate multiplier; plain area when the hump model is off)
    burnArea = hump.effectiveBurnArea(motor, regDepth)
    # <<< HUMP
    freeVolume = motor.calcFreeVolume(regDepth)
    ambPressure = config.getProperty("ambPressure")

    _, _, _, temp, molarMass = motor.propellant.getCombustionProperties(lastPressure)
    propellantRT = (gasConstant / molarMass) * temp
    tau = freeVolume * motor.propellant.getCStar(lastPressure) / (
        propellantRT * motor.nozzle.getThroatArea(dThroat))
    steps = max(1, int(np.ceil(dTime / (SUBSTEP_FRACTION_OF_TAU * tau))))
    subDt = dTime / steps

    closurePressure = config.getProperty("nozzleClosurePressure")
    pressure = lastPressure
    for i in range(steps):
        if not state.closureOpen and pressure >= closurePressure:
            state.closureOpen = True
        igniterFlow = igniterEquivalentGasFlow(time + i * subDt, config, propellantRT)
        propFlow, propBurnRate = igniterPropellantFlow(pressure, config, motor.propellant, state)
        pressure += subDt * pressureRate(motor, pressure, burnArea, freeVolume, dThroat,
                                         igniterFlow + propFlow, state.closureOpen)
        pressure = max(pressure, ambPressure)
        state.propRegression += propBurnRate * subDt
    return pressure
