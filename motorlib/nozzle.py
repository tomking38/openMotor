"""This submodule houses the nozzle object and functions related to isentropic flow"""
import math

from scipy.optimize import fsolve

from .properties import FloatProperty, EnumProperty, PropertyCollection
from . import geometry
from . import erosion as erosion_models
from .simResult import SimAlert, SimAlertLevel, SimAlertType
from .constants import maximumRefDiameter, maximumRefLength

def eRatioFromPRatio(k, pRatio):
    """Returns the expansion ratio of a nozzle given the pressure ratio it causes."""
    return (((k+1)/2)**(1/(k-1))) * (pRatio ** (1/k)) * ((((k+1)/(k-1))*(1-(pRatio**((k-1)/k))))**0.5)

class Nozzle(PropertyCollection):
    """An object that contains the details about a motor's nozzle."""
    def __init__(self):
        super().__init__()
        self.props['throat'] = FloatProperty('Throat Diameter', 'm', 0, maximumRefDiameter)
        self.props['exit'] = FloatProperty('Exit Diameter', 'm', 0, maximumRefDiameter)
        self.props['efficiency'] = FloatProperty('Efficiency', '', 0, 2)
        self.props['divAngle'] = FloatProperty('Divergence Half Angle', 'deg', 0, 90)
        self.props['convAngle'] = FloatProperty('Convergence Half Angle', 'deg', 0, 90)
        self.props['throatLength'] = FloatProperty('Throat Length', 'm', 0, maximumRefLength / 10)
        self.props['slagCoeff'] = FloatProperty('Slag Buildup Coefficient', '(m*Pa)/s', 0, 1e6)
        # Throat erosion: selectable semi-empirical models (see motorlib.erosion)
        self.props['erosionModel'] = EnumProperty(
            'Throat Erosion Model',
            list(erosion_models.EROSION_MODELS),
        )
        self.props['erosionCoeff'] = FloatProperty(
            'Erosion Coeff (constantScale only)', 'm/(s*Pa)', 0, 1e6
        )
        # Phenolic hobby nozzles need S of several hundred against the
        # graphite-calibrated literature rates. 2000 leaves headroom past
        # the ~500–600 scales seen on Evans / Geisler fits.
        self.props['erosionScale'] = FloatProperty(
            'Erosion Scale (empirical models)', '', 0, 2000
        )
        self.props['erosionOxidizerFraction'] = FloatProperty(
            'Effective Oxidizer Fraction (X_H2O / Y_ox)', '', 0, 1
        )
        self.props['erosionOhFraction'] = FloatProperty(
            'OH Mass Fraction (Evans non-metal)', '', 0, 1
        )
        self.props['erosionNozzleDensity'] = FloatProperty(
            'Nozzle Material Density', 'kg/m^3', 1, 10000
        )
        self.props['erosionThroatRadiusOfCurvature'] = FloatProperty(
            'Throat Wall Radius of Curvature (0=auto)', 'm', 0, maximumRefDiameter
        )
        # Sensible empirical defaults (legacy coeff stays 0 → no erosion until set)
        self.props['erosionScale'].setValue(1.0)
        self.props['erosionOxidizerFraction'].setValue(0.40)
        self.props['erosionOhFraction'].setValue(0.02)
        self.props['erosionNozzleDensity'].setValue(1900.0)

    def getDetailsString(self, lengthUnit='m'):
        """Returns a human-readable string containing some details about the nozzle."""
        return 'Throat: {}'.format(self.props['throat'].dispFormat(lengthUnit))

    def calcExpansion(self):
        """Returns the nozzle's expansion ratio."""
        return (self.props['exit'].getValue() / self.props['throat'].getValue()) ** 2

    def getThroatArea(self, dThroat=0):
        """Returns the area of the nozzle's throat. The optional parameter is added on to the nozzle throat diameter
        allow erosion or slag buildup during a burn."""
        return geometry.circleArea(self.props['throat'].getValue() + dThroat)

    def getExitArea(self):
        """Return the area of the nozzle's exit."""
        return geometry.circleArea(self.props['exit'].getValue())

    def getExitPressure(self, k, inputPressure):
        """Solves for the nozzle's exit pressure, given an input pressure and the gas's specific heat ratio."""
        return fsolve(lambda x: (1/self.calcExpansion()) - eRatioFromPRatio(k, x / inputPressure), 0)[0]

    def getDivergenceLosses(self):
        """Returns nozzle efficiency losses due to divergence angle"""
        divAngleRad = math.radians(self.props["divAngle"].getValue())
        return (1 + math.cos(divAngleRad)) / 2

    def getThroatLosses(self, dThroat=0):
        """Returns the losses caused by the throat aspect ratio as described in this document:
        http://rasaero.com/dloads/Departures%20from%20Ideal%20Performance.pdf"""
        throatAspect = self.props['throatLength'].getValue() / (self.props['throat'].getValue() + dThroat)
        if throatAspect > 0.45:
            return 0.95
        return 0.99 - (0.0333 * throatAspect)

    def getSkinLosses(self):
        """Returns the losses due to drag on the nozzle surface as described here:
        https://apps.dtic.mil/dtic/tr/fulltext/u2/a099791.pdf. This is a constant for now, as people likely don't have
        a way to measure this themselves."""
        return 0.99

    def getIdealThrustCoeff(self, chamberPres, ambPres, gamma, dThroat, exitPres=None):
        """Calculates C_f, the ideal thrust coefficient for the nozzle, given the propellant's specific heat ratio, the
        ambient and chamber pressures. If nozzle exit presure isn't provided, it will be calculated. dThroat is the 
        change in throat diameter due to erosion or slag accumulation."""
        if chamberPres == 0:
            return 0

        if exitPres is None:
            exitPres = self.getExitPressure(gamma, chamberPres)
        exitArea = self.getExitArea()
        throatArea = self.getThroatArea(dThroat)

        term1 = (2 * (gamma ** 2)) / (gamma - 1)
        term2 = (2 / (gamma + 1)) ** ((gamma + 1) / (gamma - 1))
        term3 = 1 - ((exitPres / chamberPres) ** ((gamma - 1) / gamma))

        momentumThrust = (term1 * term2 * term3) ** 0.5
        pressureThrust = ((exitPres - ambPres) * exitArea) / (throatArea * chamberPres)

        return momentumThrust + pressureThrust

    def getAdjustedThrustCoeff(self, chamberPres, ambPres, gamma, dThroat, exitPres=None):
        """Calculates adjusted thrust coefficient for the nozzle, given the propellant's specific heat ratio, the
        ambient and chamber pressures. If nozzle exit presure isn't provided, it will be calculated. dThroat is the 
        change in throat diameter due to erosion or slag accumulation. This method uses a combination of the techniques
        described in these resources to adjust the thrust coefficient:
        https://apps.dtic.mil/dtic/tr/fulltext/u2/a099791.pdf
        http://rasaero.com/dloads/Departures%20from%20Ideal%20Performance.pdf"""
        thrustCoeffIdeal = self.getIdealThrustCoeff(chamberPres, ambPres, gamma, dThroat, exitPres)
        divLoss = self.getDivergenceLosses()
        throatLoss = self.getThroatLosses(dThroat)
        skinLoss = self.getSkinLosses()
        efficiency = self.getProperty('efficiency')
        return divLoss * throatLoss * efficiency * (skinLoss * thrustCoeffIdeal + (1 - skinLoss))

    def getGeometryErrors(self):
        """Returns a list containing any errors with the nozzle's properties."""
        errors = []
        if self.props['throat'].getValue() == 0:
            aText = 'Throat diameter must not be 0'
            errors.append(SimAlert(SimAlertLevel.ERROR, SimAlertType.GEOMETRY, aText, 'Nozzle'))
        if self.props['exit'].getValue() < self.props['throat'].getValue():
            aText = 'Exit diameter must not be smaller than throat diameter'
            errors.append(SimAlert(SimAlertLevel.ERROR, SimAlertType.GEOMETRY, aText, 'Nozzle'))
        if self.props['efficiency'].getValue() == 0:
            aText = 'Efficiency must not be 0'
            errors.append(SimAlert(SimAlertLevel.ERROR, SimAlertType.CONSTRAINT, aText, 'Nozzle'))
        return errors

    def calcThroatRadiusErosionRate(self, pressure, propellant=None, dThroat=0):
        """Radial throat recession rate [m/s] using the selected erosion model.

        ``dThroat`` is the current diameter increase so the instantaneous throat
        diameter (geometry + erosion/slag) is used by geometry-aware models.
        ``propellant`` supplies C*, γ, T, and molar mass when available.
        """
        throat_d = self.props['throat'].getValue() + dThroat
        model = self.getProperty('erosionModel')
        gamma, temp_k, molar_mass_g, cstar = 1.25, 2800.0, 25.0, 1500.0
        oxidizer = self.getProperty('erosionOxidizerFraction')
        oh_fraction = self.getProperty('erosionOhFraction')
        cea_transport = {}
        if propellant is not None and pressure > 0:
            try:
                _, _, gamma, temp_k, molar_mass_g = propellant.getCombustionProperties(pressure)
                cstar = propellant.getCStar(pressure)
            except Exception:
                pass
            # CEA chemistry is optional. With it off, the call below matches the
            # historical arguments exactly (no mu / Pr / cp / Y_H2O overrides).
            if getattr(propellant, 'ceaIsActive', None) and propellant.ceaIsActive():
                try:
                    chem = propellant.getCeaErosionState(pressure)
                    gamma = chem['gamma']
                    temp_k = chem['tc']
                    molar_mass_g = chem['molarMass']
                    cstar = chem['cstar']
                    oxidizer = chem['xH2O']
                    oh_fraction = chem['yOH']
                    cea_transport = {
                        'water_mass_fraction': chem['yH2O'],
                        'mu': chem['mu'],
                        'pr': chem['pr'],
                        'cp': chem['cp'],
                    }
                except Exception:
                    cea_transport = {}
        return erosion_models.calc_radial_erosion_rate(
            model,
            pressure,
            throat_d=throat_d,
            erosion_coeff=self.getProperty('erosionCoeff'),
            erosion_scale=self.getProperty('erosionScale'),
            oxidizer_fraction=oxidizer,
            oh_fraction=oh_fraction,
            nozzle_density=self.getProperty('erosionNozzleDensity'),
            throat_radius_of_curvature=self.getProperty('erosionThroatRadiusOfCurvature'),
            gamma=gamma,
            temp_k=temp_k,
            molar_mass_g=molar_mass_g,
            cstar=cstar,
            **cea_transport,
        )
