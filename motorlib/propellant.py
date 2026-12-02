"""Propellant submodule that contains the propellant class."""

import copy

from scipy.optimize import fsolve

from .properties import PropertyCollection, FloatProperty, StringProperty, TabularProperty
from .simResult import SimAlert, SimAlertLevel, SimAlertType
from .constants import gasConstant

class PropellantTab(PropertyCollection):
    """Contains the combustion properties of a propellant over a specified pressure range."""
    def __init__(self, tabDict=None):
        super().__init__()
        self.props['minPressure'] = FloatProperty('Minimum Pressure', 'Pa', 0, 7e7)
        self.props['maxPressure'] = FloatProperty('Maximum Pressure', 'Pa', 0, 7e7)
        self.props['a'] = FloatProperty('Burn rate Coefficient', 'm/(s*Pa^n)', 1E-8, 2)
        self.props['n'] = FloatProperty('Burn rate Exponent', '', -0.99, 0.99)
        self.props['k'] = FloatProperty('Specific Heat Ratio', '', 1+1e-6, 10)
        self.props['t'] = FloatProperty('Combustion Temperature', 'K', 1, 10000)
        self.props['m'] = FloatProperty('Exhaust Molar Mass', 'g/mol', 1e-6, 100)
        if tabDict is not None:
            self.setProperties(tabDict)


class Propellant(PropertyCollection):
    """Contains the physical and thermodynamic properties of a propellant formula."""
    def __init__(self, propDict=None):
        super().__init__()
        self.props['name'] = StringProperty('Name')
        self.props['density'] = FloatProperty('Density', 'kg/m^3', 1, 10000)
        self.props['tabs'] = TabularProperty('Properties', PropellantTab)
        # Used only while the motor's Enable Temperature Effects switch is on.
        # Defaults keep a legacy file, which has neither key, on the usual AP composite sensitivity.
        self.props['sigmaP'] = FloatProperty('Temperature Sensitivity σ_p', '1/K', 0, 0.02)
        self.props['sigmaP'].setValue(0.002)
        self.props['burnRateReferenceTemp'] = FloatProperty('Burn Rate Reference Temperature', 'K', 200, 500)
        self.props['burnRateReferenceTemp'].setValue(298.15)
        # CEA recipe lives beside the property bag so a legacy file does not
        # gain a cea block until the user opts in. sigmaP is a normal property
        # with a default, so old files load and simply keep 0.002 /K.
        self.cea = None
        self._cea_table = None
        self._cea_runtime_error = None
        if propDict is not None:
            self.setProperties(propDict)

    def setProperties(self, props):
        cea_block = props.get('cea') if isinstance(props, dict) and 'cea' in props else None
        has_cea_key = isinstance(props, dict) and 'cea' in props
        super().setProperties(props)
        if has_cea_key:
            self.cea = copy.deepcopy(cea_block) if isinstance(cea_block, dict) else None
            self._cea_table = None
            self._cea_runtime_error = None

    def getProperties(self, props=None):
        out = super().getProperties(props)
        if self.cea and (props is None or 'cea' in props):
            out['cea'] = copy.deepcopy(self.cea)
        return out

    def ceaRequested(self):
        """True when this propellant was saved with Use NASA CEA on."""
        return bool(isinstance(self.cea, dict) and self.cea.get('useCea'))

    def ceaIsActive(self):
        """True only when this propellant, the sim switch, and the cea package all say yes."""
        from . import cea as cea_mod
        if cea_mod.cea_globally_suppressed():
            return False
        if not self.ceaRequested():
            return False
        if not self.cea.get('ingredients'):
            self._cea_runtime_error = 'NASA CEA is on, but this propellant has no ingredients.'
            return False
        if not cea_mod.cea_available():
            self._cea_runtime_error = cea_mod.availability_message()
            return False
        return True

    def getCeaTable(self):
        """Cached pressure table for the saved recipe. Raises if CEA cannot run.

        The cache follows the motor grain temperature while temperature effects
        are on, so a cold soak and a hot soak do not share one table.
        """
        from .cea import build_pressure_table
        from .temperatureEffects import grain_temperature_override
        token = grain_temperature_override()
        if self._cea_table is None or getattr(self, "_cea_table_t0", None) != token:
            self._cea_table = build_pressure_table(self.cea)
            self._cea_table_t0 = token
        return self._cea_table

    def getCeaErosionState(self, pressure):
        """Pressure-dependent chemistry and transport for the throat-erosion models.

        Geisler uses chamber gas-phase ``xH2O``. Evans uses throat mass fractions
        ``yH2O`` and ``yOH``. Bartz uses chamber ``tc`` plus throat ``mu``, ``pr``,
        and ``cp``. ``cstar`` includes the propellant c* efficiency.
        """
        from .cea import cstar_efficiency
        row = self.getCeaTable().interpolate(pressure)
        return {
            'gamma': row['gamma'],
            'tc': row['tc'],
            'molarMass': row['molarMass'],
            'cstar': row['cstar'] * cstar_efficiency(self.cea),
            'xH2O': row['xH2O'],
            'yH2O': row['throatYH2O'],
            'yOH': row['throatYOH'],
            'xCO2': row['throatXCO2'],
            'mu': row['mu'],
            'pr': row['pr'],
            'cp': row['cp'],
            'condensedMassFraction': row['condensedMassFraction'],
        }

    def _cea_cstar(self, pressure):
        from .cea import cstar_efficiency
        return self.getCeaTable().interpolate(pressure)['cstar'] * cstar_efficiency(self.cea)

    def _cea_combustion_properties(self, pressure):
        """Manual a, n plus CEA gamma, Tc, and gas molar mass. None if CEA fails."""
        try:
            row = self.getCeaTable().interpolate(pressure)
            manual = self._manual_combustion_properties(pressure)
            self._cea_runtime_error = None
            return manual[0], manual[1], row['gamma'], row['tc'], row['molarMass']
        except Exception as exc:
            self._cea_runtime_error = str(exc)
            return None

    def _cea_pressure_from_kn(self, kn):
        """Implicit P = (Kn * rho * a * c*(P)) ** (1/(1-n)), with the same tab rules as manual mode."""
        try:
            density = self.getProperty('density')
            tabs = self.getProperty('tabs')
            if not tabs:
                return None
            candidates = []
            min_valid = self.getMinimumValidPressure()
            max_valid = self.getMaximumValidPressure()
            for tab in tabs:
                ball_a, ball_n = tab['a'], tab['n']
                from .temperatureEffects import temperature_scale
                factor = temperature_scale()
                if factor is not None:
                    ball_a *= factor
                exponent = 1.0 / (1.0 - ball_n)
                guess = self._closed_form_pressure(kn, density, tab)
                pressure = guess if guess and guess > 0 else 1.0e6
                for _ in range(16):
                    cstar = self._cea_cstar(pressure)
                    if cstar is None or cstar <= 0:
                        return None
                    updated = (kn * density * ball_a * cstar) ** exponent
                    if updated <= 0 or not (updated == updated):  # NaN
                        return None
                    if abs(updated - pressure) <= 1e-6 * max(updated, 1.0):
                        pressure = updated
                        break
                    pressure = updated
                min_tab = tab['minPressure']
                max_tab = tab['maxPressure']
                if min_tab == min_valid and pressure < max_tab:
                    self._cea_runtime_error = None
                    return pressure
                if max_tab == max_valid and min_tab < pressure:
                    self._cea_runtime_error = None
                    return pressure
                if min_tab < pressure < max_tab:
                    self._cea_runtime_error = None
                    return pressure
                error = min(abs(min_tab - pressure), abs(pressure - max_tab))
                candidates.append((error, pressure))
            if not candidates:
                return None
            candidates.sort(key=lambda item: item[0])
            self._cea_runtime_error = None
            return candidates[0][1]
        except Exception as exc:
            self._cea_runtime_error = str(exc)
            return None

    @staticmethod
    def _closed_form_pressure(kn, density, tab):
        """Manual-mode equilibrium pressure for one burn-rate tab. Used as the CEA iteration's first guess."""
        ball_a, ball_n = tab['a'], tab['n']
        from .temperatureEffects import temperature_scale
        factor = temperature_scale()
        if factor is not None:
            ball_a *= factor
        gamma, temp, molar_mass = tab['k'], tab['t'], tab['m']
        num = kn * density * ball_a
        exponent = 1 / (1 - ball_n)
        term = (2 / (gamma + 1)) ** ((gamma + 1) / (gamma - 1))
        denom = ((gamma / ((gasConstant / molar_mass) * temp)) * term) ** 0.5
        return (num / denom) ** exponent

    def getCStar(self, pressure):
        """Returns the propellant's characteristic velocity."""
        if self.ceaIsActive():
            try:
                cstar = self._cea_cstar(pressure)
                self._cea_runtime_error = None
                return cstar
            except Exception as exc:
                self._cea_runtime_error = str(exc)
        _, _, gamma, temp, molarMass = self.getCombustionProperties(pressure)
        num = (gamma * gasConstant / molarMass * temp)**0.5
        denom = gamma * ((2 / (gamma + 1))**((gamma + 1) / (gamma - 1)))**0.5
        return num / denom

    def getBurnRate(self, pressure):
        """Returns the propellant's burn rate for the given pressure"""
        ballA, ballN, _, _, _ = self.getCombustionProperties(pressure)
        rate = ballA * (pressure ** ballN)
        # None while temperature effects are off, so this is the original product.
        from .temperatureEffects import temperature_scale
        factor = temperature_scale()
        if factor is None:
            return rate
        return rate * factor

    def getPressureFromKn(self, kn):
        if self.ceaIsActive():
            cea_pressure = self._cea_pressure_from_kn(kn)
            if cea_pressure is not None:
                return cea_pressure
        density = self.getProperty('density')
        tabPressures = []
        for tab in self.getProperty('tabs'):
            ballA, ballN, gamma, temp, molarMass = tab['a'], tab['n'], tab['k'], tab['t'], tab['m']
            from .temperatureEffects import temperature_scale
            factor = temperature_scale()
            if factor is not None:
                ballA *= factor
            num = kn * density * ballA
            exponent = 1 / (1 - ballN)
            denom = ((gamma / ((gasConstant / molarMass) * temp)) * ((2 / (gamma + 1)) ** ((gamma + 1) / (gamma - 1)))) ** 0.5
            tabPressure = (num / denom) ** exponent
            # If the pressure that a burnrate produces falls into its range, we know it is the proper burnrate
            # Due to floating point error, we sometimes get a situation in which no burnrate produces the proper pressure
            # For this scenario, we go by whichever produces the least error
            minTabPressure = tab['minPressure']
            maxTabPressure = tab['maxPressure']
            if minTabPressure == self.getMinimumValidPressure() and tabPressure < maxTabPressure:
                return tabPressure
            if maxTabPressure == self.getMaximumValidPressure() and minTabPressure < tabPressure:
                return tabPressure
            if minTabPressure < tabPressure < maxTabPressure:
                return tabPressure
            tabPressures.append([min(abs(minTabPressure - tabPressure), abs(tabPressure - maxTabPressure)), tabPressure])

        tabPressures.sort(key=lambda x: x[0]) # Sort by the pressure error
        return tabPressures[0][1] # Return the pressure

    def getKnFromPressure(self, pressure):
        func = lambda kn: self.getPressureFromKn(kn) - pressure

        return fsolve(func, [250], maxfev=1000)

    def getCombustionProperties(self, pressure):
        """Returns the propellant's a, n, gamma, combustion temp and molar mass for a given pressure"""
        if self.ceaIsActive():
            cea_props = self._cea_combustion_properties(pressure)
            if cea_props is not None:
                return cea_props
        return self._manual_combustion_properties(pressure)

    def _manual_combustion_properties(self, pressure):
        """Original tab lookup. Kept as its own method so the CEA path can reuse a and n."""
        closest = {}
        closestPressure = 1e100
        for tab in self.getProperty('tabs'):
            if tab['minPressure'] < pressure < tab['maxPressure']:
                return tab['a'], tab['n'], tab['k'], tab['t'], tab['m']
            if abs(pressure - tab['minPressure']) < closestPressure:
                closest = tab
                closestPressure = abs(pressure - tab['minPressure'])
            if abs(pressure - tab['maxPressure']) < closestPressure:
                closest = tab
                closestPressure = abs(pressure - tab['maxPressure'])

        return closest['a'], closest['n'], closest['k'], closest['t'], closest['m']

    def getMinimumValidPressure(self):
        """Returns the lowest pressure value with associated combustion properties"""
        return min([tab['minPressure'] for tab in self.getProperty('tabs')])

    def getMaximumValidPressure(self):
        """Returns the highest pressure value with associated combustion properties"""
        return max([tab['maxPressure'] for tab in self.getProperty('tabs')])

    def getErrors(self):
        """Checks that all tabs have smaller start pressures than their end pressures, and verifies that no ranges
        overlap."""
        errors = []
        for tabId, tab in enumerate(self.getProperty('tabs')):
            if tab['maxPressure'] == tab['minPressure']:
                errText = 'Tab #{} has the same minimum and maximum pressures.'.format(tabId + 1)
                errors.append(SimAlert(SimAlertLevel.ERROR, SimAlertType.VALUE, errText, 'Propellant'))
            if tab['maxPressure'] < tab['minPressure']:
                errText = 'Tab #{} has reversed pressure limits.'.format(tabId + 1)
                errors.append(SimAlert(SimAlertLevel.ERROR, SimAlertType.VALUE, errText, 'Propellant'))
            for otherTabId, otherTab in enumerate(self.getProperty('tabs')):
                if tabId != otherTabId:
                    if otherTab['minPressure'] < tab['maxPressure'] < otherTab['maxPressure']:
                        err = 'Tabs #{} and #{} have overlapping ranges.'.format(tabId + 1, otherTabId + 1)
                        errors.append(SimAlert(SimAlertLevel.ERROR, SimAlertType.VALUE, err, 'Propellant'))
        return errors

    def getPressureErrors(self, pressure):
        """Returns if the propellant has any errors associated with the supplied pressure such as not having set
        combustion properties"""
        errors = []
        for tab in self.getProperty('tabs'):
            if tab['minPressure'] < pressure < tab['maxPressure']:
                return errors
        aText = "Chamber pressure deviated from propellant's entered ranges. Results may not be accurate."
        errors.append(SimAlert(SimAlertLevel.WARNING, SimAlertType.VALUE, aText, 'Propellant'))
        return errors

    def addTab(self, tab):
        """Adds a set of combustion properties to the propellant"""
        self.props['tabs'].addTab(tab)
