"""Phase 3 audit: units, enthalpy, erosive edge cases, every grain, and a combined run."""

import math
import os
import unittest
import warnings

import yaml

import motorlib.cea as cea_mod
import motorlib.erosiveBurning as eb
import motorlib.grains as grains
import motorlib.motor
import motorlib.propellant
import motorlib.units

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_TAB = {
    "minPressure": 0.0,
    "maxPressure": 7.0e7,
    "a": 5.0e-5,
    "n": 0.35,
    "k": 1.22,
    "t": 2800.0,
    "m": 24.0,
}


def _run(motor):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return motor.runSimulation()


def _base_motor(model="Lenoir-Robillard"):
    motor = motorlib.motor.Motor()
    motor.config.setProperties({
        "timestep": 0.04,
        "ambPressure": 101325,
        "mapDim": 250,
        "maxPressure": 7.0e7,
        "erosiveModel": model,
        "enableTemperatureEffects": False,
        "enableNasaCea": False,
    })
    motor.nozzle.setProperties({
        "throat": 0.012, "exit": 0.028, "efficiency": 0.9,
        "divAngle": 12, "convAngle": 40, "throatLength": 0.002,
        "erosionModel": "constantScale", "erosionCoeff": 0.0,
    })
    motor.propellant = motorlib.propellant.Propellant({
        "name": "Audit", "density": 1700.0, "tabs": [dict(_TAB)],
    })
    return motor


class TestEnthalpyUnits(unittest.TestCase):
    def test_plus_100_k_shifts_tc_by_tens_of_kelvin(self):
        if not cea_mod.cea_available():
            self.skipTest("cea package is not installed")
        recipe = {
            "equilibrium": "shifting",
            "ingredients": [
                {"key": "AP", "weightPercent": 70.0},
                {"key": "HTPB", "weightPercent": 14.0},
                {"key": "AL", "weightPercent": 16.0},
            ],
        }
        cold = dict(recipe, initialTemperature=298.15)
        hot = dict(recipe, initialTemperature=398.15)
        # The raw mixture enthalpy is specific (J/kg), about −2 MJ/kg, not J/mol or kJ/kg.
        normalized, _, _, _, _, _ = cea_mod._recipe_options(cold)
        nasa = cea_mod._load_nasa_cea()
        used = set()
        species = [cea_mod._reactant_for(nasa, item, used) for item in normalized]
        import numpy as np
        weights = np.array([item["weight"] for item in normalized], dtype=float)
        weights /= weights.sum()
        reactants = nasa.Mixture(species)
        specific = float(reactants.calc_property(nasa.ENTHALPY, weights, 298.15))
        self.assertLess(specific, -1.0e5)
        self.assertGreater(specific, -1.0e7)
        base = cea_mod.evaluate(cold, cea_mod.P_REF_PA)
        raised = cea_mod.evaluate(hot, cea_mod.P_REF_PA)
        delta = raised["tc"] - base["tc"]
        # cp_solid / cp_eq,gas * 100 K is about 35 K. A factor-of-1000 unit error would not land here.
        self.assertGreater(delta, 30.0)
        self.assertLess(delta, 70.0)
        self.assertGreater(raised["cstar"], base["cstar"])


class TestTemperatureUnitRoundTrip(unittest.TestCase):
    def test_absolute_and_sensitivity_scales(self):
        self.assertAlmostEqual(motorlib.units.convert(298.15, "K", "°C"), 25.0, places=8)
        self.assertAlmostEqual(motorlib.units.convert(298.15, "K", "°F"), 77.0, places=6)
        self.assertAlmostEqual(motorlib.units.convert(77.0, "°F", "K"), 298.15, places=6)
        self.assertAlmostEqual(motorlib.units.convert(-40.0, "°C", "K"), 233.15, places=8)
        self.assertAlmostEqual(motorlib.units.convert(0.002, "1/K", "%/K"), 0.2, places=10)
        self.assertAlmostEqual(motorlib.units.convert(0.002, "1/K", "%/°C"), 0.2, places=10)
        per_f = 0.002 * 100.0 * 5.0 / 9.0
        self.assertAlmostEqual(motorlib.units.convert(0.002, "1/K", "%/°F"), per_f, places=10)
        self.assertAlmostEqual(motorlib.units.convert(per_f, "%/°F", "1/K"), 0.002, places=10)
        # A temperature difference must not be run through the affine absolute-temperature map.
        self.assertNotAlmostEqual(motorlib.units.convert(0.002, "1/K", "%/K"), motorlib.units.convert(0.002, "K", "°C"))

    def test_property_editor_imperial_round_trip(self):
        try:
            from PyQt6.QtWidgets import QApplication, QWidget
        except Exception:
            self.skipTest("PyQt is not available")
        app = QApplication.instance() or QApplication([])
        if not hasattr(app, "isDarkMode"):
            app.isDarkMode = lambda: False
        from uilib.defaults import DEFAULT_PREFERENCES
        from uilib.preferencesManager import Preferences
        from uilib.widgets.propertyEditor import PropertyEditor

        prefs = Preferences(DEFAULT_PREFERENCES)
        prefs.units.setProperty("K", "°F")
        prefs.units.setProperty("1/K", "%/°F")
        host = QWidget()
        host.show()
        config = motorlib.motor.MotorConfig()
        grain = PropertyEditor(host, config.props["grainTemperature"], prefs)
        self.assertAlmostEqual(grain.editor.value(), 77.0, places=4)
        grain.editor.setValue(140.0)  # 140 °F = 333.15 K
        self.assertAlmostEqual(grain.getValue(), (140.0 - 32.0) / 1.8 + 273.15, places=5)
        propellant = motorlib.propellant.Propellant()
        sigma = PropertyEditor(host, propellant.props["sigmaP"], prefs)
        shown = 0.002 * 100.0 * 5.0 / 9.0
        self.assertAlmostEqual(sigma.editor.value(), shown, places=6)
        sigma.editor.setValue(shown)
        self.assertAlmostEqual(sigma.getValue(), 0.002, places=8)
        # Keep the application alive for later GUI tests in this process.
        self._app = app


class TestErosiveExtremes(unittest.TestCase):
    def test_lenoir_stays_finite(self):
        for mass_flux in (0.0, 1.0, 5000.0):
            rate = eb.lenoir_robillard_rate(0.01, mass_flux, 0.25, 2.0e-5, 53.0, 1700.0)
            self.assertTrue(math.isfinite(rate))
            self.assertGreaterEqual(rate, 0.01 if mass_flux > 0.0 else 0.0)
            self.assertFalse(math.isnan(rate))
        self.assertEqual(eb.lenoir_robillard_rate(0.0, 5000.0, 0.2, 2.0e-5, 53.0, 1700.0), 0.0)
        self.assertEqual(eb.lenoir_robillard_rate(0.01, 5000.0, 0.0, 2.0e-5, 53.0, 1700.0), 0.01)
        tiny = eb.lenoir_robillard_rate(0.01, 1.0, 0.2, 2.0e-5, 53.0, 1700.0)
        self.assertLess(tiny - 0.01, 1.0e-6)

    def test_mukunda_edges(self):
        self.assertEqual(eb.mukunda_paul_rate(0.0, 5000.0, 1700.0, 0.01, 8e-5), 0.0)
        rate = eb.mukunda_paul_rate(0.008, 5000.0, 1700.0, 0.0, 8e-5)
        self.assertTrue(math.isfinite(rate))
        self.assertGreaterEqual(rate, 0.008)
        self.assertEqual(eb.mukunda_paul_ratio(35.0), 1.0)
        self.assertEqual(eb.hydraulic_diameter(0.0, 0.0), eb._MIN_HYDRAULIC_DIAMETER)


class TestEveryGrainWithErosiveBurning(unittest.TestCase):
    def _grain(self, kind):
        common = {"diameter": 0.08, "length": 0.10, "inhibitedEnds": "Both"}
        if kind == "bates":
            grain = grains.BatesGrain()
            grain.setProperties({**common, "coreDiameter": 0.025})
        elif kind == "finocyl":
            grain = grains.Finocyl()
            grain.setProperties({
                **common, "coreDiameter": 0.025, "numFins": 5,
                "finWidth": 0.006, "finLength": 0.012,
            })
        elif kind == "star":
            grain = grains.StarGrain()
            grain.setProperties({**common, "numPoints": 5, "pointLength": 0.025, "pointWidth": 0.008})
        elif kind == "moon":
            grain = grains.MoonBurner()
            grain.setProperties({**common, "coreDiameter": 0.02, "coreOffset": 0.008})
        elif kind == "end":
            grain = grains.EndBurningGrain()
            grain.setProperties({"diameter": 0.08, "length": 0.04})
        elif kind == "c":
            grain = grains.CGrain()
            grain.setProperties({**common, "slotWidth": 0.01, "slotOffset": 0.015})
        elif kind == "d":
            grain = grains.DGrain()
            grain.setProperties({**common, "slotOffset": 0.01})
        elif kind == "x":
            grain = grains.XCore()
            grain.setProperties({**common, "slotWidth": 0.008, "slotLength": 0.025})
        else:
            raise AssertionError(kind)
        return grain

    def test_each_geometry_runs(self):
        for kind in ("bates", "finocyl", "star", "moon", "end", "c", "d", "x"):
            motor = _base_motor("Lenoir-Robillard")
            motor.grains.append(self._grain(kind))
            result = _run(motor)
            errors = [alert.description for alert in result.alerts if alert.level.name == "ERROR"]
            self.assertTrue(result.success, "{} failed: {}".format(kind, errors))
            pressure = result.channels["pressure"].getData()
            self.assertGreater(max(pressure), 0.0)
            self.assertTrue(all(math.isfinite(value) for value in pressure))
            ratios = [max(frame) for frame in result.channels["erosiveRatio"].getData()]
            self.assertTrue(all(math.isfinite(value) and value >= 1.0 for value in ratios))
            if kind == "end":
                self.assertEqual(max(ratios), 1.0)


class TestCombinedPhysics(unittest.TestCase):
    def _motor(self, kelvin, erosive, erosion):
        motor = motorlib.motor.Motor()
        motor.config.setProperties({
            "timestep": 0.02,
            "ambPressure": 101325,
            "maxPressure": 7.0e7,
            "enableNasaCea": True,
            "enableTemperatureEffects": True,
            "grainTemperature": kelvin,
            "erosiveModel": erosive,
        })
        grain = grains.BatesGrain()
        grain.setProperties({
            "diameter": 0.05, "length": 0.18, "coreDiameter": 0.018, "inhibitedEnds": "Both",
        })
        motor.grains.append(grain)
        motor.nozzle.setProperties({
            "throat": 0.012, "exit": 0.028, "efficiency": 0.92,
            "divAngle": 12, "convAngle": 40, "throatLength": 0.002,
            "erosionModel": erosion, "erosionScale": 1.0, "erosionCoeff": 0.0,
        })
        motor.propellant = motorlib.propellant.Propellant({
            "name": "Combined", "density": 1700.0,
            "sigmaP": 0.002, "burnRateReferenceTemp": 298.15,
            "tabs": [dict(_TAB)],
            "cea": {
                "useCea": True, "equilibrium": "shifting", "initialTemperature": 298.15,
                "cstarEfficiency": 1.0,
                "ingredients": [
                    {"key": "AP", "weightPercent": 80.0},
                    {"key": "HTPB", "weightPercent": 20.0},
                ],
            },
        })
        return motor

    def test_cea_erosion_erosive_and_temperature_together(self):
        if not cea_mod.cea_available():
            self.skipTest("cea package is not installed")
        peaks = []
        for celsius, kelvin in ((-40.0, 233.15), (25.0, 298.15), (60.0, 333.15)):
            result = _run(self._motor(kelvin, "Lenoir-Robillard", "geisler"))
            errors = [alert.description for alert in result.alerts if alert.level.name == "ERROR"]
            self.assertTrue(result.success, errors)
            pressure = result.channels["pressure"].getData()
            self.assertTrue(all(math.isfinite(value) for value in pressure))
            self.assertGreater(max(result.channels["erosiveRatio"].getData()[1]), 1.0)
            peaks.append(max(pressure))
        self.assertLess(peaks[0], peaks[1])
        self.assertLess(peaks[1], peaks[2])
        for erosion, erosive in (("bartz", "Mukunda-Paul"), ("evansNonmetal", "Lenoir-Robillard"),
                                 ("evansMetal", "Mukunda-Paul")):
            result = _run(self._motor(298.15, erosive, erosion))
            self.assertTrue(result.success, erosion)

    def test_ric_round_trip(self):
        motor = self._motor(333.15, "Mukunda-Paul", "bartz")
        if not cea_mod.cea_available():
            motor.propellant.setProperties({"cea": None})
            motor.config.setProperty("enableNasaCea", False)
        stored = yaml.safe_load(yaml.safe_dump(motor.getDict()))
        loaded = motorlib.motor.Motor(stored)
        self.assertEqual(loaded.config.getProperty("erosiveModel"), "Mukunda-Paul")
        self.assertTrue(loaded.config.getProperty("enableTemperatureEffects"))
        self.assertAlmostEqual(loaded.config.getProperty("grainTemperature"), 333.15, places=6)
        self.assertEqual(loaded.nozzle.getProperty("erosionModel"), "bartz")
        first = _run(motor)
        second = _run(loaded)
        self.assertEqual(first.channels["pressure"].getData(), second.channels["pressure"].getData())

    def test_missing_cea_package_falls_back(self):
        saved = cea_mod._CEA_IMPORT
        cea_mod._CEA_IMPORT = False
        try:
            motor = motorlib.motor.Motor()
            motor.config.setProperties({
                "timestep": 0.05, "ambPressure": 101325, "enableNasaCea": True,
                "erosiveModel": "Off", "enableTemperatureEffects": False,
            })
            grain = grains.EndBurningGrain()
            grain.setProperties({"diameter": 0.08, "length": 0.03})
            motor.grains.append(grain)
            motor.nozzle.setProperties({
                "throat": 0.01, "exit": 0.02, "efficiency": 0.9,
                "divAngle": 12, "convAngle": 40, "throatLength": 0.002,
            })
            motor.propellant = motorlib.propellant.Propellant({
                "name": "Fallback", "density": 1700.0, "tabs": [dict(_TAB)],
                "cea": {
                    "useCea": True,
                    "ingredients": [{"key": "AP", "weightPercent": 80.0}, {"key": "HTPB", "weightPercent": 20.0}],
                },
            })
            self.assertFalse(motor.propellant.ceaIsActive())
            result = _run(motor)
            self.assertTrue(result.success)
            notes = " ".join(alert.description for alert in result.alerts)
            self.assertIn("pip install cea", notes)
        finally:
            cea_mod._CEA_IMPORT = saved


class TestErosionFitUnchanged(unittest.TestCase):
    def test_catalog_still_loads(self):
        from erosion_fit.catalog import load_catalog, select_motors
        path = os.path.join(os.path.dirname(__file__), "..", "..", "erosion_fit", "motors.yaml")
        # The catalog lives next to the package when present; the unit fixture is optional.
        package = os.path.join(os.path.dirname(__file__), "..", "..", "erosion_fit")
        yaml_path = os.path.join(package, "motors.yaml")
        if not os.path.isfile(yaml_path):
            self.skipTest("motors.yaml is not in this checkout")
        catalog = load_catalog(yaml_path)
        self.assertIn("motors", catalog)
        chosen = select_motors(catalog)
        self.assertGreater(len(chosen), 0)
        del path


if __name__ == "__main__":
    unittest.main()
