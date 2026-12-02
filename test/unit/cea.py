"""NASA CEA propellant integration.

The numerical checks need the ``cea`` package. The GUI checks need PyQt and
are skipped when the offscreen platform cannot start. Legacy propellants never
enter the CEA path, and those assertions do not call CEA.
"""

import math
import os
import unittest
import warnings

import yaml

import motorlib.cea as cea_mod
import motorlib.erosion as er
import motorlib.grains
import motorlib.motor
import motorlib.propellant

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_MANUAL = {
    "name": "Manual",
    "density": 1680.0,
    "tabs": [{
        "minPressure": 0.0,
        "maxPressure": 1.4e7,
        "a": 4.2e-5,
        "n": 0.32,
        "k": 1.24,
        "t": 2700.0,
        "m": 24.1,
    }],
}


def _recipe(preset_id, **overrides):
    preset = next(item for item in cea_mod.PRESETS if item["id"] == preset_id)
    block = {
        "useCea": True,
        "equilibrium": "shifting",
        "initialTemperature": cea_mod.DEFAULT_T0,
        "cstarEfficiency": 1.0,
        "ingredients": [dict(item) for item in preset["ingredients"]],
    }
    block.update(overrides)
    return block


def _propellant(cea_block=None, manual=None):
    props = dict(manual or _MANUAL)
    props["tabs"] = [dict(tab) for tab in props["tabs"]]
    if cea_block is not None:
        props["cea"] = cea_block
    return motorlib.propellant.Propellant(props)


def _rel(left, right):
    return abs(left - right) / max(abs(right), 1e-12)


def _end_burner(propellant, enable_cea=True):
    motor = motorlib.motor.Motor()
    motor.config.setProperties({"timestep": 0.02, "ambPressure": 101325, "enableNasaCea": enable_cea})
    grain = motorlib.grains.EndBurningGrain()
    grain.setProperties({"diameter": 0.075, "length": 0.04})
    motor.grains.append(grain)
    motor.nozzle.setProperties({
        "throat": 0.010,
        "exit": 0.022,
        "efficiency": 0.92,
        "divAngle": 12,
        "convAngle": 35,
        "throatLength": 0.003,
        "erosionModel": "constantScale",
        "erosionCoeff": 0.0,
    })
    motor.propellant = propellant
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = motor.runSimulation()
    return result


class TestCeaCatalog(unittest.TestCase):
    def test_missing_package_message_is_friendly(self):
        saved = cea_mod._CEA_IMPORT
        cea_mod._CEA_IMPORT = False
        try:
            self.assertFalse(cea_mod.cea_available())
            message = cea_mod.availability_message()
        finally:
            cea_mod._CEA_IMPORT = saved
        self.assertIn("pip install cea", message)
        self.assertIn("manual", message.lower())
        if saved:
            self.assertTrue(cea_mod.cea_available())

    def test_presets_normalize_and_include_labeled_surrogates(self):
        standard = _recipe("apcp-70-14-16")
        normalized = cea_mod.normalize_ingredients(standard["ingredients"])
        self.assertAlmostEqual(sum(item["weight"] for item in normalized), 1.0)
        self.assertAlmostEqual(cea_mod.theoretical_density(standard["ingredients"]), 1753.0, delta=15.0)
        labels = [preset["label"] for preset in cea_mod.PRESETS]
        self.assertIn("KNO3/Sucrose 65/35", labels)
        self.assertIn("KNO3/Sorbitol 65/35", labels)
        surrogates = [preset for preset in cea_mod.PRESETS if preset.get("surrogate")]
        self.assertGreaterEqual(len(surrogates), 9)
        self.assertTrue(all("SDS surrogate" in preset["label"] for preset in surrogates))
        self.assertIn("proprietary", surrogates[0]["notes"].lower())

    def test_custom_formula_parser(self):
        formula = cea_mod.parse_formula("C=7.075 H=10.65 O=0.223 N=0.063")
        self.assertAlmostEqual(formula["C"], 7.075)
        self.assertEqual(cea_mod.parse_formula("BA=1 N=2 O=6")["BA"], 1.0)


class TestCeaEquilibrium(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not cea_mod.cea_available():
            raise unittest.SkipTest("cea package is not installed")

    def test_apcp_textbook_point(self):
        row = cea_mod.evaluate(_recipe("apcp-70-14-16"), cea_mod.P_REF_PA)
        self.assertAlmostEqual(row["tc"], 3398.0, delta=15.0)
        self.assertAlmostEqual(row["cstar"], 1590.0, delta=15.0)
        self.assertGreater(row["gamma"], 1.05)
        self.assertLess(row["gamma"], 1.30)
        self.assertGreater(row["molarMass"], 20.0)
        self.assertLess(row["molarMass"], 32.0)
        self.assertGreater(row["condensedMassFraction"], 0.2)

    def test_knsu_temperature(self):
        row = cea_mod.evaluate(_recipe("knsu-65-35"), cea_mod.P_REF_PA)
        self.assertAlmostEqual(row["tc"], 1720.0, delta=40.0)
        self.assertGreater(row["cstar"], 800.0)
        # K2CO3 and other condensed potassium salts are a large part of the stream.
        self.assertGreater(row["condensedMassFraction"], 0.2)
        self.assertLess(row["condensedMassFraction"], 0.8)

    def test_blue_thunder_surrogate_matches_reference_sweep(self):
        # Chamber gas-phase X_H2O at 1000 psi from the verified family sweep.
        row = cea_mod.evaluate(_recipe("at-blue-thunder"), cea_mod.P_REF_PA)
        self.assertAlmostEqual(row["xH2O"], 0.26902, delta=0.01)
        self.assertAlmostEqual(row["mu"], 7.53e-5, delta=1.5e-5)
        self.assertGreater(row["pr"], 0.4)
        self.assertLess(row["pr"], 0.9)

    def test_frozen_differs_from_shifting(self):
        ingredients = [
            {"key": "AP", "weightPercent": 80.0},
            {"key": "HTPB", "weightPercent": 20.0},
        ]
        shifting = cea_mod.evaluate({"ingredients": ingredients, "equilibrium": "shifting"}, cea_mod.P_REF_PA)
        frozen = cea_mod.evaluate({"ingredients": ingredients, "equilibrium": "frozen"}, cea_mod.P_REF_PA)
        self.assertGreater(shifting["cstar"], frozen["cstar"] + 1.0)
        self.assertAlmostEqual(shifting["tc"], frozen["tc"], delta=1.0)

    def test_initial_temperature_is_passed_through(self):
        cold = cea_mod.evaluate(_recipe("apcp-70-14-16", initialTemperature=298.15), cea_mod.P_REF_PA)
        warm = cea_mod.evaluate(_recipe("apcp-70-14-16", initialTemperature=350.0), cea_mod.P_REF_PA)
        self.assertGreater(warm["tc"], cold["tc"])
        self.assertLess(warm["tc"] - cold["tc"], 40.0)

    def test_pressure_table_matches_direct_cea(self):
        recipe = _recipe("apcp-70-14-16")
        table = cea_mod.build_pressure_table(recipe)
        grid = table.pressures
        probe = math.sqrt(float(grid[3]) * float(grid[4]))
        approx = table.interpolate(probe)
        direct = cea_mod.solve_at_pressure(recipe, probe)
        for key in ("tc", "gamma", "molarMass", "cstar", "xH2O"):
            self.assertLess(_rel(approx[key], direct[key]), 0.005, key)
        # A node of the table is the direct solution, not an interpolation.
        node = float(grid[4])
        at_node = table.interpolate(node)
        direct_node = cea_mod.solve_at_pressure(recipe, node)
        self.assertAlmostEqual(at_node["tc"], direct_node["tc"], delta=0.05)
        again = cea_mod.build_pressure_table(recipe)
        self.assertIs(again, table)

    def test_cstar_efficiency_scales_delivered_cstar(self):
        ideal = cea_mod.evaluate(_recipe("apcp-70-14-16"), cea_mod.P_REF_PA)
        scaled = cea_mod.evaluate(_recipe("apcp-70-14-16", cstarEfficiency=0.95), cea_mod.P_REF_PA)
        self.assertAlmostEqual(scaled["cstar"] / ideal["cstar"], 0.95, places=6)


class TestCeaPropellantIntegration(unittest.TestCase):
    def test_legacy_properties_round_trip_without_cea_key(self):
        propellant = _propellant()
        stored = propellant.getProperties()
        self.assertEqual(stored["tabs"], _MANUAL["tabs"])
        self.assertNotIn("cea", stored)
        self.assertAlmostEqual(stored["sigmaP"], 0.002)
        self.assertAlmostEqual(stored["burnRateReferenceTemp"], 298.15)
        again = motorlib.propellant.Propellant(yaml.safe_load(yaml.safe_dump(stored)))
        self.assertEqual(again.getProperties(), stored)
        self.assertFalse(again.ceaRequested())
        self.assertEqual(again.getCombustionProperties(1.0e6), (4.2e-5, 0.32, 1.24, 2700.0, 24.1))

    def test_cea_block_round_trips_through_yaml_and_motor(self):
        block = _recipe("knsu-65-35")
        propellant = _propellant(block)
        propellant.setProperties({"density": 1800.0})
        self.assertIsNotNone(propellant.cea)
        stored = propellant.getProperties()
        loaded = motorlib.propellant.Propellant(yaml.safe_load(yaml.safe_dump(stored)))
        self.assertEqual(loaded.cea["equilibrium"], "shifting")
        self.assertEqual(loaded.cea["ingredients"][0]["key"], "KNO3")
        self.assertTrue(loaded.ceaRequested())
        motor = motorlib.motor.Motor()
        motor.propellant = loaded
        motor.config.setProperty("enableNasaCea", False)
        cloned = motorlib.motor.Motor(motor.getDict())
        self.assertFalse(cloned.config.getProperty("enableNasaCea"))
        self.assertEqual(cloned.propellant.cea["ingredients"], loaded.cea["ingredients"])
        propellant.setProperties({"cea": None})
        self.assertIsNone(propellant.cea)
        self.assertNotIn("cea", propellant.getProperties())

    def test_old_motor_config_keeps_cea_enabled_by_default(self):
        motor = motorlib.motor.Motor()
        stored = motor.getDict()
        del stored["config"]["enableNasaCea"]
        loaded = motorlib.motor.Motor(stored)
        self.assertTrue(loaded.config.getProperty("enableNasaCea"))

    def test_cea_off_matches_manual_simulation_bit_for_bit(self):
        baseline = _end_burner(_propellant(), enable_cea=True)
        inactive = _end_burner(_propellant(_recipe("apcp-70-14-16", useCea=False)), enable_cea=True)
        suppressed = _end_burner(_propellant(_recipe("apcp-70-14-16")), enable_cea=False)
        base_p = baseline.channels["pressure"].getData()
        base_f = baseline.channels["force"].getData()
        self.assertTrue(baseline.success)
        self.assertEqual(len(base_p), 805)
        self.assertAlmostEqual(max(base_p), 345617.17561747064, places=6)
        self.assertAlmostEqual(float(max(base_f)), 5.199213288527452, places=6)
        for other in (inactive, suppressed):
            self.assertEqual(other.channels["pressure"].getData(), base_p)
            self.assertEqual(other.channels["force"].getData(), base_f)
            self.assertEqual(other.channels["time"].getData(), baseline.channels["time"].getData())

    @unittest.skipUnless(cea_mod.cea_available(), "cea package is not installed")
    def test_cea_on_drives_pressure_varying_thermo_and_erosion(self):
        propellant = _propellant(_recipe("apcp-70-14-16"))
        low = propellant.getCombustionProperties(1.0e6)
        high = propellant.getCombustionProperties(10.0e6)
        self.assertEqual(low[0], 4.2e-5)
        self.assertEqual(low[1], 0.32)
        self.assertGreater(high[3], low[3] + 20.0)  # Tc rises with pressure
        self.assertNotAlmostEqual(low[2], 1.24, places=2)  # gamma is CEA's, not the manual tab
        self.assertAlmostEqual(propellant.getCStar(cea_mod.P_REF_PA), 1590.0, delta=15.0)
        with cea_mod.cea_simulation_scope(True):
            self.assertEqual(propellant.getCombustionProperties(1.0e6), (4.2e-5, 0.32, 1.24, 2700.0, 24.1))
        state = propellant.getCeaErosionState(cea_mod.P_REF_PA)
        for key in ("xH2O", "yH2O", "yOH", "mu", "pr", "cp", "tc"):
            self.assertGreater(state[key], 0.0)
            self.assertTrue(math.isfinite(state[key]))
        common = dict(throat_d=0.018, cstar=state["cstar"], gamma=state["gamma"],
                      temp_k=state["tc"], molar_mass_g=state["molarMass"], nozzle_density=1900.0)
        for model in (er.MODEL_GEISLER, er.MODEL_BARTZ, er.MODEL_EVANS_NONMETAL, er.MODEL_EVANS_METAL):
            rate = er.calc_radial_erosion_rate(
                model, cea_mod.P_REF_PA,
                oxidizer_fraction=state["xH2O"], oh_fraction=state["yOH"],
                water_mass_fraction=state["yH2O"], mu=state["mu"], pr=state["pr"], cp=state["cp"],
                **common,
            )
            self.assertGreater(rate, 0.0)
            self.assertTrue(math.isfinite(rate))
        # Evans uses Y_H2O when CEA provides it, and the manual mole-fraction slot otherwise.
        manual = er.calc_radial_erosion_rate(
            er.MODEL_EVANS_NONMETAL, cea_mod.P_REF_PA, oxidizer_fraction=0.40, oh_fraction=0.02, **common,
        )
        with_mass = er.calc_radial_erosion_rate(
            er.MODEL_EVANS_NONMETAL, cea_mod.P_REF_PA,
            oxidizer_fraction=0.40, oh_fraction=0.02, water_mass_fraction=state["yH2O"], **common,
        )
        self.assertNotAlmostEqual(manual, with_mass, places=8)
        approximate = er.calc_radial_erosion_rate(er.MODEL_BARTZ, cea_mod.P_REF_PA, oxidizer_fraction=0.40, **common)
        from_cea = er.calc_radial_erosion_rate(
            er.MODEL_BARTZ, cea_mod.P_REF_PA,
            oxidizer_fraction=state["xH2O"], mu=state["mu"], pr=state["pr"], cp=state["cp"], **common,
        )
        self.assertNotAlmostEqual(approximate, from_cea, places=8)
        result = _end_burner(propellant, enable_cea=True)
        self.assertTrue(result.success)
        self.assertGreater(max(result.channels["pressure"].getData()), 1.0e5)
        self.assertNotAlmostEqual(max(result.channels["pressure"].getData()), 345617.17561747064, places=0)


def _qt_ready():
    try:
        from PyQt6.QtWidgets import QApplication
    except Exception:
        return False
    try:
        return (QApplication.instance() or QApplication([])) is not None
    except Exception:
        return False


@unittest.skipUnless(_qt_ready(), "PyQt offscreen platform is not available")
@unittest.skipUnless(cea_mod.cea_available(), "cea package is not installed")
class TestCeaPropellantEditor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_editor_switches_modes_runs_cea_and_simulates(self):
        from PyQt6.QtWidgets import QApplication, QWidget

        from uilib.defaults import DEFAULT_PREFERENCES
        from uilib.preferencesManager import Preferences
        from uilib.widgets.propellantEditor import PropellantEditor

        host = QWidget()
        editor = PropellantEditor(host)
        if editor.parent() is not None:
            editor.parent().show()
        host.show()
        editor.show()
        editor.setPreferences(Preferences(DEFAULT_PREFERENCES))
        propellant = _propellant()
        propellant.setProperty("name", "CEA GUI")
        editor.loadProperties(propellant)
        QApplication.processEvents()
        self.assertFalse(editor._cea_mode)
        self.assertFalse(editor.ceaPanel.isVisible())
        manual = editor.getProperties()
        self.assertNotIn("cea", manual)

        editor.useCeaButton.click()
        QApplication.processEvents()
        self.assertTrue(editor._cea_mode)
        self.assertTrue(editor.ceaPanel.isVisible())
        editor.ceaPanel.preset.setCurrentIndex(1)
        editor.ceaPanel.runButton.click()
        QApplication.processEvents()
        preview = editor.ceaPanel.preview.text()
        self.assertIn("Tc", preview)
        self.assertIn("339", preview)

        editor.manualButton.click()
        QApplication.processEvents()
        self.assertFalse(editor._cea_mode)
        self.assertFalse(editor.ceaPanel.isVisible())
        reverted = editor.getProperties()
        self.assertFalse(reverted["cea"]["useCea"])
        self.assertEqual(reverted["cea"]["ingredients"][0]["key"], "AP")
        self.assertEqual(reverted["tabs"][0]["k"], 1.24)

        editor.useCeaButton.click()
        QApplication.processEvents()
        saved = editor.getProperties()
        self.assertTrue(saved["cea"]["useCea"])
        live = motorlib.propellant.Propellant(saved)
        result = _end_burner(live, enable_cea=True)
        self.assertTrue(result.success)
        self.assertGreater(max(result.channels["pressure"].getData()), 1.0e5)
        self.assertFalse(any(alert.level.name == "ERROR" for alert in result.alerts))


if __name__ == "__main__":
    unittest.main()
